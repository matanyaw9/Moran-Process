import json
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pytest

from moran_graphs import hpc, plan
from moran_graphs.PopulationGraph import PopulationGraph


def use_tmp_data(tmp_path, monkeypatch):
    # the environment variable is for the worker subprocesses, which import plan afresh
    monkeypatch.setenv("MORAN_GRAPHS_DATA", str(tmp_path))
    monkeypatch.setattr(plan, "DATA_ROOT", tmp_path)


def make_inputs(tmp_path, monkeypatch, name, build_zoo=True):
    use_tmp_data(tmp_path, monkeypatch)
    zoo = plan.make_zoo(
        "tiny-zoo-" + name,
        [
            plan.recipe(PopulationGraph.complete_graph, n_nodes=6),
            plan.recipe(PopulationGraph.cycle_graph, n_nodes=7),
            plan.recipe(PopulationGraph.star_graph, n_nodes=8),
        ],
        seed=11,
    )
    plan.save_zoo(zoo)
    if build_zoo:
        hpc.submit_zoo(zoo["name"], workers=2, local=True)
    run = plan.make_run("tiny-run-" + name, zoo["name"], [1.0, 2.0], 12, seed=19)
    plan.save_run(run)
    return run["name"], zoo["name"]


def test_local_workers_resume_and_reports(tmp_path, monkeypatch, capsys):
    name, zoo = make_inputs(tmp_path, monkeypatch, "one", build_zoo=False)
    first = hpc.submit_run(name, workers=1, local=True)  # builds its zoo first
    assert sorted(path.name for path in plan.zoo_dir(zoo).iterdir()) == [
        "graphs", "graphs.parquet", "properties.parquet", "zoo.json"]
    launch = json.loads((plan.run_dir(name) / "submissions.json").read_text())[0]
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert launch["commit"] == head and launch["dirty"] in (True, False)
    other_name = "tiny-run-three"
    plan.save_run(plan.make_run(other_name, zoo, [1.0, 2.0], 12, seed=19))
    second = hpc.submit_run(other_name, workers=3, local=True)

    # the same seed gives the same numbers, however the runs were split between workers
    assert first["verification"]["overall"] == "OK"
    pd.testing.assert_frame_equal(first["results"], second["results"])
    pd.testing.assert_frame_equal(first["nodes"], second["nodes"])
    pd.testing.assert_frame_equal(first["histograms"], second["histograms"])
    assert (first["results"]["n"] == first["results"]["n_nodes"] * 2).all()  # 12 rounded up to N's multiples
    assert first["results"]["density"].notna().all()  # the properties joined

    complete = first["results"].query("factory == 'complete_graph' and r == 2.0").iloc[0]
    expected = (1 - 1 / 2) / (1 - 2 ** -6)
    se = np.sqrt(expected * (1 - expected) / complete.n)
    assert abs(complete.fixation_prob - expected) < 4 * se
    capsys.readouterr()
    hpc.status(name)
    assert capsys.readouterr().out.startswith(f"{name}   done, verification ")

    results_path = plan.run_dir(name) / "results.jsonl"
    lines = results_path.read_text().splitlines()
    results_path.write_text("\n".join(lines[: len(lines) // 2]) + "\n" + lines[-1][:10])  # and half a line
    hpc.status(name)
    assert f"{name}   stopped\n" in capsys.readouterr().out
    resumed = hpc.resume(name, workers=3, local=True)
    pd.testing.assert_frame_equal(first["results"], resumed["results"])
    pd.testing.assert_frame_equal(first["nodes"], resumed["nodes"])


def test_parallel_zoo_build_is_the_serial_build(tmp_path, monkeypatch):
    use_tmp_data(tmp_path, monkeypatch)
    recipes = [
        plan.recipe(PopulationGraph.complete_graph, n_nodes=3),
        plan.recipe(PopulationGraph.cycle_graph, n_nodes=3),  # the same triangle: dropped
        plan.recipe(PopulationGraph.star_graph, n_nodes=6),  # a random tree below that draws it draws again
        plan.recipe(PopulationGraph.random_graph, count=8, up_to=True, n_nodes=6, n_edges=5),  # 6 trees exist
        plan.recipe(PopulationGraph.random_graph, count=4, n_nodes=8, n_edges=10),
    ]
    for name in ("parallel", "serial"):
        plan.save_zoo(plan.make_zoo(name, recipes, seed=3))
    hpc.submit_zoo("parallel", workers=3, local=True)
    plan.write_zoo_graphs("serial", plan.build_zoo(plan.load_zoo("serial")))
    plan.compute_zoo_properties("serial")

    parallel, serial = plan.zoo_dir("parallel"), plan.zoo_dir("serial")
    for table in ("graphs.parquet", "properties.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(parallel / table), pd.read_parquet(serial / table))
    for array in ("indptr", "indices", "data", "positions"):
        np.testing.assert_array_equal(np.load(parallel / "graphs" / f"{array}.npy"),
                                      np.load(serial / "graphs" / f"{array}.npy"))
    recipe_of = pd.read_parquet(serial / "graphs.parquet")["recipe_idx"].tolist()
    assert 1 not in recipe_of and recipe_of.count(4) == 4
    assert 0 < recipe_of.count(3) <= 5  # up_to stopped: the star is kept already and only 5 other trees exist
    assert not (parallel / "candidates").exists() and not (parallel / "building.json").exists()


def test_a_zoo_is_built_by_one_dispatcher_at_a_time(tmp_path, monkeypatch):
    name, zoo = make_inputs(tmp_path, monkeypatch, "claim", build_zoo=False)
    hpc._claim_zoo(zoo, "another-run")
    with pytest.raises(RuntimeError, match="being built by another-run"):
        hpc.submit_run(name, workers=1, local=True)
    hpc._claim_zoo(zoo, "another-run")  # its owner may claim it again, to resume


def test_dispatcher_spreads_grows_and_hands_out_overdue_blocks_again(tmp_path, monkeypatch):
    name, _ = make_inputs(tmp_path, monkeypatch, "policy")
    state = hpc._Dispatcher(name)
    blocks = {worker: state.answer({"worker": worker})["task"] for worker in "abc"}
    # a new cell each, largest N first, one run while the cell's speed is unknown
    assert [blocks[worker]["n_nodes"] for worker in "abc"] == [8, 8, 7]
    assert len({(block["graph_idx"], block["r"]) for block in blocks.values()}) == 3
    assert all(block["stop"] - block["start"] == 1 for block in blocks.values())

    def finished(block):
        runs = block["stop"] - block["start"]
        return {"task_id": block["id"], "seconds": 0.001, "rows": [[0, hpc.FIXED, runs, 5, 25, 1, 1]],
                "hist": [], "extremes": []}

    following = state.answer({"worker": "a", "result": finished(blocks["a"])})["task"]
    assert (following["graph_idx"], following["r"], following["start"]) == (
        blocks["a"]["graph_idx"], blocks["a"]["r"], blocks["a"]["stop"])  # stays on its cell
    assert following["stop"] - following["start"] == 4  # grows at most 4x

    state.in_flight[blocks["b"]["id"]]["deadline"] = 0  # b went silent
    state.expire()
    results = plan.run_dir(name) / "results.jsonl"
    n_lines = len(results.read_text().splitlines())
    again = state.answer({"worker": "b", "result": finished(blocks["b"])})["task"]
    assert len(results.read_text().splitlines()) == n_lines  # its late answer is ignored...
    assert (again["graph_idx"], again["r"], again["start"], again["stop"]) == (
        blocks["b"]["graph_idx"], blocks["b"]["r"], blocks["b"]["start"], blocks["b"]["stop"])  # ...its runs go out again


def test_wrong_dispatcher_token_is_forbidden(tmp_path, monkeypatch):
    name, _ = make_inputs(tmp_path, monkeypatch, "token")
    thread = threading.Thread(target=hpc.dispatcher, args=(name, True), daemon=True)
    thread.start()
    url, token = hpc._address(plan.run_dir(name), wait=60)
    with pytest.raises(HTTPError) as error:
        urlopen(f"{url}/status?token=wrong")
    assert error.value.code == 403
    process = subprocess.Popen([sys.executable, "-u", "-m", "moran_graphs.hpc", "worker", name])
    assert process.wait() == 0
    thread.join(timeout=30)
    assert not thread.is_alive()


def test_a_failing_task_stops_the_dispatcher_with_its_error(tmp_path, monkeypatch):
    use_tmp_data(tmp_path, monkeypatch)
    # passes recipe(), but no connected graph has 30 nodes and 20 edges: every attempt raises in a worker
    plan.save_zoo(plan.make_zoo("broken", [plan.recipe(PopulationGraph.random_graph, n_nodes=30, n_edges=20)], seed=1))
    with pytest.raises(RuntimeError, match="graph task .* failed on worker"):
        hpc.submit_zoo("broken", workers=2, local=True)
