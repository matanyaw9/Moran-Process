import json
import shutil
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


def write_plan(tmp_path, name, zoo, runs):
    """A plan script <name>.py that defines this zoo and these runs."""
    path = tmp_path / f"{name}.py"
    path.write_text(f"import json\nzoo = json.loads({json.dumps(json.dumps(zoo))})\n"
                    f"runs = json.loads({json.dumps(json.dumps(runs))})\n")
    return path


def tiny_zoo(name):
    return plan.make_zoo(name, [
        plan.recipe(PopulationGraph.complete_graph, n_nodes=6),
        plan.recipe(PopulationGraph.cycle_graph, n_nodes=7),
        plan.recipe(PopulationGraph.star_graph, n_nodes=8),
    ], seed=11)


def make_inputs(tmp_path, monkeypatch, name, build_zoo=True):
    """A plan `name` with one run on a tiny zoo, saved, and its zoo built unless build_zoo is False."""
    use_tmp_data(tmp_path, monkeypatch)
    zoo = tiny_zoo("tiny-zoo-" + name)
    path = write_plan(tmp_path, name, zoo, [plan.make_run("tiny-run-" + name, zoo["name"], [1.0, 2.0], 12, seed=19)])
    if build_zoo:
        hpc.submit(path, workers=2, local=True, zoo_only=True)
    else:
        plan.save_plan(path)
    return path, "tiny-run-" + name, zoo["name"]


def test_a_plan_runs_in_one_launch_and_goes_on_where_it_stopped(tmp_path, monkeypatch, capsys):
    use_tmp_data(tmp_path, monkeypatch)
    zoo = tiny_zoo("tiny-zoo")
    bd, db = (plan.make_run(name, "tiny-zoo", [1.0, 2.0], 12, seed=seed, update_rule=rule)
              for name, seed, rule in (("tiny-run", 19, "Bd"), ("tiny-run-dB", 1019, "dB")))
    path = write_plan(tmp_path, "one", zoo, [bd, db])
    hpc.submit(path, workers=1, local=True)  # builds its zoo, then both runs: the one worker waits between them
    assert sorted(p.name for p in plan.zoo_dir("tiny-zoo").iterdir()) == [
        "graphs", "graphs.parquet", "properties.parquet", "zoo.json"]
    launch = json.loads((plan.plan_dir("one") / "submissions.json").read_text())[0]
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert launch["commit"] == head and launch["dirty"] in (True, False)
    served = json.loads((plan.run_dir("tiny-run-dB") / "submissions.json").read_text())[0]
    assert served["plan"] == "one" and served["commit"] == head and served["time"] >= launch["time"]
    first = hpc.load_report("tiny-run")
    assert hpc.load_report("tiny-run-dB")["verification"]["overall"] == "OK"

    # the same seed gives the same numbers, however the runs were split between workers
    hpc.submit(write_plan(tmp_path, "three", zoo, [{**bd, "name": "tiny-run-three"}]), workers=3, local=True)
    second = hpc.load_report("tiny-run-three")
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
    hpc.status("one")
    out = capsys.readouterr().out
    assert out.startswith("one   done · launched ")
    assert " ✓ 2/3  Bd run        tiny-run\n" in out and " ✓ 3/3  dB run        tiny-run-dB\n" in out
    assert "verification OK" in out and "\n 3 of 3 steps done\n" in out

    # the dB run stopped half way, before its report: launching the plan again finishes it alone
    db_report = hpc.load_report("tiny-run-dB")
    results_path = plan.run_dir("tiny-run-dB") / "results.jsonl"
    lines = results_path.read_text().splitlines()
    results_path.write_text("\n".join(lines[: len(lines) // 2]) + "\n" + lines[-1][:10])  # and half a line
    shutil.rmtree(plan.run_dir("tiny-run-dB") / "report")
    hpc.status("one")
    out = capsys.readouterr().out
    assert out.startswith("one   stopped · launched ") and " ■ 3/3  dB run " in out and " runs · stopped\n" in out
    assert f" to go on: python -m moran_graphs.hpc run {path.resolve()} --workers K" in out
    hpc.submit(path, workers=3, local=True)
    assert len(json.loads((plan.run_dir("tiny-run") / "submissions.json").read_text())) == 1  # done: not served again
    resumed = hpc.load_report("tiny-run-dB")
    pd.testing.assert_frame_equal(db_report["results"], resumed["results"])
    pd.testing.assert_frame_equal(db_report["nodes"], resumed["nodes"])
    hpc.submit(path, workers=1, local=True)
    assert capsys.readouterr().out.endswith("every run of one is done already\n")


def test_a_pilot_is_followed_by_its_stage_two_and_keeps_only_its_report(tmp_path, monkeypatch):
    use_tmp_data(tmp_path, monkeypatch)
    zoo = tiny_zoo("tiny-zoo")
    pilot = plan.make_run("pilot", "tiny-zoo", [2.0], 600, seed=19, stage_two=True)
    hpc.submit(write_plan(tmp_path, "two-stage", zoo, [pilot]), workers=2, local=True)
    pilot_report = hpc.load_report("pilot")
    stage_two = plan.load_run("pilot-stage-two")
    assert stage_two == plan.stage_two_run(pilot, pilot_report["results"], "pilot-stage-two", 19 + 100)
    report = hpc.load_report("pilot-stage-two")
    assert report["verification"]["overall"] == "OK"
    cells = pd.DataFrame(stage_two["n"], columns=["hash", "r", "n_runs"]).merge(report["results"], on=["hash", "r"])
    assert len(cells) == 3 and (cells["n"] == -(-cells["n_runs"] // cells["n_nodes"]) * cells["n_nodes"]).all()
    assert not (plan.run_dir("pilot") / "results.jsonl").exists()
    with pytest.raises(FileNotFoundError):
        hpc.finalize("pilot")  # its report stays as it was


def test_a_plan_refuses_runs_that_share_a_seed(tmp_path, monkeypatch):
    use_tmp_data(tmp_path, monkeypatch)
    pilot = plan.make_run("pilot", "tiny-zoo", [2.0], 600, seed=19, stage_two=True)
    other = plan.make_run("other", "tiny-zoo", [2.0], 600, seed=119)  # the pilot's stage two takes 19 + 100
    with pytest.raises(ValueError, match="share a seed"):
        plan.save_plan(write_plan(tmp_path, "clash", tiny_zoo("tiny-zoo"), [pilot, other]))


def test_parallel_zoo_build_is_the_serial_build(tmp_path, monkeypatch):
    use_tmp_data(tmp_path, monkeypatch)
    recipes = [
        plan.recipe(PopulationGraph.complete_graph, n_nodes=3),
        plan.recipe(PopulationGraph.cycle_graph, n_nodes=3),  # the same triangle: dropped
        plan.recipe(PopulationGraph.star_graph, n_nodes=6),  # a random tree below that draws it draws again
        plan.recipe(PopulationGraph.random_graph, count=8, up_to=True, n_nodes=6, n_edges=5),  # 6 trees exist
        plan.recipe(PopulationGraph.random_graph, count=4, n_nodes=8, n_edges=10),
    ]
    hpc.submit(write_plan(tmp_path, "parallel", plan.make_zoo("parallel", recipes, seed=3), []), workers=3,
               local=True, zoo_only=True)
    plan.save_zoo(plan.make_zoo("serial", recipes, seed=3))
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
    path, _, zoo = make_inputs(tmp_path, monkeypatch, "claim", build_zoo=False)
    hpc._claim_zoo(zoo, "another-plan")
    with pytest.raises(RuntimeError, match="being built by another-plan"):
        hpc.submit(path, workers=1, local=True)
    hpc._claim_zoo(zoo, "another-plan")  # its owner may claim it again, when launched again


def test_dispatcher_spreads_grows_and_hands_out_overdue_blocks_again(tmp_path, monkeypatch):
    _, name, _ = make_inputs(tmp_path, monkeypatch, "policy")
    state = hpc._Dispatcher("policy", name)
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
    make_inputs(tmp_path, monkeypatch, "token")
    thread = threading.Thread(target=hpc.dispatcher, args=("token", True), daemon=True)
    thread.start()
    url, token = hpc._address(plan.plan_dir("token"), wait=60)
    with pytest.raises(HTTPError) as error:
        urlopen(f"{url}/status?token=wrong")
    assert error.value.code == 403
    process = subprocess.Popen([sys.executable, "-u", "-m", "moran_graphs.hpc", "worker", "token"])
    assert process.wait() == 0
    thread.join(timeout=30)
    assert not thread.is_alive()


def test_a_failing_task_stops_the_dispatcher_with_its_error(tmp_path, monkeypatch):
    use_tmp_data(tmp_path, monkeypatch)
    # passes recipe(), but no connected graph has 30 nodes and 20 edges: every attempt raises in a worker
    zoo = plan.make_zoo("broken", [plan.recipe(PopulationGraph.random_graph, n_nodes=30, n_edges=20)], seed=1)
    with pytest.raises(RuntimeError, match="graph task .* failed on worker"):
        hpc.submit(write_plan(tmp_path, "broken", zoo, []), workers=2, local=True, zoo_only=True)
