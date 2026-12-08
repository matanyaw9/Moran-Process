import numpy as np
import pandas as pd
import pytest

from moran_graphs import plan
from moran_graphs.PopulationGraph import PopulationGraph


def test_recipe_validation():
    result = plan.recipe(PopulationGraph.complete_graph, n_nodes=5)
    assert result["factory"] == "complete_graph"
    with pytest.raises(ValueError):
        plan.recipe("missing", n_nodes=5)
    with pytest.raises(TypeError):
        plan.recipe(PopulationGraph.complete_graph, nodes=5)
    with pytest.raises(ValueError):
        plan.recipe(PopulationGraph.complete_graph, count=0, n_nodes=5)
    with pytest.raises(ValueError):
        plan.recipe(PopulationGraph.complete_graph, count=2, n_nodes=5)


def test_frozen_files_and_graph_readers(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "DATA_ROOT", tmp_path)
    recipes = [
        plan.recipe(PopulationGraph.complete_graph, n_nodes=5),
        plan.recipe(PopulationGraph.cycle_graph, n_nodes=6),
        plan.recipe(PopulationGraph.star_graph, n_nodes=7),
        plan.recipe(PopulationGraph.random_graph, count=3, n_nodes=8, n_edges=10),
    ]
    zoo = plan.make_zoo("tiny", recipes, seed=12)
    plan.save_zoo(zoo)
    plan.save_zoo(zoo)  # the same again: no change
    with pytest.raises(FileExistsError):
        plan.save_zoo({**zoo, "seed": 13})
    built = plan.build_zoo(zoo)
    plan.write_zoo_graphs("tiny", built)
    metadata = pd.read_parquet(plan.zoo_dir("tiny") / "graphs.parquet")
    assert len(metadata) == 6
    for index, record in enumerate(built):
        np.testing.assert_array_equal(plan.read_graph("tiny", index).toarray(), record["W"].toarray())
        np.testing.assert_array_equal(plan.read_positions("tiny", index), record["positions"])
    G = PopulationGraph.star_graph(7).graph  # positions in W's row order, straight from the factory
    want = [G.nodes[node].get("pos", (np.nan, np.nan)) for node in G.nodes()]
    np.testing.assert_array_equal(plan.read_positions("tiny", 2), np.array(want, dtype=float))
    assert sorted(p.name for p in (plan.zoo_dir("tiny") / "graphs").iterdir()) == [
        "data.npy", "indices.npy", "indptr.npy", "positions.npy"]
    plan.compute_zoo_properties("tiny")
    props = pd.read_parquet(plan.zoo_dir("tiny") / "properties.parquet")
    assert sorted(props["hash"]) == sorted(metadata["hash"])


def test_seeds_and_cells():
    first = plan.cell_seed(1, "a" * 64, 1.1)
    assert first == plan.cell_seed(1, "a" * 64, 1.1)
    assert first != plan.cell_seed(2, "a" * 64, 1.1)
    assert first != plan.cell_seed(1, "b" * 64, 1.1)
    assert first != plan.cell_seed(1, "a" * 64, 1.2)

    seeds, nodes = plan.block_inputs(first, 7, 0, 21)
    split_seeds = np.concatenate([plan.block_inputs(first, 7, 0, 10)[0], plan.block_inputs(first, 7, 10, 21)[0]])
    split_nodes = np.concatenate([plan.block_inputs(first, 7, 0, 10)[1], plan.block_inputs(first, 7, 10, 21)[1]])
    np.testing.assert_array_equal(seeds, split_seeds)
    np.testing.assert_array_equal(nodes, split_nodes)
    for window in range(3):
        assert sorted(nodes[7 * window:7 * (window + 1)].tolist()) == list(range(7))

    graphs = pd.DataFrame({"graph_idx": [0, 1], "hash": ["a" * 64, "b" * 64], "n_nodes": [7, 5]})
    run = plan.make_run("run", "tiny", [1.1, 1.2], 10, 3)
    result = plan.cells(run, graphs)
    assert result["n_runs"].tolist() == [14, 14, 10, 10]
    assert result["n_nodes"].tolist() == [7, 7, 5, 5]


def test_run_is_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "DATA_ROOT", tmp_path)
    run = plan.make_run("run", "tiny", [1.1], 10, 3)
    plan.save_run(run)
    plan.save_run(run)  # the same again: no change
    with pytest.raises(FileExistsError):
        plan.save_run({**run, "n": 20})


def test_make_run_refuses_what_cannot_run():
    with pytest.raises(ValueError, match="update_rule"):
        plan.make_run("x", "zoo", [1.1], 10, seed=1, update_rule="bad")
    for update_rule, engine in (("dB", "rust-skip"), ("dB", "python"), ("link", "rust"), ("mixed:0.5", "rust-skip")):
        with pytest.raises(ValueError, match=update_rule.partition(":")[0]):
            plan.make_run("x", "zoo", [1.1], 10, seed=1, update_rule=update_rule, engine=engine)
    for update_rule in ("mixed", "Bd:0.5", "mixed:0", "mixed:1"):
        with pytest.raises(ValueError):
            plan.make_run("x", "zoo", [1.1], 10, seed=1, update_rule=update_rule)
    assert plan.make_run("x", "zoo", [1.1], 10, seed=1, update_rule="mixed:.50")["update_rule"] == "mixed:0.5"
    with pytest.raises(ValueError, match="stage_two"):
        plan.make_run("x", "zoo", [1.1], 10, seed=1, stage_two="probability")
    with pytest.raises(ValueError, match="repeated r"):
        plan.make_run("x", "zoo", [1.1, 1.1], 10, seed=1)
    with pytest.raises(ValueError, match="max_steps"):
        plan.make_run("x", "zoo", [1.1], 10, seed=1, max_steps=0)
    with pytest.raises(ValueError, match="pilot"):
        plan.make_run("x", "zoo", [1.1], [["a" * 64, 1.1, 10]], seed=1, stage_two=True)


@pytest.mark.parametrize("n_nodes, n_edges", [(4, 4), (5, 6)])  # one cycle; a component of a bigger graph
def test_random_graph_is_uniform_over_connected_labeled_graphs(n_nodes, n_edges):
    import itertools
    from scipy import stats
    import networkx as nx
    pairs = list(itertools.combinations(range(n_nodes), 2))
    graphs = [frozenset(edges) for edges in itertools.combinations(pairs, n_edges)
              if nx.is_connected(nx.Graph(list(edges)).__class__(edges)) and len({u for e in edges for u in e}) == n_nodes]
    rng = np.random.default_rng(1)
    draws = [frozenset(tuple(sorted(e)) for e in PopulationGraph.random_graph(n_nodes, n_edges, seed=rng).graph.edges())
             for _ in range(50 * len(graphs))]
    counts = np.array([draws.count(g) for g in graphs])
    assert counts.sum() == len(draws)  # every draw is a connected graph with these N and E
    assert stats.chisquare(counts).pvalue > 1e-3


def test_stage_two_sizes_n_for_both_metrics_or_the_time_alone():
    pilot_results = pd.DataFrame({"hash": ["a" * 64], "r": [1.0], "n_fixed": [100], "fixation_prob": [0.01],
                                  "fixation_time_sd": [50.0], "mean_fixation_time": [100.0], "factory": ["star_graph"]})
    # CV^2 = 0.25 is below 1 - p = 0.99: n = 9604 * 0.99 / 0.01 for both metrics, 9604 * 0.25 / 0.01 for the time
    for stage_two, n_runs in ((True, 951_000), ("time", 241_000)):
        pilot = plan.make_run("pilot", "zoo", [1.0], 10_000, seed=1, stage_two=stage_two)
        assert plan.stage_two_run(pilot, pilot_results, "pilot-stage-two", 101)["n"] == [["a" * 64, 1.0, n_runs]]
