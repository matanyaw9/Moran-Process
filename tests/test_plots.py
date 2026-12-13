import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from moran_graphs import hpc, plan, plots
from moran_graphs.PopulationGraph import PopulationGraph
from test_hpc import write_plan


@pytest.fixture(scope="module")
def pilot_and_stage_two(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("MORAN_GRAPHS_DATA", str(tmp_path))  # for the worker subprocesses
    mp.setattr(plan, "DATA_ROOT", tmp_path)
    zoo = plan.make_zoo("plots-zoo", [
        plan.recipe(PopulationGraph.complete_graph, n_nodes=6),
        plan.recipe(PopulationGraph.cycle_graph, n_nodes=8, random_matches=3),
        plan.recipe(PopulationGraph.cycle_graph, n_nodes=8, directed=True),
        plan.recipe(PopulationGraph.star_graph, n_nodes=8),
        plan.recipe(PopulationGraph.complete_graph, n_nodes=8),  # the controls of the N = 8 graphs
        plan.recipe(PopulationGraph.grid_graph, width=3, height=3, n_nodes=8),
    ], seed=3)
    pilot = plan.make_run("pilot", "plots-zoo", [1.0, 2.0], 2000, seed=4, stage_two=True)
    hpc.submit(write_plan(tmp_path, "plots", zoo, [pilot]), workers=2, local=True)
    yield "pilot", "pilot-stage-two"
    mp.undo()


def test_load_adds_run_and_random_comparison(pilot_and_stage_two):
    pilot, _ = pilot_and_stage_two
    results, hists = plots.load([pilot])
    assert set(results["run"]) == {pilot} == set(hists["run"])
    cycle = results[results["category"] == "Cycle"]
    assert (cycle["n_random_matches"] == 3).all()
    assert cycle["fixation_prob_over_random"].notna().all()
    assert set(cycle["graph_type"]) == {"Cycle", "Cycle (directed)"}
    assert set(hists["outcome"]) <= {1, 0, -1}


def test_load_compares_with_the_complete_graph_and_grid_of_the_same_n_and_r(pilot_and_stage_two):
    pilot, _ = pilot_and_stage_two
    results, _ = plots.load([pilot])
    at_8 = results[(results["n_nodes"] == 8) & (results["category"] != "Random")].set_index(["graph_type", "r"])
    for control in ("Complete", "Grid"):
        expected = at_8.loc[("Cycle", 2.0), "fixation_prob"] / at_8.loc[(control, 2.0), "fixation_prob"]
        assert at_8.loc[("Cycle", 2.0), f"fixation_prob_over_{control.lower()}"] == pytest.approx(expected)
    assert at_8["mean_fixation_time_over_grid_lo"].lt(at_8["mean_fixation_time_over_grid"]).all()
    assert results.loc[results["n_nodes"] == 6, "fixation_prob_over_grid"].isna().all()  # no grid of 6 nodes


def test_hover_scatter_draws_a_directed_type_hollow(pilot_and_stage_two):
    pilot, _ = pilot_and_stage_two
    results, _ = plots.load([pilot])
    fig = plots.hover_scatter(results, "mean_fixation_time", "fixation_prob", size="n_nodes")
    symbols = {trace.name: trace.marker.symbol for trace in fig.data if trace.showlegend is False}  # the points
    assert symbols["Cycle (directed)"] == "circle-open" and symbols["Cycle"] != "circle-open"


def test_main_figures_draw(pilot_and_stage_two):
    pilot, _ = pilot_and_stage_two
    results, _ = plots.load([pilot])
    varying = [p for p in plots.PROPERTIES if results[p].dtype != bool and results[p].nunique() > 1]
    part = results[results["r"] == 2.0]
    plots.precision(results)
    plots.property_grid(part, "fixation_prob", varying)
    plots.random_noise_share(results)
    plots.graph_vs_control(results)
    plots.graph_vs_control(results, metric="mean_fixation_time")


def test_rules_vs_control_draws_a_line_per_rule_from_db_to_bd_then_link(pilot_and_stage_two):
    pilot, _ = pilot_and_stage_two
    results, _ = plots.load([pilot])
    at_2 = results[results["r"] == 2.0]
    # the same table under three rule names stands in for three loads, one per rule
    rules = pd.concat([at_2, at_2.assign(update_rule="link", engine="rust-skip"), at_2.assign(update_rule="mixed:0.5")])
    fig = plots.rules_vs_control(rules, metric="mean_fixation_time")
    assert [trace.name for trace in fig.data if trace.showlegend] == ["mixed:0.5 · rust", "Bd · rust",
                                                                       "link · rust-skip"]
    with pytest.raises(ValueError, match="one r at a time"):
        plots.rules_vs_control(results)


def test_time_violins_read_fixed_histograms(pilot_and_stage_two):
    pilot, _ = pilot_and_stage_two
    results, hists = plots.load([pilot])
    plots.time_violins(results, hists, 2.0)


def test_pilot_agreement_finds_the_pilot(pilot_and_stage_two):
    pilot, stage_two = pilot_and_stage_two
    assert plots.pilot_agreement(plots.load([pilot])[0]) is None
    assert plots.pilot_agreement(plots.load([stage_two])[0]) is not None


def test_prints_describe_the_run(pilot_and_stage_two, capsys):
    pilot, _ = pilot_and_stage_two
    plots.print_run(pilot)
    plots.print_run_report(pilot)
    out = capsys.readouterr().out
    assert "RUN pilot" in out and "cycle_graph" in out and "VERIFICATION pilot: OK" in out
    assert "of 2 requested got a block" in out


def test_absorption_time_se_is_the_pooled_runs_sample_se():
    rng = np.random.default_rng(0)
    # fixed and extinct run lengths per graph: many of both, one fixed run (SD undefined), no fixed run (mean too)
    graphs = [(rng.integers(500, 900, 40), rng.integers(1, 60, 300)), (np.array([700]), rng.integers(1, 60, 50)),
              (np.array([], dtype=np.int64), rng.integers(1, 60, 20))]

    def mean_sd(steps):
        return (steps.mean() if len(steps) else np.nan, steps.std(ddof=1) if len(steps) > 1 else np.nan)

    results = pd.DataFrame([{"n_fixed": len(fixed), "n_extinct": len(extinct),
                             **dict(zip(["mean_fixation_time", "fixation_time_sd"], mean_sd(fixed))),
                             **dict(zip(["mean_extinction_time", "extinction_time_sd"], mean_sd(extinct)))}
                            for fixed, extinct in graphs])
    plots._add_absorption_time(results)
    pooled = [np.concatenate(runs) for runs in graphs]
    assert np.allclose(results["absorption_time"], [steps.mean() for steps in pooled])
    assert np.allclose(results["absorption_time_se"], [steps.std(ddof=1) / np.sqrt(len(steps)) for steps in pooled])
