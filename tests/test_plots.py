import matplotlib
import pytest

matplotlib.use("Agg")

from moran_graphs import hpc, plan, plots
from moran_graphs.PopulationGraph import PopulationGraph


@pytest.fixture(scope="module")
def pilot_and_stage_two(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setenv("MORAN_GRAPHS_DATA", str(tmp_path))  # for the worker subprocesses
    mp.setattr(plan, "DATA_ROOT", tmp_path)
    zoo = plan.make_zoo("plots-zoo", [
        plan.recipe(PopulationGraph.complete_graph, n_nodes=6),
        plan.recipe(PopulationGraph.cycle_graph, n_nodes=8, random_matches=3),
        plan.recipe(PopulationGraph.star_graph, n_nodes=8),
    ], seed=3)
    plan.save_zoo(zoo)
    hpc.submit_zoo("plots-zoo", workers=2, local=True)
    pilot = plan.make_run("pilot", "plots-zoo", [1.0, 2.0], 2000, seed=4)
    plan.save_run(pilot)
    pilot_report = hpc.submit_run("pilot", workers=2, local=True)
    stage_two = plan.stage_two_run(pilot, pilot_report["results"], "stage-two", seed=5)
    plan.save_run(stage_two)
    hpc.submit_run("stage-two", workers=2, local=True)
    yield "pilot", "stage-two"
    mp.undo()


def test_load_adds_run_and_random_comparison(pilot_and_stage_two):
    pilot, _ = pilot_and_stage_two
    results, hists = plots.load([pilot])
    assert set(results["run"]) == {pilot} == set(hists["run"])
    cycle = results[results["category"] == "Cycle"]
    assert (cycle["n_random_matches"] == 3).all()
    assert cycle["fixation_prob_over_random"].notna().all()
    assert set(hists["outcome"]) <= {1, 0, -1}


def test_main_figures_draw(pilot_and_stage_two):
    pilot, _ = pilot_and_stage_two
    results, _ = plots.load([pilot])
    varying = [p for p in plots.PROPERTIES if results[p].dtype != bool and results[p].nunique() > 1]
    part = results[results["r"] == 2.0]
    plots.precision(results)
    plots.property_grid(part, "fixation_prob", varying)
    plots.random_noise_share(results)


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
