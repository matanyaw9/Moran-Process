import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import functools

    import marimo as mo
    import pandas as pd

    from moran_graphs.plan import DATA_ROOT, load_run
    from moran_graphs.plots import (COLORS, PROPERTIES, RATIO_ERROR_NOTE, graph_gallery, hover_scatter, load,
                                    property_grid, time_violins, versus_random)

    return (
        COLORS,
        DATA_ROOT,
        PROPERTIES,
        RATIO_ERROR_NOTE,
        functools,
        graph_gallery,
        hover_scatter,
        load,
        load_run,
        mo,
        pd,
        property_grid,
        time_violins,
        versus_random,
    )


@app.cell
def _(mo):
    mo.md("""
    # Respiratory size sweeps

    Every graph type as a function of N against random graphs of the same N and E. Reads only
    the report written by `hpc finalize` (`load` raises if it is missing); nothing here
    simulates. How a run went (verification, speed, precision, pilot agreement) is in
    `report.py`. Asymmetric-lung, avian and fish shape sweeps have their own notebooks.

    Mean times are conditional on fixation. `fixation_prob` counts censored runs (hit
    `max_steps`) as not fixed; the verification report says if there were any.

    ## Configuration

    Pick runs, graph types and edge directions below; nothing to edit. The list has every finalized
    run with "size" or "classical" in its name, archived ones included, without the pilots whose
    stage two is done. Each run is loaded on its own and drawn on its own, one run under the other,
    so a Bd and a dB run, or an old and a new batch, can be compared: runs never pool their random
    clouds. The random cloud is always kept, as the reference every graph type is compared to (a
    click on "Random" in a plotly legend hides it).
    """)
    return


@app.cell
def _(COLORS, DATA_ROOT, load_run, mo):
    # Finalized runs only (finalize writes verification.json last), sorted by date across archive/. A pilot is
    # left out once its stage two is done, as in report.py.
    _runs = DATA_ROOT / "runs"
    _finished = [name for name in (str(p.parent.parent.relative_to(_runs)) for p in _runs.glob("**/report/verification.json"))
                 if "size" in name or "classical" in name]
    _pilots = {load_run(name).get("pilot") for name in _finished}
    _batches = sorted((name for name in _finished if name not in _pilots), key=lambda name: name.removeprefix("archive/"))
    _types = [category for category in COLORS if category != "Random"]

    run_choice = mo.ui.multiselect(_batches, value=_batches[-1:], label="runs")
    category_choice = mo.ui.multiselect(_types, value=_types, label="graph types")
    direction_choice = mo.ui.multiselect(["undirected", "directed"], value=["undirected", "directed"], label="edges")
    mo.vstack([run_choice, category_choice, direction_choice])
    return category_choice, direction_choice, run_choice


@app.cell
def _(functools, load):
    # One run per load: each graph is compared with its own run's random cloud, and load refuses to mix Bd and dB.
    # Cached, so choosing one more run loads only that one.
    @functools.cache
    def load_one(run):
        return load([run])

    return (load_one,)


@app.cell
def _(category_choice, direction_choice, load_one, mo, pd, run_choice):
    mo.stop(not run_choice.value, mo.md("Choose a run."))
    _loaded = [load_one(run) for run in run_choice.value]
    _all = pd.concat([_results for _results, _ in _loaded], ignore_index=True)
    hists = pd.concat([_hists for _, _hists in _loaded], ignore_index=True)
    # Random graphs stay whatever the choices are: they are the undirected cloud every type is compared to.
    _directed = [direction == "directed" for direction in direction_choice.value]
    _keep = (_all["category"] == "Random") | (_all["category"].isin(category_choice.value)
                                              & _all["is_directed"].isin(_directed))
    results = _all[_keep]
    results.groupby(["run", "category", "is_directed", "r"])[["fixation_prob", "mean_fixation_time", "n_censored"]].agg(
        ["count", "mean", "min", "max"])
    return hists, results


@app.cell
def _(mo, results):
    def per_run(draw):
        """draw(results of one run) for each chosen run, one under the other under its name. A run draw returns
        None for is left out; one it cannot draw (ValueError, e.g. a shape sweep in versus_random) shows why."""
        items = []
        for run, part in results.groupby("run"):
            try:
                figure = draw(part)
            except ValueError as error:
                figure = mo.md(f"*not drawn: {error}*")
            if figure is not None:
                items += [mo.md(f"### {run}"), figure]
        return mo.vstack(items)

    return (per_run,)


@app.cell
def _(mo):
    mo.md("""
    ## Fixation-time distributions

    Per graph type and N (left) against the matched random cloud (right), one figure per graph
    type and r. Narrow, untailed distributions need few fixed runs for a precise mean; the
    numbers at the bottom are the median CV.
    """)
    return


@app.cell
def _(hists, mo, per_run, time_violins):
    def _violins(results):
        # One figure per graph type: each call gets that type plus the random cloud, so it draws a single row.
        is_random = results["category"] == "Random"
        with_cloud = results[~is_random & (results["n_random_matches"] > 0)]
        figures = []
        for (r, category, directed), _ in with_cloud.groupby(["r", "category", "is_directed"]):
            is_type = (results["category"] == category) & (results["is_directed"] == directed)
            figures.append(time_violins(results[is_type | is_random], hists, r))
        return mo.vstack(figures)

    per_run(_violins)
    return


@app.cell
def _(results):
    results[["run", "name", "category", "n_nodes", "n_edges", "fixation_prob", "fixation_prob_lo",
             "fixation_prob_hi", "fixation_prob_over_random", "mean_fixation_time", "mean_fixation_time_se",
             "mean_fixation_time_over_random", "n_random_matches", "n_censored"]].sort_values(
        "fixation_prob", ascending=False)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Fixation probability and time

    Hover a point to see its graph and recipe. Drag a box (or pick the lasso in the plotly toolbar)
    to draw the selected graphs under the charts; double-click clears the selection.
    """)
    return


@app.cell
def _(hover_scatter, mo, results):
    # Log x: mean times span 154 to 6e7 steps here, so on a linear axis almost every graph sits at 0.
    time_figures = {run: hover_scatter(part, x="mean_fixation_time", y="fixation_prob", marker_by="r")
                    .update_xaxes(type="log") for run, part in results.groupby("run")}
    # in a ui.array, so that a selection in any run's chart reruns the gallery cell
    time_charts = mo.ui.array([mo.ui.plotly(figure) for figure in time_figures.values()])
    mo.vstack([item for run, chart in zip(time_figures, time_charts) for item in (mo.md(f"### {run}"), chart)])
    return time_charts, time_figures


@app.cell
def _(graph_gallery, mo, pd, results, time_charts, time_figures):
    # A selected point is a trace and an index in it; hover_scatter puts the graph's hash first in its customdata.
    _picked = pd.DataFrame(
        [(run, figure.data[point["curveNumber"]].customdata[point["pointIndex"]][0])
         for (run, figure), points in zip(time_figures.items(), time_charts.value) for point in points],
        columns=["run", "hash"])
    mo.stop(_picked.empty, mo.md("*Select points in a chart above to draw their graphs.*"))
    # one drawing per graph, whatever its r values; lungs first, so a box over the cloud cannot crowd them out
    _graphs = (results.merge(_picked.drop_duplicates(), on=["run", "hash"]).drop_duplicates("hash")
               .sort_values("category", key=lambda category: category == "Random", kind="stable"))
    _max_drawn = 24
    _note = f"{len(_graphs)} graphs selected, the first {_max_drawn} drawn." if len(_graphs) > _max_drawn else ""
    mo.vstack([mo.md(_note), graph_gallery(_graphs.head(_max_drawn))])
    return


@app.cell
def _(hover_scatter, per_run):
    per_run(lambda results: hover_scatter(results, "mean_fixation_time", "fixation_time_sd"))
    return


@app.cell
def _(hover_scatter, per_run):
    per_run(lambda results: hover_scatter(results, "r", "fixation_prob") if results["r"].nunique() > 1 else None)
    return


@app.cell
def _(results):
    # Mean steps to absorption, fixed or extinct
    _n_runs = results["n_fixed"] + results["n_extinct"]
    (results["n_fixed"] * results["mean_fixation_time"]
     + results["n_extinct"] * results["mean_extinction_time"]) / _n_runs
    return


@app.cell
def _(RATIO_ERROR_NOTE, mo):
    mo.vstack([mo.md("""
    ## Against the random cloud, across sizes

    Each graph type as a curve over N, against the random graphs with the same N and E (grey:
    their mean and middle 95%, 100 per size). Ratio panels: the graph over the random mean
    (`*_over_random` from `load`), so above 1 the graph fixes more often or slower than random;
    the band is the graph's single value over the random middle 95%, so where it excludes 1 the
    graph stands out (error bars on the ratio: box below). A type needs a cloud at every size and one graph per size, the rest is
    printed. The complete graph has no cloud (no other graph has its N and E); its exact theory
    is the dashed well-mixed line. The random graphs are undirected, so for directed types the
    cloud matches N and E but not the edge directions.

    Thick pale red line (Bd runs only, `theory.py` has no dB formulas): the theory formula from `theory.py` (written out in the legend), the
    anchor the simulated points should sit on within their error bars. Fixation probability and
    time for the cycle (both directions), directed line and directed star; fixation probability
    only for the star (no time formula yet) and for the directed single-root trees (line, star,
    mammalian, fish: only a mutant on the root fixes, so fixation probability = 1/N whatever r).
    """), mo.callout(mo.md(RATIO_ERROR_NOTE), kind="info")])
    return


@app.cell
def _(mo, per_run, versus_random):
    _animals = ["Mammalian lung", "Asymmetric lung", "Avian lung", "Fish gill"]  # the rest are classical graphs

    def _versus_random(results):
        # One figure per r, direction and kind (animal or not). It needs no random rows: each graph carries the
        # summary of its cloud from load.
        graphs = results[results["category"] != "Random"]
        figures = []
        for (r, directed, animal), part in graphs.groupby(["r", "is_directed", graphs["category"].isin(_animals)]):
            if part["n_random_matches"].gt(0).any():  # else nothing to draw, e.g. the complete graph alone
                fig = versus_random(part, directed)
                fig.suptitle(f"{'Animal' if animal else 'Non-animal'} graphs. {fig.get_suptitle()}")
                figures.append(fig)
        return mo.vstack(figures)

    per_run(_versus_random)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Structural properties

    One panel per property. Look for properties where the respiratory graphs sit outside the
    random cloud.
    """)
    return


@app.cell
def _(PROPERTIES, mo, per_run, property_grid):
    def _grids(results):
        varying = [p for p in PROPERTIES if results[p].dtype != bool and results[p].nunique() > 1]
        figures = [property_grid(results, y, varying) for y in ("fixation_prob", "mean_fixation_time")]
        for fig in figures:
            fig.suptitle(f"r = {sorted(results['r'].unique().tolist())}")
        return mo.vstack(figures)

    per_run(_grids)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Ad hoc

    Any two columns of `results` (every chosen run, with a `run` column), or a subset of it.
    `per_run(draw)` draws `draw(results of one run)` for each run; drawing several runs in one
    figure would put the same graph in it once per run. `hover=[...]` picks the columns shown on
    hover (default N, E, r, run, recipe). `scatter(ax, df, x, y)` draws the same thing on a
    matplotlib axis.
    """)
    return


@app.cell
def _(hover_scatter, per_run):
    per_run(lambda results: hover_scatter(results, "degree_std", "average_shortest_path_length"))
    return


if __name__ == "__main__":
    app.run()
