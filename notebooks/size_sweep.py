import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from moran_graphs.plots import PROPERTIES, hover_scatter, load, property_grid, time_violins, versus_random
    return PROPERTIES, hover_scatter, load, mo, property_grid, time_violins, versus_random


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

    The only cell to edit. The dropdown picks the archived run, its rerun or the rerun's dB twin;
    open the notebook twice to compare them side by side. One run at a time: never load a run
    together with its pilot or stage two, their random clouds would be pooled (and `load` refuses
    to mix Bd and dB runs).
    """)
    return


@app.cell
def _(mo):
    run_choice = mo.ui.dropdown(
        ["archive/2026-10-14-respiratory-size-sweep-2", "2026-11-18-respiratory-size-sweep",
         "2026-11-18-respiratory-size-sweep-dB"],
        value="archive/2026-10-14-respiratory-size-sweep-2", label="run")
    run_choice
    return (run_choice,)


@app.cell
def _(run_choice):
    RUNS = [run_choice.value]
    R_VALUES = [1.1]  # the per-r figures need exactly one
    DIRECTED = [False, True]  # [False] undirected only, [True] directed only
    return RUNS, DIRECTED, R_VALUES


@app.cell
def _(RUNS, DIRECTED, PROPERTIES, R_VALUES, load):
    _all, hists = load(RUNS)
    print(f"{_all['hash'].nunique()} graphs, r values {sorted(_all['r'].unique().tolist())}")
    # Random graphs stay whatever DIRECTED is: they are the undirected cloud every type is compared to.
    _keep = _all["r"].isin(R_VALUES) & (_all["is_directed"].isin(DIRECTED) | (_all["category"] == "Random"))
    results = _all[_keep]
    varying = [p for p in PROPERTIES if results[p].dtype != bool and results[p].nunique() > 1]
    results.groupby(["category", "is_directed", "r"])[["fixation_prob", "mean_fixation_time", "n_censored"]].agg(
        ["count", "mean", "min", "max"])
    return hists, results, varying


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
def _(hists, mo, results, time_violins):
    # One figure per graph type: each call gets that type plus the random cloud, so it draws a single row.
    _is_random = results["category"] == "Random"
    _with_cloud = results[~_is_random & (results["n_random_matches"] > 0)]
    _figures = []
    for _r in sorted(results["r"].unique()):
        for (_category, _directed), _ in _with_cloud[_with_cloud["r"] == _r].groupby(["category", "is_directed"]):
            _is_type = (results["category"] == _category) & (results["is_directed"] == _directed)
            _figures.append(time_violins(results[_is_type | _is_random], hists, _r))
    mo.vstack(_figures)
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

    Hover a point to see its graph and recipe.
    """)
    return


@app.cell
def _(hover_scatter, results):
    # Log x: mean times span 154 to 6e7 steps here, so on a linear axis almost every graph sits at 0.
    hover_scatter(results, x="mean_fixation_time", y="fixation_prob", marker_by="r").update_xaxes(type="log")
    return


@app.cell
def _(hover_scatter, results):
    hover_scatter(results, "mean_fixation_time", "fixation_time_sd")
    return


@app.cell
def _(hover_scatter, results):
    hover_scatter(results, "r", "fixation_prob") if results["r"].nunique() > 1 else None
    return


@app.cell
def _(results):
    # Mean steps to absorption, fixed or extinct
    _n_runs = results["n_fixed"] + results["n_extinct"]
    (results["n_fixed"] * results["mean_fixation_time"]
     + results["n_extinct"] * results["mean_extinction_time"]) / _n_runs
    return


@app.cell
def _(mo):
    mo.md("""
    ## Against the random cloud, across sizes

    Each graph type as a curve over N, against the random graphs with the same N and E (grey:
    their mean and middle 95%, 100 per size). Ratio panels: the graph over the random mean
    (`*_over_random` from `load`), so above 1 the graph fixes more often or slower than random;
    the band is the graph's single value over the random middle 95%, so where it excludes 1 the
    graph stands out. A type needs a cloud at every size and one graph per size, the rest is
    printed. The complete graph has no cloud (no other graph has its N and E); its exact theory
    is the dashed well-mixed line. The random graphs are undirected, so for directed types the
    cloud matches N and E but not the edge directions.

    Thick pale red line (Bd runs only, `theory.py` has no dB formulas): the theory formula from `theory.py` (written out in the legend), the
    anchor the simulated points should sit on within their error bars. Fixation probability and
    time for the cycle (both directions), directed line and directed star; fixation probability
    only for the star (no time formula yet) and for the directed single-root trees (line, star,
    mammalian, fish: only a mutant on the root fixes, so fixation probability = 1/N whatever r).
    """)
    return


@app.cell
def _(DIRECTED, mo, results, versus_random):
    _animals = ["Mammalian lung", "Asymmetric lung", "Avian lung", "Fish gill"]  # the rest are classical graphs
    _is_animal = results["category"].isin(_animals)
    _is_random = results["category"] == "Random"
    _figures = []
    for _directed in DIRECTED:
        for _name, _graphs in (("Animal", _is_animal), ("Non-animal", ~_is_animal & ~_is_random)):
            _fig = versus_random(results[_graphs | _is_random], _directed)
            _fig.suptitle(f"{_name} graphs. {_fig.get_suptitle()}")
            _figures.append(_fig)
    mo.vstack(_figures)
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
def _(R_VALUES, property_grid, results, varying):
    _fig = property_grid(results, "fixation_prob", varying)
    _fig.suptitle(f"r = {R_VALUES}")
    _fig
    return


@app.cell
def _(R_VALUES, property_grid, results, varying):
    _fig = property_grid(results, "mean_fixation_time", varying)
    _fig.suptitle(f"r = {R_VALUES}")
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Ad hoc

    Any two columns of `results`, or a subset of it. `hover=[...]` picks the columns shown on
    hover (default N, E, r, run, recipe). `scatter(ax, df, x, y)` draws the same thing on a
    matplotlib axis.
    """)
    return


@app.cell
def _(hover_scatter, results):
    hover_scatter(results, "degree_std", "average_shortest_path_length")
    return


if __name__ == "__main__":
    app.run()
