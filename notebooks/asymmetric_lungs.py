import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import pandas as pd

    from moran_graphs.plots import COLORS, LABELS, RATIO_ERROR_NOTE, heatmap, lines, load, stamp, sweep, time_violins
    from moran_graphs.PopulationGraph import PopulationGraph
    return (COLORS, LABELS, PopulationGraph, RATIO_ERROR_NOTE, heatmap, json, lines, load, mo, nx, pd, plt, stamp,
            sweep, time_violins)


@app.cell
def _(mo):
    mo.md("""
    # Asymmetric lungs

    Runs that sweep `asymmetric_lung_graph` over `flow_ratio`, at one target size or
    several, with random matches. Other respiratory runs go in `size_sweep.py`, whose
    cross-size section needs one graph per type and size; how a run went is in `report.py`.
    Reads only the report written by `hpc finalize` (`load` raises if it is missing); nothing
    here simulates.

    Mean times are conditional on fixation. `fixation_prob` counts censored runs (hit
    `max_steps`) as not fixed; the verification report says if there were any.

    The trees at each swept `flow_ratio`, `n_nodes` = 31: trachea on top, one row per
    generation, major daughter to the left.
    """)
    return


@app.cell
def _(COLORS, PopulationGraph, nx, plt):
    _fig, _axes = plt.subplots(1, 10, figsize=(15, 2.5), layout="constrained")
    for _ax, _flow_ratio in zip(_axes, [0.1, 0.15, 0.2, 0.25, 0.3, 0.326, 0.35, 0.4, 0.45, 0.5]):
        _lung = PopulationGraph.asymmetric_lung_graph(_flow_ratio, n_nodes=31).graph
        nx.draw(_lung, nx.get_node_attributes(_lung, "pos"), ax=_ax, node_size=8, width=0.5,
                node_color=COLORS["Asymmetric lung"])
        _ax.set_title(f"{_flow_ratio} (N = {_lung.number_of_nodes()})", fontsize=8)
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Configuration

    The only cell to edit. The dropdown picks a run or its dB twin, at one size or across sizes. One run at a time: `load` refuses to mix Bd and dB runs.
    """)
    return


@app.cell
def _(mo):
    run_choice = mo.ui.dropdown(
        ["2026-11-25-asymmetric-lungs-size-sweep-stage-two", "2026-11-25-asymmetric-lungs-size-sweep-dB-stage-two",
         "2026-11-18-asymmetric-lungs", "2026-11-18-asymmetric-lungs-dB"],
        value="2026-11-25-asymmetric-lungs-size-sweep-stage-two", label="run")
    run_choice
    return (run_choice,)


@app.cell
def _(run_choice):
    RUNS = [run_choice.value]
    R_VALUES = [1.1]  # the per-r figures need exactly one
    HUMAN_FLOW_RATIO = 0.326  # Kundu & Panchagnula 2023, the asymmetric_lung_graph default
    return RUNS, HUMAN_FLOW_RATIO, R_VALUES


@app.cell
def _(RUNS, R_VALUES, load):
    _all, hists = load(RUNS)
    print(f"{_all['hash'].nunique()} graphs, r values {sorted(_all['r'].unique().tolist())}")
    results = _all[_all["r"].isin(R_VALUES)]
    results.groupby(["category", "r"])[["fixation_prob", "mean_fixation_time", "n_censored"]].agg(
        ["count", "mean", "min", "max"])
    return hists, results


@app.cell
def _(mo):
    mo.md("""
    Fixation-time distributions, one row per `flow_ratio` and a split violin per N: the lung on
    the left, its matched random cloud on the right. Narrow, untailed distributions need few
    fixed runs for a precise mean; the numbers at the bottom are the median CV.
    """)
    return


@app.cell
def _(hists, json, mo, results, time_violins):
    # one row per flow_ratio; random graphs have none, so they only appear as clouds
    _flow_ratio = results["kwargs"].map(lambda kwargs: json.loads(kwargs).get("flow_ratio"))
    mo.vstack([time_violins(results.assign(flow_ratio=_flow_ratio), hists, _r, rows="flow_ratio")
               for _r in sorted(results["r"].unique())])
    return


@app.cell
def _(RATIO_ERROR_NOTE, mo):
    mo.vstack([mo.md("""
    ## Parameter sweep

    One category against a kwarg of its recipe, e.g. the asymmetric lungs against
    `flow_ratio`. Points are colored by N, because `n_nodes` is only a target and the built
    tree's N moves with the sweep. Grey bars: the random graphs with the same N and E (middle
    95%), at the same x. Bottom row: each graph over the mean of those random graphs
    (`*_over_random` columns, added by `load`), which takes N out of the comparison. Error bars
    there are the ratio's 95% interval (box below); the spread of the random graphs (grey) is the reference
    for standing out.

    Several kwarg values can build the same graph; the duplicates are dropped, so each point is
    the first value that built its graph (see the `graphs` warning in the verification report).

    Dashed line: the human lung, `flow_ratio` = 0.326. In 2026-11-18-asymmetric-lungs it builds
    the same tree as 0.32, so that point (N = 33) is the human tree.
    """), mo.callout(mo.md(RATIO_ERROR_NOTE), kind="info")])
    return


@app.cell
def _(COLORS, HUMAN_FLOW_RATIO, R_VALUES, plt, results, stamp, sweep):
    _fig, _axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained", sharex=True)
    _ys = ("fixation_prob", "mean_fixation_time", "fixation_prob_over_random", "mean_fixation_time_over_random")
    for _ax, _y in zip(_axes.flat, _ys):
        _points = sweep(_ax, results, "Asymmetric lung", "flow_ratio", _y)
        if _y.endswith("_over_random"):
            _ax.axhline(1, color=COLORS["Random"], lw=1)
        _ax.axvline(HUMAN_FLOW_RATIO, color="0.2", ls="--", lw=1, label=f"human lung ({HUMAN_FLOW_RATIO})")
    _fig.colorbar(_points, ax=_axes, label="N")
    _axes[0, 0].legend(frameon=False)
    _fig.suptitle(f"r = {R_VALUES}")
    stamp(_fig, results)
    return


@app.cell
def _(RATIO_ERROR_NOTE, mo):
    mo.vstack([mo.md("""
    ## Asymmetric lungs across sizes

    For a run that sweeps `flow_ratio` at several target sizes (`n_nodes` in the recipe),
    e.g. 2026-11-25-asymmetric-lungs-size-sweep. One line per `flow_ratio` against the built N,
    which misses the target by a few percent; grey: the random trees.

    - **Left:** fixation probability and mean fixation time (given fixation).
    - **Right:** the same divided by the mean random tree with the same N and E
      (`*_over_random` from `load`), as in `versus_random`. Above 1 the lung fixes more often
      (top) or slower (bottom) than random. Grey here is each random tree over that same mean:
      the spread a lung has to leave to stand out.

    Error bars are 95% intervals (Wilson for `fixation_prob`, 1.96 SE for time; on the right, see
    the box below).
    """), mo.callout(mo.md(RATIO_ERROR_NOTE), kind="info")])
    return


@app.cell
def _(LABELS, json, pd, results):
    _lungs = results[results["category"] == "Asymmetric lung"]
    _recipe = pd.json_normalize(_lungs["kwargs"].map(json.loads).tolist()).set_index(_lungs.index)
    lungs = _lungs.assign(flow_ratio=_recipe["flow_ratio"], **{"target N": _recipe["n_nodes"]})
    panels = [(y, LABELS[y], "log" if "time" in y else "linear")
              for y in ("fixation_prob", "fixation_prob_over_random", "mean_fixation_time",
                        "mean_fixation_time_over_random")]
    return lungs, panels


@app.cell
def _(COLORS, HUMAN_FLOW_RATIO, R_VALUES, lines, lungs, panels, plt, results, stamp):
    _random = results[results["category"] == "Random"]
    _human = lungs[lungs["flow_ratio"] == HUMAN_FLOW_RATIO].sort_values("n_nodes")
    _fig, _axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    for _ax, (_y, _ylabel, _yscale) in zip(_axes.flat, panels):
        _ax.scatter(_random["n_nodes"], _random[_y], s=8, alpha=0.5, linewidths=0, color=COLORS["Random"],
                    label="random trees")
        lines(_ax, lungs, "n_nodes", _y, by="flow_ratio", cmap="plasma")
        _ax.plot(_human["n_nodes"], _human[_y], color="0.1", ls="--", lw=1.5, zorder=4, label="human lung")
        if _y.endswith("_over_random"):
            _ax.axhline(1, color="0.2", lw=1)
        _ax.set(xscale="log", yscale=_yscale, ylabel=_ylabel)
    _fig.legend(*_axes[0, 0].get_legend_handles_labels(), loc="outside right center", frameon=False, fontsize=9)
    _fig.suptitle(f"Asymmetric lungs across sizes against random trees of the same N and E, r = {R_VALUES}")
    stamp(_fig, results)
    return


@app.cell
def _(mo):
    mo.md("""
    ### Heatmaps over target N and flow_ratio

    The four panels of the line plots above, one cell per (target N, `flow_ratio`).

    - **Left:** fixation probability and mean fixation time (given fixation). Time is on a log
      color scale because it grows by orders of magnitude with N, so these panels mostly show N.
    - **Right:** the same over the mean random tree with the same N and E, which takes N out:
      what is left is the effect of `flow_ratio` at each size. Above 1 (red) the lung fixes more
      often (top) or slower (bottom) than random. Bold: outside the middle 95% of the random
      trees. Symmetric around 1: linear for fixation probability, log for time (so x2 and x1/2
      are equally strong).

    Grey: a `flow_ratio` that built the same tree as a smaller one at that size, dropped as a
    duplicate. Boxed column: the human lung.
    """)
    return


@app.cell
def _(HUMAN_FLOW_RATIO, R_VALUES, heatmap, lungs, panels, plt, stamp):
    _fig, _axes = plt.subplots(2, 2, figsize=(16, 9), layout="constrained")
    for _ax, (_y, _label, _yscale) in zip(_axes.flat, panels):
        _grid = heatmap(_ax, lungs, "flow_ratio", _y, "target N", _label, _yscale)
        _human_column = _grid.columns.get_loc(HUMAN_FLOW_RATIO)
        _ax.add_patch(plt.Rectangle((_human_column - 0.5, -0.5), 1, len(_grid), fill=False, lw=1.5))
        _ax.tick_params(axis="x", labelrotation=45)
    _fig.suptitle(f"Asymmetric lungs over target N and flow_ratio, r = {R_VALUES}")
    stamp(_fig, lungs)
    return


if __name__ == "__main__":
    app.run()
