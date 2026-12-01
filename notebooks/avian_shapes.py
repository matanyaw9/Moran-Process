import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd

    from moran_graphs import theory
    from moran_graphs.plots import COLORS, LABELS, RATIO_ERROR_NOTE, heatmap, lines, load, stamp, time_violins
    from moran_graphs.PopulationGraph import PopulationGraph

    return (
        COLORS,
        LABELS,
        PopulationGraph,
        RATIO_ERROR_NOTE,
        heatmap,
        json,
        lines,
        load,
        mo,
        np,
        nx,
        pd,
        plt,
        stamp,
        theory,
        time_violins,
    )


@app.cell
def _(mo):
    mo.md("""
    # Avian shape sweep

    Avian lungs at fixed size with the shape swept: `n_parabronchi` x `l_parabronchi` = 2^k for
    k = 4 ... 10, so N = 2^k + 3 (19 to 1027) and `n_parabronchi` runs over every power of two
    (56 shapes), each undirected and directed. Each undirected shape has 100 random graphs of
    its own N and E. Reads only the report written by `hpc finalize` (`load` raises if it is
    missing); nothing here simulates. How a run went is in `report.py`.

    Mean times are conditional on fixation. `fixation_prob` counts censored runs (hit
    `max_steps`) as not fixed; the verification report says if there were any.

    The six shapes at N = 35 (`n_parabronchi` x `l_parabronchi` = 32): posterior air sac left,
    anterior right, trachea at the bottom. `n_parabronchi` = E - N + 1 is the number of
    independent cycles: n = 1 is the cycle C_N, and l = 1 joins every parabronchus straight to
    both air sacs, a double hub.
    """)


@app.cell
def _(COLORS, PopulationGraph, nx, plt):
    _shapes = [(2**a, 2**(5 - a)) for a in range(6)]
    _fig, _axes = plt.subplots(1, len(_shapes), figsize=(15, 2.5), layout="constrained")
    for _ax, (_n, _l) in zip(_axes, _shapes):
        _lung = PopulationGraph.avian_graph(n_parabronchi=_n, l_parabronchi=_l).graph
        nx.draw(_lung, nx.get_node_attributes(_lung, "pos"), ax=_ax, node_size=8, width=0.5,
                node_color=COLORS["Avian lung"])
        _ax.set_title(f"n = {_n}, l = {_l}", fontsize=9)
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## Configuration

    The only cell to edit. The dropdown picks the run or its dB twin
    (one run at a time: `load` refuses to mix Bd and dB runs). Each figure is a list of rows of
    panels, `(column, title, scale)`; any column listed under Load can go in a panel.
    """)


@app.cell
def _(mo):
    run_choice = mo.ui.dropdown(
        ["2026-11-18-avian-shape-sweep", "2026-11-18-avian-shape-sweep-dB"],
        value="2026-11-18-avian-shape-sweep", label="run")
    run_choice
    return (run_choice,)


@app.cell
def _(LABELS, run_choice):
    RUNS = [run_choice.value]
    R_VALUES = [1.1]  # the figures need exactly one
    # any two of "n_nodes", "n_parabronchi", "l_parabronchi"; N = n x l + 3 fixes the third
    X = "n_parabronchi"  # x axis of the lines, columns of the heatmaps
    BY = "n_nodes"  # one line per value, rows of the heatmaps
    UNDIRECTED_PANELS = [
        [("fixation_prob", LABELS["fixation_prob"], "linear"),
         ("fixation_prob_over_random", LABELS["fixation_prob_over_random"], "linear"),
         ("fixation_prob_random_percentile", "fixation probability, random percentile", "linear")],
        [("mean_fixation_time", LABELS["mean_fixation_time"], "log"),
         ("mean_fixation_time_over_random", LABELS["mean_fixation_time_over_random"], "log"),
         ("mean_fixation_time_random_percentile", "mean fixation time, random percentile", "linear")],
    ]
    DIRECTED_PANELS = [
        [("fixation_prob", f"{LABELS['fixation_prob']}, directed", "linear"),
         ("fixation_prob_over_undirected", "fixation probability, directed / undirected", "linear"),
         ("fixation_prob_over_random", f"{LABELS['fixation_prob_over_random']}, directed", "linear")],
        [("mean_fixation_time", f"{LABELS['mean_fixation_time']}, directed", "log"),
         ("mean_fixation_time_over_undirected", "mean fixation time, directed / undirected", "log"),
         ("mean_fixation_time_over_random", f"{LABELS['mean_fixation_time_over_random']}, directed", "log")],
    ]
    return BY, DIRECTED_PANELS, RUNS, R_VALUES, UNDIRECTED_PANELS, X


@app.cell
def _(mo):
    mo.md("""
    ## Load

    Three tables: `undirected` and `directed` avian shapes, and `random`. Besides the report's
    columns (`<metric>` is `fixation_prob` or `mean_fixation_time`):

    - `n_parabronchi`, `l_parabronchi`: the shape. A random graph gets those of the avian shape
      it matches (E - N + 1, and (N - 3) / that), so it sits under that shape on any axis.
    - `<metric>_over_random` (from `load`): over the mean of the random graphs with the same N,
      E and r, with a 95% interval `_lo`/`_hi` on the log ratio. Directed shapes have the same
      N and E, but the random graphs are undirected.
    - `<metric>_random_percentile`: the share of those random graphs below the shape, in %.
      Every random graph ran as many repeats as the shape, so it carries the same Monte Carlo
      noise, which makes the percentile a fair test of "just another random graph".
      `<metric>_stands_out` (from `load`) is True outside their middle 95% (below 2.5 or above
      97.5).
    - Directed only, `<metric>_over_undirected`: over the same shape undirected, with a 95%
      interval `_lo`/`_hi` on the log ratio (Katz for `fixation_prob`, delta method for time)
      and `_stands_out` where the interval excludes 1.

    `_lo`/`_hi` give error bars in the line plots, `_stands_out` bold cells in the heatmaps.
    """)


@app.cell
def _(RUNS, R_VALUES, json, load, pd):
    _all, hists = load(RUNS)
    results = _all[_all["r"].isin(R_VALUES)]

    _size = ["n_nodes", "n_edges", "r"]
    metrics = ["fixation_prob", "mean_fixation_time"]

    _random = results[results["category"] == "Random"]
    random = _random.assign(n_parabronchi=_random["n_edges"] - _random["n_nodes"] + 1,  # avian E = N - 1 + n_parabronchi
                            l_parabronchi=lambda df: (df["n_nodes"] - 3) / df["n_parabronchi"])
    _avian = results[results["category"] == "Avian lung"]
    _recipe = pd.json_normalize(_avian["kwargs"].map(json.loads).tolist()).set_index(_avian.index)
    _avian = _avian.assign(n_parabronchi=_recipe["n_parabronchi"], l_parabronchi=_recipe["l_parabronchi"])

    _pairs = _avian[_size + metrics].reset_index().merge(random[_size + metrics], on=_size, suffixes=("", "_random"))
    _below = pd.DataFrame({f"{y}_random_percentile": 100 * (_pairs[f"{y}_random"] < _pairs[y]) for y in metrics})
    avian = _avian.join(_below.groupby(_pairs["index"]).mean())
    return avian, hists, metrics, random, results


@app.cell
def _(avian, metrics, np, random):
    # SE of the log: Katz for a proportion, sqrt((1 - fixation_prob) / n_fixed); delta method for a mean, SE / mean
    _avian = avian.assign(fixation_prob_log_se=np.sqrt((1 - avian["fixation_prob"]) / avian["n_fixed"]),
                          mean_fixation_time_log_se=avian["mean_fixation_time_se"] / avian["mean_fixation_time"])
    undirected, _directed = _avian[~_avian["is_directed"]], _avian[_avian["is_directed"]]

    _shape = ["n_nodes", "n_parabronchi"]  # any two of N, n, l identify a shape
    _log_se = [f"{y}_log_se" for y in metrics]
    _directed = _directed.join(undirected.set_index(_shape)[metrics + _log_se], on=_shape, rsuffix="_undirected")
    for _y in metrics:
        _ratio = _directed[_y] / _directed[f"{_y}_undirected"]
        _spread = np.exp(1.96 * np.hypot(_directed[f"{_y}_log_se"], _directed[f"{_y}_log_se_undirected"]))
        _lo, _hi = _ratio / _spread, _ratio * _spread
        _directed = _directed.assign(**{f"{_y}_over_undirected": _ratio, f"{_y}_over_undirected_lo": _lo,
                                        f"{_y}_over_undirected_hi": _hi,
                                        f"{_y}_over_undirected_stands_out": (_lo > 1) | (_hi < 1)})
    directed = _directed
    print(f"{len(undirected)} undirected and {len(directed)} directed avian graphs, {len(random)} random graphs")
    return directed, undirected


@app.cell
def _(mo):
    mo.md("""
    Fixation-time distributions per graph type and N (left) against the matched random cloud
    (right), one figure per r. Narrow, untailed distributions need few fixed runs for a precise
    mean; the numbers at the bottom are the median CV. Where several graphs share a type and N,
    their runs are pooled, so the left half also includes differences between shapes.
    """)


@app.cell
def _(hists, mo, results, time_violins):
    mo.vstack([time_violins(results, hists, _r) for _r in sorted(results["r"].unique())])


@app.cell
def _(mo):
    mo.md("""
    ## Check: n = 1 is the cycle

    With one parabronchus the avian graph is the cycle C_N, undirected or directed, whose
    fixation probability and time are exact (`theory.cycle`, Bd). The simulation should agree
    within its 95% interval (Wilson for `fixation_prob`, 1.96 SE for time); that is 28
    comparisons (14 rows, fixation probability and time), so one or two misses are expected by
    chance. Bd runs only: `theory.py` has no dB formulas.
    """)


@app.cell
def _(avian, mo, np, theory):
    mo.stop(avian["update_rule"].iloc[0] != "Bd", mo.md("A dB run: `theory.cycle` is Bd only, so no check."))
    _cycles = avian[avian["n_parabronchi"] == 1].sort_values(["is_directed", "n_nodes"])
    _exact = np.array([theory.cycle(N, r) for N, r in zip(_cycles["n_nodes"], _cycles["r"])])
    _check = _cycles[["name", "fixation_prob_lo", "fixation_prob", "fixation_prob_hi", "mean_fixation_time",
                      "mean_fixation_time_se"]].assign(fixation_prob_exact=_exact[:, 0], time_exact=_exact[:, 1])
    _check["fixation_prob_ok"] = _check["fixation_prob_exact"].between(_check["fixation_prob_lo"],
                                                                       _check["fixation_prob_hi"])
    _check["time_ok"] = (_check["mean_fixation_time"] - _check["time_exact"]).abs() <= 1.96 * _check["mean_fixation_time_se"]
    _check.round(4)


@app.cell
def _(RATIO_ERROR_NOTE, mo):
    mo.vstack([mo.md("""
    ## Shape across sizes

    One line per `BY` against `X`, with `UNDIRECTED_PANELS`, all set in Configuration. With the
    default (x = `n_parabronchi`, one line per N) the left end of each line is the cycle, the
    right end the double hub. Undirected only, because the random graphs are undirected;
    directed is at the end. With the default panels:

    - **Left:** fixation probability and mean fixation time (given fixation).
    - **Middle:** the same over the mean random graph with the same N and E. Above 1 the shape
      fixes more often (top) or slower (bottom) than a random graph with as many cycles. Grey
      here is each random graph over that same mean: the spread a shape has to leave to stand
      out.
    - **Right:** the shape's percentile among those random graphs. The grey band is their
      middle 95%; a line leaving it stands out.

    Error bars are 95% intervals (Wilson for `fixation_prob`, 1.96 SE for time; in the middle, see
    the box below).
    """), mo.callout(mo.md(RATIO_ERROR_NOTE), kind="info")])


@app.cell
def _(
    BY,
    COLORS,
    R_VALUES,
    UNDIRECTED_PANELS,
    X,
    lines,
    plt,
    random,
    stamp,
    undirected,
):
    _n_rows, _n_columns = len(UNDIRECTED_PANELS), max(map(len, UNDIRECTED_PANELS))
    _fig, _axes = plt.subplots(_n_rows, _n_columns, figsize=(7 * _n_columns, 5 * _n_rows), squeeze=False,
                               layout="constrained")
    for _ax_row, _panel_row in zip(_axes, UNDIRECTED_PANELS):
        for _ax, (_y, _title, _scale) in zip(_ax_row, _panel_row):
            if _y in random:  # columns the random graphs have too
                _ax.scatter(random[X], random[_y], s=8, alpha=0.5, linewidths=0, color=COLORS["Random"],
                            label="random graphs, same N and E")
            lines(_ax, undirected, X, _y, by=BY)
            if "_over_" in _y:
                _ax.axhline(1, color="0.2", lw=1)
            if _y.endswith("_percentile"):
                _ax.axhspan(2.5, 97.5, color=COLORS["Random"], alpha=0.3, lw=0)
            _ax.set_xscale("log", base=2)
            _ax.set(yscale=_scale, ylabel=_title)
    _fig.legend(*_axes[0, 0].get_legend_handles_labels(), loc="outside right center", frameon=False, fontsize=9)
    _fig.suptitle(f"Undirected avian shapes against random graphs of the same N and E, r = {R_VALUES}")
    stamp(_fig, undirected)


@app.cell
def _(mo):
    mo.md("""
    ### Heatmaps over the same two axes

    The same panels, one cell per (`BY`, `X`).

    - **Values:** time is on a log color scale because it grows by orders of magnitude with N,
      so those panels mostly show N.
    - **Over the mean random graph**, which takes N out: red above 1, blue below, symmetric
      around 1, linear for fixation probability and log for time (so x2 and x1/2 are equally
      strong). **Bold** (in the value panels too): the shape is outside the middle 95% of its
      random graphs. Even a shape that is just another random graph lands there about 6% of
      the time, so expect about 3 bold cells per panel by chance.
    - **Percentiles:** 50 is a typical random graph, 0 or 100 beyond all of them.

    Grey: no shape there, since `n_parabronchi` x `l_parabronchi` = N - 3 runs only from 16 to
    1024.
    """)


@app.cell
def _(
    BY,
    LABELS,
    R_VALUES,
    UNDIRECTED_PANELS,
    X,
    heatmap,
    plt,
    stamp,
    undirected,
):
    _n_rows, _n_columns = len(UNDIRECTED_PANELS), max(map(len, UNDIRECTED_PANELS))
    _fig, _axes = plt.subplots(_n_rows, _n_columns, figsize=(8 * _n_columns, 4.5 * _n_rows), squeeze=False,
                               layout="constrained")
    for _ax_row, _panel_row in zip(_axes, UNDIRECTED_PANELS):
        for _ax, (_y, _title, _scale) in zip(_ax_row, _panel_row):
            heatmap(_ax, undirected, X, _y, BY, _title, _scale)
    _fig.suptitle(f"Undirected avian shapes over {LABELS.get(BY, BY)} and {LABELS.get(X, X)}, r = {R_VALUES}")
    stamp(_fig, undirected)


@app.cell
def _(mo):
    mo.md("""
    ## Directed: one-way airflow

    In the bird, air flows one way: posterior air sac, parabronchi, anterior air sac, trachea,
    back to the posterior sac. The directed avian graph follows that flow and stays strongly
    connected. It keeps every edge, pointed one way, so it has the same N and E as the
    undirected shape. With the default `DIRECTED_PANELS`:

    - **Middle:** over the undirected graph of the same shape, the effect of the one-way flow
      alone. Above 1 (red) it raises fixation probability (top) or slows fixation (bottom).
      **Bold**: the 95% interval excludes 1. The n = 1 shapes are the cycle, where directed and
      undirected are equal in theory, so they show the noise level.
    - **Right:** over the mean random graph with the same N and E. The random graphs are
      undirected, so this mixes shape and one-way flow: it equals middle x (undirected /
      random) from the heatmaps above. **Bold**: outside the middle 95% of the random graphs.
    """)


@app.cell
def _(BY, DIRECTED_PANELS, LABELS, R_VALUES, X, directed, heatmap, plt, stamp):
    _n_rows, _n_columns = len(DIRECTED_PANELS), max(map(len, DIRECTED_PANELS))
    _fig, _axes = plt.subplots(_n_rows, _n_columns, figsize=(8 * _n_columns, 4.5 * _n_rows), squeeze=False,
                               layout="constrained")
    for _ax_row, _panel_row in zip(_axes, DIRECTED_PANELS):
        for _ax, (_y, _title, _scale) in zip(_ax_row, _panel_row):
            heatmap(_ax, directed, X, _y, BY, _title, _scale)
    _fig.suptitle(f"Directed avian shapes over {LABELS.get(BY, BY)} and {LABELS.get(X, X)}, r = {R_VALUES}")
    stamp(_fig, directed)


if __name__ == "__main__":
    app.run()
