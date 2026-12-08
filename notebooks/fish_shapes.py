import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md("""
    # Fish gill shape sweep

    Fish gills at fixed size with the shape swept in three parameters: `n_rods` filaments along
    the arch, `l_rod` center nodes per filament, and `lamellae` lamellae per center node, so

    `N = n_rods * (1 + l_rod * (1 + lamellae))`

    and N runs over the powers of two from 16 to 1024 (146 shapes). Every fish graph is a
    **tree**, E = N - 1, so each shape is compared with 100 random trees of the same N.

    **The sweep is 3-D but each size is 2-D.** The product above pins the third parameter once
    N and two others are fixed, so a size is a grid over (`n_rods`, `l_rod`) with `lamellae`
    implied. That grid is ragged, since `l_rod` must divide `N / n_rods - 1`: at N = 1024 only
    38 of the 200 (`n_rods`, `l_rod`) pairs exist. The figures below therefore plot the shapes
    that exist as points rather than filling a matrix.

    Reads only the report written by `hpc finalize` (`load` raises if it is missing); nothing
    here simulates. How a run went is in `report.py`.

    Mean times are conditional on fixation. `fixation_prob` counts censored runs (hit
    `max_steps`) as not fixed; the verification report says if there were any.

    Six of the 16 shapes at N = 64, from the bushiest to the thinnest: the arch runs
    vertically, filaments to the right, lamellae fanned out from each center node. `lamellae`
    sets the largest degree (a center node holds `lamellae` lamellae plus its two neighbors),
    so the first panel is the star K_{1,63} and the last is the path P_64.
    """)


@app.cell
def _(COLORS, PopulationGraph, nx, plt):
    _shapes = [(1, 1, 62), (1, 3, 20), (4, 1, 14), (8, 1, 6), (16, 1, 2), (1, 63, 0)]
    _fig, _axes = plt.subplots(1, len(_shapes), figsize=(15, 2.8), layout="constrained")
    for _ax, (_n, _l, _f) in zip(_axes, _shapes):
        _gill = PopulationGraph.fish_graph(n_rods=_n, l_rod=_l, lamellae=_f).graph
        nx.draw(_gill, nx.get_node_attributes(_gill, "pos"), ax=_ax, node_size=8, width=0.5,
                node_color=COLORS["Fish gill"])
        _ax.set_title(f"n_rods = {_n}, l_rod = {_l}\nlamellae = {_f}", fontsize=8)
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## Configuration

    The only cell to edit. The dropdown picks a run or its dB twin.
    One run at a time: `load` refuses to mix Bd and dB runs.
    """)


@app.cell
def _(mo):
    _fish_batches = ["2026-11-24-fish-factorial-sweep", "2026-11-24-fish-factorial-sweep-dB"]
    batch_choice = mo.ui.dropdown(_fish_batches
        , value="2026-11-24-fish-factorial-sweep",  label="run")
    batch_choice
    return (batch_choice,)


@app.cell
def _(batch_choice):
    RUNS = [batch_choice.value]
    R_VALUES = [1.1]  # the figures need exactly one
    return RUNS, R_VALUES


@app.cell
def _(mo):
    mo.md("""
    ## Load

    `load` also divides every graph's fixation probability and mean fixation time by the mean
    random graph with the same N, E and r (`*_over_random`), as in `graph_vs_control`. Here that
    reference is a random tree, since E = N - 1 for every fish graph.
    """)


@app.cell
def _(RUNS, R_VALUES, json, load, pd):
    _all, hists = load(RUNS)
    results = _all[_all["r"].isin(R_VALUES)]

    random = results[results["category"] == "Random"]
    _fish = results[results["category"] == "Fish gill"]
    _recipe = pd.json_normalize(_fish["kwargs"].map(json.loads).tolist()).set_index(_fish.index)
    fish = _fish.assign(n_rods=_recipe["n_rods"], l_rod=_recipe["l_rod"], lamellae=_recipe["lamellae"])
    assert (fish["n_edges"] == fish["n_nodes"] - 1).all()  # every fish graph is a tree, so the random matches are trees
    print(f"{len(fish)} fish shapes over {fish['n_nodes'].nunique()} sizes, {len(random)} random trees")
    fish.groupby("n_nodes").size().rename("shapes").to_frame().T
    return fish, hists, random, results


@app.cell
def _(fish):
    fish[["n_rods", "l_rod", "lamellae"]].drop_duplicates().sort_values(["n_rods", "l_rod", "lamellae"]).reset_index(
        drop=True)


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
    ## Check: one rod of one node is the star

    With `n_rods` = 1 and `l_rod` = 1 the graph is an arch node, one center node, and
    `lamellae` = N - 2 lamellae on it. The center node touches everything, so this is exactly
    the star K_{1,N-1}, whose fixation probability is known (`theory.star`, Bd). The simulation
    should agree within its 95% Wilson interval; that is 7 comparisons, one per size.
    `theory.star` gives no fixation time, so only `fixation_prob` is checked. Bd runs only:
    `theory.py` has no dB formulas.
    """)


@app.cell
def _(fish, mo, theory):
    mo.stop(fish["update_rule"].iloc[0] != "Bd", mo.md("A dB run: `theory.star` is Bd only, so no check."))
    _stars = fish[(fish["n_rods"] == 1) & (fish["l_rod"] == 1)].sort_values("n_nodes")
    _check = _stars[["n_nodes", "lamellae", "fixation_prob_lo", "fixation_prob", "fixation_prob_hi"]].assign(
        fixation_prob_exact=[theory.star(N, r)[0] for N, r in zip(_stars["n_nodes"], _stars["r"])])
    _check["fixation_prob_ok"] = _check["fixation_prob_exact"].between(_check["fixation_prob_lo"],
                                                                       _check["fixation_prob_hi"])
    _check.round(4)


@app.cell
def _(mo):
    mo.md("""
    ## The shape space, one panel per size

    One point per shape at `n_rods` x `l_rod`, both on a log scale, with `lamellae` = `N` /
    `n_rods` / `l_rod` - 1 / `l_rod` fixed by the two. Colors are the shape over the mean random
    tree of the same N: red above 1, blue below, white at the random tree, so the panels say
    which shapes beat a random tree of the same size rather than which are big.

    Fixation probability is on a linear color scale and time on a log one (so x2 and x1/2 read
    as equally strong), as in the avian sweep. Empty regions are shapes the product
    `N = n_rods * (1 + l_rod * (1 + lamellae))` does not allow.
    """)


@app.cell
def _(LogNorm, Normalize, R_VALUES, np, plt, stamp):
    def shape_panels(df, y, title, scale):
        values = df[y]
        if scale == "log":
            extreme = max(values.max(), 1 / values.min())
            norm = LogNorm(1 / extreme, extreme)
        else:
            spread = np.abs(values - 1).max()
            norm = Normalize(1 - spread, 1 + spread)

        sizes = sorted(df["n_nodes"].unique())
        fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True, layout="constrained")
        for ax, N in zip(axes.flat, sizes):
            part = df[df["n_nodes"] == N]
            dots = ax.scatter(part["n_rods"], part["l_rod"], c=part[y], cmap="RdBu_r", norm=norm,
                              s=110, edgecolors="0.3", linewidths=0.4)
            ax.set(xscale="log", yscale="log", title=f"N = {N}", xlabel="n_rods", ylabel="l_rod")
        axes.flat[len(sizes)].axis("off")
        fig.colorbar(dots, ax=axes, label=title)
        fig.suptitle(f"{title}, r = {R_VALUES[0]}")
        return stamp(fig, df)

    return (shape_panels,)


@app.cell
def _(LABELS, fish, mo, shape_panels):
    mo.vstack([shape_panels(fish, "fixation_prob_over_random", LABELS["fixation_prob_over_random"], "linear"),
               shape_panels(fish, "mean_fixation_time_over_random", LABELS["mean_fixation_time_over_random"], "log")])


@app.cell
def _(RATIO_ERROR_NOTE, mo):
    mo.vstack([mo.md("""
    ## The three edges of the shape space

    Each edge holds one parameter at its smallest value and sweeps the other two against each
    other, which makes a clean line per size:

    - **`l_rod` = 1**: every filament is a single center node carrying its lamellae, so the arch
      gains rods as the lamellae thin out. Left end is the star, right end a caterpillar.
    - **`lamellae` = 0**: no lamellae, so the graph is `n_rods` bare paths on an arch, a comb.
      Left end is the path P_N.
    - **`n_rods` = 1**: a single filament, trading its length against its lamellae.

    Top row is the shape over the mean random tree of the same size, bottom row the raw value
    (time on a log scale). Grey is each random tree over that same mean: the spread a shape has
    to leave to stand out. Error bars are 95% intervals (Wilson for `fixation_prob`, 1.96 SE for
    time; on the ratio rows, see the box below).
    """), mo.callout(mo.md(RATIO_ERROR_NOTE), kind="info")])


@app.cell
def _(COLORS, LABELS, R_VALUES, fish, lines, plt, random, stamp):
    _edges = (("l_rod == 1", "n_rods"), ("lamellae == 0", "n_rods"), ("n_rods == 1", "l_rod"))
    _rows = (("fixation_prob_over_random", LABELS["fixation_prob_over_random"], "linear"),
             ("fixation_prob", LABELS["fixation_prob"], "linear"),
             ("mean_fixation_time_over_random", LABELS["mean_fixation_time_over_random"], "log"),
             ("mean_fixation_time", LABELS["mean_fixation_time"], "log"))

    _fig, _axes = plt.subplots(len(_rows), len(_edges), figsize=(16, 16), layout="constrained")
    for _column, (_edge, _x) in zip(_axes.T, _edges):
        _column[0].set_title(f"{_edge}   (r = {R_VALUES[0]})")
        for _ax, (_y, _ylabel, _yscale) in zip(_column, _rows):
            if _y.endswith("_over_random"):
                _ax.axhline(1, color="0.2", lw=1)
            else:
                _ax.scatter(random["n_nodes"], random[_y], s=8, alpha=0.5, linewidths=0, color=COLORS["Random"],
                            label="random trees, same N")
            lines(_ax, fish.query(_edge), _x, _y, by="n_nodes")
            _ax.set(xscale="log", yscale=_yscale, ylabel=_ylabel)
    _fig.legend(*_axes[1, 0].get_legend_handles_labels(), loc="outside right center", frameon=False, fontsize=9)
    stamp(_fig, fish)


@app.cell
def _(RATIO_ERROR_NOTE, mo):
    mo.vstack([mo.md("""
    ## One panel per size

    Each panel is one N, so it holds every shape of that size, and the grey band is the middle
    95% of the 100 random trees of that N (on the ratio rows, each tree over the mean random
    tree, as in Load). One line per `n_rods` with `lamellae` on x, so `l_rod` = (N / `n_rods` -
    1) / (1 + `lamellae`) is implied: a line runs from bare paths on the arch (`lamellae` = 0)
    to one center node per filament (`l_rod` = 1). A color is the same `n_rods` in every panel.
    A line can span shapes the sweep does not have: 127 is prime, so at N = 128 `n_rods` = 1
    holds only the path and the star.

    Every axis is an argument of `line_panels`: `x` with its `xscale`, `lines_by`, each row as
    (column, label, scale), and `panels_by`; the grey band is drawn only when the panels are
    sizes. Each panel has its own x range, since `lamellae` runs up to N - 2. Error bars as in
    the edge figure, on every row.
    """), mo.callout(mo.md(RATIO_ERROR_NOTE), kind="info")])


@app.cell
def _(R_VALUES, np, plt, random, stamp):
    from moran_graphs.plots import _error  # the error bars lines() draws

    def line_panels(df, x, xscale, lines_by, rows, panels_by="n_nodes"):
        # one color per value of lines_by across all panels, so a value keeps its color from N to N
        values = sorted(df[lines_by].unique())
        colors = dict(zip(values, plt.get_cmap("viridis")(np.linspace(0, 0.9, len(values)))))
        panels = sorted(df[panels_by].unique())
        fig, axes = plt.subplots(len(rows), len(panels), figsize=(3.2 * len(panels), 3.4 * len(rows)),
                                 sharey="row", squeeze=False, layout="constrained")
        handles = {}
        for row, (y, ylabel, yscale) in zip(axes, rows):
            for ax, panel in zip(row, panels):
                if panels_by == "n_nodes":
                    spread = random.loc[random["n_nodes"] == panel, y].quantile([0.025, 0.975])
                    ax.axhspan(*spread, color="0.88", zorder=0)
                if y.endswith("_over_random"):
                    ax.axhline(1, color="0.2", lw=1)
                for value, part in df[df[panels_by] == panel].groupby(lines_by):
                    part = part.sort_values(x)
                    handles[value] = ax.errorbar(part[x], part[y], yerr=_error(part, y), fmt="o-", ms=4, lw=1.5,
                                                 capsize=0, color=colors[value])
                ax.set(xscale=xscale, yscale=yscale)
            row[0].set_ylabel(ylabel)
        for ax, panel in zip(axes[0], panels):
            ax.set_title(f"{panels_by} = {panel}")
        for ax in axes[-1]:
            ax.set_xlabel(x)
        fig.legend([handles[value] for value in values], [f"{lines_by} = {value}" for value in values],
                   loc="outside right center", frameon=False, fontsize=8, ncols=1 + len(values) // 20)
        fig.suptitle(f"One line per {lines_by}, r = {R_VALUES[0]}")
        return stamp(fig, df)

    return (line_panels,)


@app.cell
def _(LABELS, fish, line_panels, mo):
    mo.vstack([
        line_panels(fish, x="n_nodes", lines_by="lamellae", xscale="linear", panels_by="n_rods",
                    rows=(("fixation_prob_over_random", LABELS["fixation_prob_over_random"], "linear"),
                          ("fixation_prob", LABELS["fixation_prob"], "linear"))),
        line_panels(fish, x="n_nodes", lines_by="lamellae", xscale="linear", panels_by="n_rods",
                    rows=(("mean_fixation_time_over_random", LABELS["mean_fixation_time_over_random"], "log"),
                          ("mean_fixation_time", LABELS["mean_fixation_time"], "log"))),
    ])


@app.cell
def _():
    # stamp(sns.relplot(fish, kind="scatter", row="n_rods", col="n_nodes",
    #                   x="mean_fixation_time_over_random", y="fixation_prob", hue="lamellae",
    #                   facet_kws={"sharey": True}).figure, fish)
    # Terrible figure. 
    return


@app.cell
def _(mo):
    mo.md("""
    ## The shape space as a board of small multiples

    One panel per (`n_rods`, `l_rod`): columns are `n_rods`, rows are `l_rod`, and `lamellae` runs
    along x, so each panel holds two parameters still and moves the third. Color is fixation
    probability, on one scale for the whole board. Panels left blank have no shape in the run (in
    the factorial sweep, those pairs are over N = 1024 at every `lamellae`).

    N grows along every x axis, since N = `n_rods` * (1 + `l_rod` * (1 + `lamellae`)), so the top
    board shows size as much as shape. The bottom board divides both by the mean random tree of the
    same N, which leaves the shape: red above the random tree, blue below.

    (`n_rods`, 2, 0) is the same graph as (`n_rods`, 1, 1), so that graph is drawn in both panels.
    Hover over a point for its graph and values; drag to zoom, double-click to reset. Every axis is an
    argument of `board`.
    """)


@app.cell
def _(LABELS, R_VALUES, make_subplots, np, stamp):
    def board(df, x, y, color, rows="l_rod", columns="n_rods", xscale="linear", yscale="log",
              hover=("n_rods", "l_rod", "lamellae", "n_nodes", "fixation_prob", "fixation_prob_over_random",
                     "mean_fixation_time", "mean_fixation_time_over_random")):
        # one color scale for the whole board, so a color is the same value in every panel
        if color.endswith("_over_random"):  # diverging around the random tree, as in shape_panels
            spread = np.abs(df[color] - 1).max()
            color_scale = dict(colorscale="RdBu_r", cmin=1 - spread, cmax=1 + spread)
        else:
            color_scale = dict(colorscale="Viridis", cmin=df[color].min(), cmax=df[color].max())
        row_values, column_values = sorted(df[rows].unique()), sorted(df[columns].unique())
        fig = make_subplots(len(row_values), len(column_values), shared_yaxes="all", horizontal_spacing=0.012,
                            vertical_spacing=0.025, column_titles=[f"{columns} = {value}" for value in column_values],
                            row_titles=[f"{rows} = {value}" for value in row_values], x_title=x,
                            y_title=LABELS.get(y, y))
        # every panel starts blank; the ones with shapes switch their axes on below
        fig.update_xaxes(visible=False, type=xscale, nticks=4, tickfont_size=9)
        fig.update_yaxes(visible=False, type=yscale, tickfont_size=9)
        template = ("<b>%{text}</b><br>" + "<br>".join(f"{column} = %{{customdata[{i}]:.4g}}"
                                                       for i, column in enumerate(hover)) + "<extra></extra>")
        for (row_value, column_value), part in df.groupby([rows, columns]):
            part = part.sort_values(x)
            panel = dict(row=row_values.index(row_value) + 1, col=column_values.index(column_value) + 1)
            fig.add_scatter(x=part[x], y=part[y], mode="lines+markers", line=dict(color="lightgrey", width=1),
                            marker=dict(color=part[color], coloraxis="coloraxis", size=8,
                                        line=dict(color="grey", width=0.5)),
                            text=part["name"], customdata=part[list(hover)], hovertemplate=template,
                            showlegend=False, **panel)
            fig.update_xaxes(visible=True, **panel)
            fig.update_yaxes(visible=True, **panel)
            if y.endswith("_over_random"):
                fig.add_hline(1, line_width=0.8, line_color="black", **panel)
        fig.update_annotations(font_size=10)
        fig.update_layout(coloraxis=dict(colorbar=dict(title=dict(text=LABELS.get(color, color)), x=1.04),
                                         **color_scale),
                          title=f"One panel per {columns} (column) and {rows} (row), r = {R_VALUES[0]}",
                          template="simple_white", height=130 * len(row_values) + 150)
        return stamp(fig, df)

    return (board,)


@app.cell
def _(board, fish, mo, pd):
    # the zoo kept (n_rods, 1, 1) and dropped (n_rods, 2, 0), the same graph: a center node with one lamella is a
    # two-node filament. Copied to both points here only, so no other figure counts it twice
    _both = pd.concat([fish, fish.query("l_rod == 1 and lamellae == 1").assign(l_rod=2, lamellae=0)])
    mo.vstack([board(_both, x="lamellae", y="mean_fixation_time", color="fixation_prob"),
               board(_both, x="lamellae", y="mean_fixation_time_over_random", color="fixation_prob_over_random")])


@app.cell
def _(mo):
    mo.md("""
    ## What the shape is really doing

    Across all 146 shapes the two ratios line up with the largest degree, which is `lamellae` +
    2 at any center node that carries lamellae (`lamellae` + 1 when the filament is a single
    node). A gill with one fat hub amplifies and is slow; a thin comb of paths sits at or below
    the random tree.

    Left: against the largest degree as a fraction of N, which puts every size on one axis.
    Right: against the mean shortest path, the same shapes seen as depth rather than hub
    strength. Grey is the random trees of the same sizes.
    """)


@app.cell
def _(COLORS, LABELS, LogNorm, R_VALUES, fish, plt, random, stamp):
    _fig, _axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for _column, _x, _xlabel, _xscale in ((0, "max_degree", "largest degree / N", "log"),
                                          (1, "average_shortest_path_length", "mean shortest path", "log")):
        for _row, (_y, _ylabel, _yscale) in enumerate(
                (("fixation_prob_over_random", LABELS["fixation_prob_over_random"], "linear"),
                 ("mean_fixation_time_over_random", LABELS["mean_fixation_time_over_random"], "log"))):
            _ax = _axes[_row, _column]
            _scale = random["n_nodes"] if _x == "max_degree" else 1
            _ax.scatter(random[_x] / _scale, random[_y], s=8, alpha=0.4, linewidths=0, color=COLORS["Random"],
                        label="random trees")
            _dots = _ax.scatter(fish[_x] / (fish["n_nodes"] if _x == "max_degree" else 1), fish[_y],
                                c=fish["n_nodes"], norm=LogNorm(), cmap="viridis", s=26, label="fish shapes")
            _ax.axhline(1, color="0.2", lw=1)
            _ax.set(xscale=_xscale, yscale=_yscale, xlabel=_xlabel, ylabel=_ylabel)
    _fig.colorbar(_dots, ax=_axes, label="N")
    _axes[0, 0].legend(frameon=False, fontsize=9)
    _fig.suptitle(f"Every fish shape against its hub strength and its depth, r = {R_VALUES[0]}")
    stamp(_fig, fish)


@app.cell
def _(fish):
    fish[["max_degree", "average_shortest_path_length", "degree_std", "diameter"]].corrwith(
        fish["fixation_prob_over_random"], method="spearman").rename(
        "spearman with fixation_prob_over_random").to_frame().round(3)


@app.cell
def _():
    import json

    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from matplotlib.colors import LogNorm, Normalize

    from moran_graphs import theory
    from moran_graphs.plots import COLORS, LABELS, RATIO_ERROR_NOTE, lines, load, stamp, time_violins
    from moran_graphs.PopulationGraph import PopulationGraph
    from plotly.subplots import make_subplots

    return (
        COLORS,
        LABELS,
        LogNorm,
        Normalize,
        PopulationGraph,
        RATIO_ERROR_NOTE,
        json,
        lines,
        load,
        make_subplots,
        mo,
        np,
        nx,
        pd,
        plt,
        stamp,
        theory,
        time_violins,
    )


if __name__ == "__main__":
    app.run()
