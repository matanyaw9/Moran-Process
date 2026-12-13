import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md("""
    # Respiratory size sweeps

    Every graph type as a function of N and r against three controls: its ensemble of random
    graphs (same N and E), the complete graph (the well-mixed population) and the grid (same N).
    Reads only the report written by `hpc finalize` (`load` raises if it is missing); nothing here
    simulates. How a run went (verification, speed, precision, pilot agreement) is in
    `report.py`. Asymmetric-lung, avian and fish shape sweeps have their own notebooks.

    Mean times are conditional on fixation. `fixation_prob` counts censored runs (hit
    `max_steps`) as not fixed; the verification report says if there were any.

    ## Configuration

    Pick batches and graph types below; nothing to edit. A batch is one zoo run under one update
    rule on one engine, listed as `zoo · rule · engine`: its finalized runs with "size" or
    "classical" in their name, one per r, archived ones included, without the pilots whose stage
    two is done. Each batch is loaded on its own, so it is compared with its own random graphs:
    batches never pool them. The list opens on every batch of the newest zoo; add or drop any.
    Each figure is drawn once per batch, under its name, except "Update rules side by side", which
    puts every chosen batch of a zoo in one figure. The graph types are those of the chosen
    batches, all ticked but the directed mammalian lung, asymmetric lung, fish gill and line; the switch
    beside them draws each graph type small (N about 16) above the figures with a line per type. Every
    figure shows the one r picked below, except fixation probability against r and the table. The
    random graphs are always kept, as the reference every graph type is compared to (a click on
    "Random" in a plotly legend hides them).
    """)


@app.cell
def _(DATA_ROOT, load_run, mo, rule_order):
    # Finalized runs only (finalize writes verification.json last). A pilot is left out once its stage two is
    # done, as in report.py.
    _runs = DATA_ROOT / "runs"
    _finished = {name: load_run(name) for name in (str(p.parent.parent.relative_to(_runs))
                                                   for p in _runs.glob("**/report/verification.json"))
                 if "size" in name or "classical" in name}
    _pilots = {run.get("pilot") for run in _finished.values()}
    # (zoo, update rule, engine) -> its runs, one per r value
    batches = {}
    for _name, _run in _finished.items():
        if _name not in _pilots:
            batches.setdefault((_run["zoo"], _run["update_rule"], _run["engine"]), []).append(_name)
    # by zoo date across archive/, then dB to Bd and link: the order of the list and of the figures
    batches = {key: batches[key] for key in sorted(batches, key=lambda key: (key[0].removeprefix("archive/"),
                                                                             *rule_order(key[1]), key[2]))}
    _labels = {" · ".join(key): key for key in batches}
    _newest = list(batches)[-1][0]
    batch_choice = mo.ui.multiselect(_labels, value=[label for label, key in _labels.items() if key[0] == _newest],
                                     label="batches")
    batch_choice
    return batch_choice, batches


@app.cell
def _(functools, load):
    # One load per batch: its runs share one zoo and rule, so every r value lands in one table, each graph
    # compared with the random graphs and controls of its own r; load refuses to mix rules. Cached, so
    # choosing one more batch loads only that one.
    @functools.cache
    def load_batch(runs):
        return load(list(runs))

    return (load_batch,)


@app.cell
def _(batch_choice, batches, load_batch, mo, pd):
    mo.stop(not batch_choice.value, mo.md("Choose a batch."))
    _loaded = [(key, *load_batch(tuple(sorted(runs)))) for key, runs in batches.items() if key in batch_choice.value]
    all_results = pd.concat([_results.assign(zoo=key[0], batch=" · ".join(key)) for key, _results, _ in _loaded],
                            ignore_index=True)
    hists = pd.concat([_hists for _, _, _hists in _loaded], ignore_index=True)
    return all_results, hists


@app.cell
def _(COLORS, all_results, mo):
    # graph_type is the category, with " (directed)" for a directed one: in COLORS order, each undirected first
    _types = sorted(all_results.loc[all_results["category"] != "Random", "graph_type"].unique(),
                    key=lambda graph_type: (list(COLORS).index(graph_type.removesuffix(" (directed)")),
                                            graph_type.endswith(" (directed)")))
    _unticked = {"Mammalian lung (directed)", "Asymmetric lung (directed)", "Fish gill (directed)", "Line (directed)"}
    type_choice = mo.ui.multiselect(_types, value=[graph_type for graph_type in _types if graph_type not in _unticked],
                                    label="graph types")
    thumbnails_switch = mo.ui.switch(value=True, label="graph thumbnails above the figures")
    mo.hstack([type_choice, thumbnails_switch], justify="start")
    return thumbnails_switch, type_choice


@app.cell
def _(mo, thumbnails_switch, type_thumbnails):
    def with_thumbnails(results, figure):
        """figure under a small drawing of each graph type in results (N about 16), when the switch is on."""
        return mo.vstack([type_thumbnails(results), figure]) if thumbnails_switch.value else figure

    return (with_thumbnails,)


@app.cell
def _(all_results, type_choice):
    # Random graphs stay whatever the choice is: they are the undirected cloud every type is compared to.
    results = all_results[(all_results["category"] == "Random") | all_results["graph_type"].isin(type_choice.value)]
    results.groupby(["batch", "category", "is_directed", "r"])[
        ["fixation_prob", "mean_fixation_time", "n_censored"]].agg(["count", "mean", "min", "max"])
    return (results,)


@app.cell
def _(mo, results):
    def per_batch(draw, r=None, batch=None):
        """draw(results of one batch, only those at r if given) for each chosen batch, or only for `batch` if
        given, one under the other under its name. A batch without that r, or whose draw returns None, is left out;
        a draw that cannot draw (ValueError, e.g. a shape sweep in graph_vs_control) shows why."""
        items = []
        chosen = results if r is None else results[results["r"] == r]
        if batch is not None:
            chosen = chosen[chosen["batch"] == batch]
        for batch, part in chosen.groupby("batch", sort=False):
            try:
                figure = draw(part)
            except ValueError as error:
                figure = mo.md(f"*not drawn: {error}*")
            if figure is not None:
                items += [mo.md(f"### {batch}"), figure]
        return mo.vstack(items)

    return (per_batch,)


@app.cell
def _(mo, results):
    # One r per figure (with every r they pass marimo's output limit), except fixation probability against r. Two
    # choices, so that changing the r of the slow control figures does not redraw the charts below, and the reverse.
    _r_values = sorted(results["r"].unique())
    _options = {f"{r:g}": r for r in _r_values}
    _default = "1.1" if 1.1 in _r_values else f"{_r_values[0]:g}"
    control_r_choice = mo.ui.dropdown(_options, value=_default, label="r")
    r_choice = mo.ui.dropdown(_options, value=_default, label="r")
    return control_r_choice, r_choice


@app.cell
def _(mo, results):
    _options = {f"{r:g}": r for r in sorted(results["r"].unique())}
    rules_r_choice = mo.ui.dropdown(_options, value="1.1" if "1.1" in _options else next(iter(_options)), label="r")
    rules_metric_choice = mo.ui.dropdown({"fixation probability": "fixation_prob",
                                          "mean fixation time": "mean_fixation_time",
                                          "mean absorption time": "absorption_time"},
                                         value="fixation probability", label="metric")
    mo.vstack([mo.md("""
    ## Update rules side by side

    One figure per graph zoo with two or more chosen batches: a row per graph type, a column per control
    (its random graphs ensemble of the same N and E, the complete graph and the grid of the same
    N), and a line per batch, named `rule · engine`, each graph type's metric over the control
    against N. Color runs from dB (orange) to Bd (near black), each mixed:q at its share q of Bd
    steps, so the mixes read as steps from one rule to the other; link is blue and dotted. Every
    batch is compared with its own random graphs ensemble. Error bars are the ratio's 95% CI; the
    ensemble's band is left out (one per line would hide the lines). Under link every undirected
    graph's fixation probability is the Moran value, so its probability ratios sit at 1: its
    signal is in time and in the directed graphs. A ratio over random moves with the graph and
    with its ensemble: the cycle is Moran under every rule (1 over the complete graph), yet over
    random it goes from 1.4 under dB to 0.8 under Bd.
    """), mo.hstack([rules_r_choice, rules_metric_choice], justify="start")])
    return rules_metric_choice, rules_r_choice


@app.cell
def _(mo, results, rules_metric_choice, rules_r_choice, rules_vs_control, with_thumbnails):
    # One figure per zoo with two or more chosen batches; every batch is also drawn on its own below
    _figures = [item for zoo, part in results[results["r"] == rules_r_choice.value].groupby("zoo", sort=False)
                if part["batch"].nunique() > 1
                for item in (mo.md(f"### {zoo}"),
                             with_thumbnails(part, rules_vs_control(part, rules_metric_choice.value)))]
    mo.vstack(_figures) if _figures else mo.md("*Choose two or more batches of one zoo to compare them here.*")


@app.cell
def _(RATIO_ERROR_NOTE, control_r_choice, mo):
    mo.vstack([mo.md("""
    ## Against the controls, across sizes

    Each graph type's fixation probability (first cell), mean fixation time (second) and mean
    absorption time (third: steps to fixation or extinction, over the fixed and extinct runs together) over
    each control, against N, at the r chosen here: a figure for the animal graph types and one for
    the rest, a column per control, a line per graph type in its category's color (dashed if
    directed), every panel on one y axis. Hover a point for its graph and ratio; a click on a
    legend entry hides that graph type. Above 1 the graph fixes more often, or slower, than the
    control.
    Random graphs ensemble column: over the mean of the graph's random graphs ensemble (same N, E
    and r), the band is the graph over its middle 95%, so where it excludes 1 the graph stands out
    from the ensemble. Complete graph and
    grid columns: over that one graph at the same N and r. At r = 1 every fixation probability
    is 1/N, so its ratios sit at 1 within their error bars: a check. A type needs one graph per N
    and r, the rest is printed. The controls are undirected, so for directed types they match N
    and E but not the edge directions.

    Below them, fixation probability against r for every graph but the random ones (as points,
    every r of them would pass marimo's 10 MB output limit; they are the random graphs ensemble
    column above), then the table of every row.
    """), control_r_choice, mo.callout(mo.md(RATIO_ERROR_NOTE), kind="info")])


@app.cell
def _(graph_vs_control, mo, with_thumbnails):
    _animals = ["Mammalian lung", "Asymmetric lung", "Avian lung", "Fish gill"]  # the rest are classical graphs

    def control_figures(results, metric):
        # One figure for the animal graph types and one for the rest, directed (dashed) and undirected together.
        graphs = results[results["category"] != "Random"]
        figures = []
        for animal in (True, False):
            part = graphs[graphs["category"].isin(_animals) == animal]
            if not part.empty:
                fig = graph_vs_control(part, metric)
                fig.update_layout(title=f"{'Animal' if animal else 'Non-animal'} graphs. {fig.layout.title.text}")
                figures.append(with_thumbnails(part, fig))
        return mo.vstack(figures)

    return (control_figures,)


@app.cell
def _(control_figures, control_r_choice, per_batch):
    per_batch(lambda results: control_figures(results, "fixation_prob"), control_r_choice.value)


@app.cell
def _(control_figures, control_r_choice, per_batch):
    per_batch(lambda results: control_figures(results, "mean_fixation_time"), control_r_choice.value)


@app.cell
def _(control_figures, control_r_choice, per_batch):
    per_batch(lambda results: control_figures(results, "absorption_time"), control_r_choice.value)


@app.cell
def _(hover_scatter, per_batch):
    per_batch(lambda results: hover_scatter(results[results["category"] != "Random"], "r", "fixation_prob")
              if results["r"].nunique() > 1 else None)


@app.cell
def _(results):
    results[["batch", "name", "category", "r", "n_nodes", "n_edges", "fixation_prob", "fixation_prob_lo",
             "fixation_prob_hi", "fixation_prob_over_random", "fixation_prob_over_complete", "fixation_prob_over_grid",
             "mean_fixation_time", "mean_fixation_time_se", "mean_fixation_time_over_random",
             "mean_fixation_time_over_complete", "mean_fixation_time_over_grid", "n_random_matches",
             "n_censored"]].sort_values("fixation_prob", ascending=False)


@app.cell
def _(results):
    # Mean steps to absorption, fixed or extinct
    _n_runs = results["n_fixed"] + results["n_extinct"]
    (results["n_fixed"] * results["mean_fixation_time"]
     + results["n_extinct"] * results["mean_extinction_time"]) / _n_runs


@app.cell
def _(mo, r_choice, results):
    detail_batch_choice = mo.ui.dropdown(list(results["batch"].unique()), value=results["batch"].iloc[0],
                                         label="batch")
    mo.vstack([mo.md("""
    ## One batch and one r at a time

    The interactive charts, fixation-time distributions and structural properties of the batch and
    the r chosen here. They draw every random graph: about 1.5 MB per batch at one r in a plotly
    chart, so every chosen batch at once would pass marimo's 10 MB output limit.
    """), mo.hstack([detail_batch_choice, r_choice], justify="start")])
    return (detail_batch_choice,)


@app.cell
def _(mo):
    mo.md("""
    ### Fixation probability and time

    Hover a point to see its graph and recipe. Drag a box (or pick the lasso in the plotly
    toolbar) to draw the selected graphs under the charts; double-click clears the selection.
    """)


@app.cell
def _(detail_batch_choice, hover_scatter, mo, r_choice, results):
    # Log x: mean times span 154 to 6e7 steps here, so on a linear axis almost every graph sits at 0.
    _chosen = results[(results["r"] == r_choice.value) & (results["batch"] == detail_batch_choice.value)]
    time_figures = {batch: hover_scatter(part, x="mean_fixation_time", y="fixation_prob").update_xaxes(type="log")
                    .update_layout(title=f"r = {r_choice.value:g}") for batch, part in _chosen.groupby("batch")}
    # in a ui.array, so that a selection in any batch's chart reruns the gallery cell
    time_charts = mo.ui.array([mo.ui.plotly(figure) for figure in time_figures.values()])
    mo.vstack([item for batch, chart in zip(time_figures, time_charts) for item in (mo.md(f"### {batch}"), chart)])
    return time_charts, time_figures


@app.cell
def _(graph_gallery, mo, pd, results, time_charts, time_figures):
    # A selected point is a trace and an index in it; hover_scatter puts the graph's hash first in its customdata.
    _picked = pd.DataFrame(
        [(batch, figure.data[point["curveNumber"]].customdata[point["pointIndex"]][0])
         for (batch, figure), points in zip(time_figures.items(), time_charts.value) for point in points],
        columns=["batch", "hash"])
    mo.stop(_picked.empty, mo.md("*Select points in a chart above to draw their graphs.*"))
    # one drawing per graph, whatever its r values; lungs first, so a box over the cloud cannot crowd them out
    _graphs = (results.merge(_picked.drop_duplicates(), on=["batch", "hash"]).drop_duplicates("hash")
               .sort_values("category", key=lambda category: category == "Random", kind="stable"))
    _max_drawn = 24
    _note = f"{len(_graphs)} graphs selected, the first {_max_drawn} drawn." if len(_graphs) > _max_drawn else ""
    mo.vstack([mo.md(_note), graph_gallery(_graphs.head(_max_drawn))])


@app.cell
def _(detail_batch_choice, hover_scatter, per_batch, r_choice):
    # State changes (steps that changed the number of mutants) until extinction, mean over the extinct runs. Log y:
    # 1 to 1e4 at r = 1.1; N spans 13 to 1024, under 100-fold, so x stays linear.
    per_batch(lambda results: hover_scatter(results, "n_nodes", "changes_mean_given_extinct")
              .update_yaxes(type="log").update_layout(title=f"r = {r_choice.value:g}"), r_choice.value,
              detail_batch_choice.value)


@app.cell
def _(detail_batch_choice, hover_scatter, per_batch, r_choice):
    per_batch(lambda results: hover_scatter(results, "mean_fixation_time", "fixation_time_sd")
              .update_layout(title=f"r = {r_choice.value:g}"), r_choice.value, detail_batch_choice.value)


@app.cell
def _(mo):
    mo.md("""
    ### Fixation-time distributions

    Per graph type and N (left) against the matched random graphs (right), one figure per graph
    type. Narrow, untailed distributions need few fixed runs for a precise mean; the numbers at
    the bottom are the median CV.
    """)


@app.cell
def _(detail_batch_choice, hists, mo, per_batch, r_choice, time_violins):
    def _violins(results):
        # One figure per graph type: each call gets that type plus the random cloud, so it draws a single row.
        is_random = results["category"] == "Random"
        with_cloud = results[~is_random & (results["n_random_matches"] > 0) & (results["r"] == r_choice.value)]
        figures = []
        for (category, directed), _ in with_cloud.groupby(["category", "is_directed"]):
            is_type = (results["category"] == category) & (results["is_directed"] == directed)
            figures.append(time_violins(results[is_type | is_random], hists, r_choice.value))
        return mo.vstack(figures)

    per_batch(_violins, batch=detail_batch_choice.value)


@app.cell
def _(mo):
    mo.md("""
    ### Structural properties

    One panel per property. Look for properties where the respiratory graphs sit outside the
    random cloud.
    """)


@app.cell
def _(PROPERTIES, detail_batch_choice, mo, per_batch, property_grid, r_choice):
    def _grids(results):
        at_r = results[results["r"] == r_choice.value]
        varying = [p for p in PROPERTIES if at_r[p].dtype != bool and at_r[p].nunique() > 1]
        figures = [property_grid(at_r, y, varying) for y in ("fixation_prob", "mean_fixation_time")]
        for fig in figures:
            fig.suptitle(f"r = {r_choice.value:g}")
        return mo.vstack(figures)

    per_batch(_grids, batch=detail_batch_choice.value)


@app.cell
def _(mo):
    mo.md("""
    ## Ad hoc

    Any two columns of `results` (every chosen batch, with `batch`, `update_rule`, `engine` and `run`
    columns), or a subset of it. `per_batch(draw, r, batch)` draws `draw(results of one batch at r)`
    for `batch`, or for every chosen batch if it is left out; drawing several batches in one figure
    would put the same graph in it once per batch. Give a plotly chart one batch and one r
    (`detail_batch_choice.value`, `r_choice.value`) or leave the random graphs out, or it passes
    marimo's output limit. `hover=[...]` picks the columns shown on hover (default N, E, r, both
    ratios over random, run, recipe). `scatter(ax, df, x, y)` draws the same thing on a matplotlib
    axis.
    """)


@app.cell
def _(detail_batch_choice, hover_scatter, per_batch, r_choice):
    per_batch(lambda results: hover_scatter(results, "degree_std", "average_shortest_path_length")
              .update_layout(title=f"r = {r_choice.value:g}"), r_choice.value, detail_batch_choice.value)


@app.cell
def _():
    import functools

    import marimo as mo
    import pandas as pd

    from moran_graphs.plan import DATA_ROOT, load_run
    from moran_graphs.plots import (COLORS, PROPERTIES, RATIO_ERROR_NOTE, graph_gallery, graph_vs_control,
                                    hover_scatter, load, property_grid, rule_order, rules_vs_control,
                                    time_violins, type_thumbnails)

    return (
        COLORS,
        DATA_ROOT,
        PROPERTIES,
        RATIO_ERROR_NOTE,
        functools,
        graph_gallery,
        graph_vs_control,
        hover_scatter,
        load,
        load_run,
        mo,
        pd,
        property_grid,
        rule_order,
        rules_vs_control,
        time_violins,
        type_thumbnails,
    )


if __name__ == "__main__":
    app.run()
