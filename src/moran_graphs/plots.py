"""Figures for finished runs. Reads only the report written by `hpc finalize`.

    python -m moran_graphs.plots <run> [<run> ...] [--out DIR]

Several runs are stitched by concatenation with a `run` column. A graph that sits in
two runs stays two rows (the runs are not pooled), so it is drawn twice.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize, to_rgb
from matplotlib.ticker import LogLocator
from plotly.subplots import make_subplots

from moran_graphs.engine import FIXED
from moran_graphs.hpc import load_report
from moran_graphs.plan import (DATA_ROOT, HALF_WIDTH_TARGET, Z95, load_run, load_zoo, plan_dir, read_graph,
                               read_positions, run_dir, zoo_dir)
from moran_graphs.PopulationGraph import PopulationGraph
from moran_graphs.properties import graph_from_W, properties

# Set on import, so notebooks that import plots draw in the same style as the saved files.
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.2)
# TrueType fonts in PDFs: journals reject the default Type 3, and the text stays editable.
plt.rcParams["pdf.fonttype"] = 42

# The moran-process colors, so figures from both repos match. Asymmetric lung is new: a
# lighter brown from the mammalian lung palette.
COLORS = {
    "Mammalian lung": "#8C510A",
    "Asymmetric lung": "#D8B365",
    "Avian lung": "#2E7D32",
    "Fish gill": "#084182",
    "Random": "#A09E9E",
    "Complete": "#000000",
    "Cycle": "#5C6BC0",
    "Star": "#E4C306",
    "Line": "#C2185B",
    "Grid": "#00897B",
}
BACKGROUND = ("Random",)  # drawn as a faint cloud, every other category on top with CIs
PROPERTIES = list(properties(nx.path_graph(3)))
LABELS = {
    "fixation_prob": "fixation probability",
    "mean_fixation_time": "mean fixation time (steps), given fixation",
    "fixation_time_sd": "sd of fixation time (steps), given fixation",
    "changes_mean_given_extinct": "mean state changes, given extinction",
    "absorption_time": "mean absorption time (steps), fixed or extinct",
    "fixation_prob_over_random": "fixation probability / mean random",
    "mean_fixation_time_over_random": "mean fixation time / mean random",
    "n_nodes": "N",
    "n_edges": "E",
    "graph_type": "graph type",
}
MATCHED_METRICS = ("fixation_prob", "mean_fixation_time")  # compared with random graphs of the same N, E and r
RATIO_METRICS = (*MATCHED_METRICS, "absorption_time")  # every metric load() gives ratios over random and the controls
CONTROLS = ("Complete", "Grid")  # undirected, one graph at every N of a size sweep, compared at the same N and r
# Paper figures: 5.75 in text width, 8 pt text and 9 pt titles at print size
PAPER_WIDTH = 5.75
PAPER_FONTS = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
               "axes.titlesize": 9}
# Anatomical node roles (node_roles), each organ's in shades of its color
ROLE_COLORS = {"trachea": "#000000", "airway": "#8C510A", "alveolus": "#DFC27D", "air sac": "#1B5E20",
               "parabronchus": "#81C784", "arch": "#084182", "filament": "#4292C6", "lamella": "#C6DBEF"}
RULE_STYLE = {"Bd": dict(color="0.1", marker="o"), "dB": dict(color="#D55E00", marker="s")}
HOVER = ("n_nodes", "n_edges", "r", "fixation_prob_over_random", "mean_fixation_time_over_random", "run",
         "kwargs")  # shown under the graph's name, in this order
# matplotlib marker -> the same shape in plotly, so both scatter functions agree
MARKERS = {"o": "circle", "s": "square", "^": "triangle-up", "D": "diamond", "v": "triangle-down", "P": "cross",
           "X": "x", "*": "star"}


def print_run(name):
    """The run's settings, its zoo's recipes, submissions and graphs built, then its verification report."""
    run = load_run(name)
    zoo = load_zoo(run["zoo"])
    path = run_dir(name)
    submissions = json.loads((path / "submissions.json").read_text()) if (path / "submissions.json").exists() else []
    graphs = pd.read_parquet(zoo_dir(run["zoo"]) / "graphs.parquet", columns=["category"])
    print(f"RUN {name}: {run['description'] or '(no description)'}")
    n = run["n"] if isinstance(run["n"], int) else f"{len(run['n'])} cells, n per cell from the pilot {run['pilot']}"
    print(f"  {run['update_rule']} updating, engine {run['engine']}, r = {run['r_values']}, n = {n}, "
          f"max_steps {run['max_steps']:,}, seed {run['seed']}")
    for sub in submissions:
        jobs = ", ".join(f"{k} {v}" for k, v in sub.items() if k not in ("time", "n_workers"))
        print(f"  submitted {time.strftime('%Y-%m-%d %H:%M', time.localtime(sub['time']))}: "
              f"{sub['n_workers']} workers ({jobs})")
    print(f"ZOO {zoo['name']}: {zoo['description'] or '(no description)'}, seed {zoo['seed']}")
    for i, line in enumerate(zoo["recipes"]):
        kwargs = ", ".join(f"{k}={v!r}" for k, v in line["kwargs"].items())
        matches = f", random_matches={line['random_matches']}" if line["random_matches"] else ""
        print(f"  [{i:>3}] {line['factory']}({kwargs}) x{line['count']}{matches}")
    print(f"  {len(graphs)} graphs built: {graphs['category'].value_counts().to_dict()}\n")
    print((path / "report" / "verification.txt").read_text())


def print_run_report(name):
    """How the run went: what you waited, CPU time, block lengths, how many workers got work, and
    the tail. Block seconds are the worker's time on the block (simulating and summing), so the
    start of a block is approximated as its arrival minus its seconds."""
    report = load_report(name, ["blocks"])
    blocks, speed = report["blocks"], report["speed"]
    submissions = json.loads((run_dir(name) / "submissions.json").read_text())
    requested = sum(sub["n_workers"] for sub in submissions)
    submitted = _submitted(name)
    # finalize writes verification.txt last, so its mtime is when the report was done
    finished = (run_dir(name) / "report" / "verification.txt").stat().st_mtime
    started = (blocks["received"] - blocks["seconds"]).min()
    last_per_worker = blocks.groupby("worker")["received"].max()
    tail = blocks["received"].max() - last_per_worker.min()
    length = blocks["seconds"].quantile([0.1, 0.5, 0.9, 1])

    def minutes(seconds):
        return f"{seconds / 60:.1f} min" if seconds < 3600 else f"{seconds / 3600:.2f} h"

    print(f"{name}: verification {report['verification']['overall']}, {len(blocks):,} blocks\n")
    print(f"YOUR WAIT: {minutes(finished - submitted)} from the first submission to the report")
    print(f"  {minutes(started - submitted)} until the first block started (queue, dispatcher, zoo, and the runs "
          "before it: its pilot, the plan's earlier runs)")
    print(f"  {minutes(blocks['received'].max() - started)} simulating, "
          f"{minutes(finished - blocks['received'].max())} until the report was written\n")
    print(f"CPU time simulating   {speed['cpu_hours']:.2f} CPU hours")
    print(f"block length          median {length[0.5]:.1f} s (p10 {length[0.1]:.1f}, p90 {length[0.9]:.1f}, "
          f"max {length[1]:.1f})")
    print(f"workers               {blocks['worker'].nunique()} of {requested} requested got a block")
    print(f"tail                  {minutes(tail)} from the first worker's last block to the last block")


def _submitted(name):
    """When you submitted a run, so your wait starts there: a stage two's pilot's submission; for a run a plan's
    dispatcher served, the plan's first launch (the run's own record is when the dispatcher got to it); else the
    run's own first submission."""
    pilot = load_run(name).get("pilot")
    if pilot:
        return _submitted(pilot)
    first = json.loads((run_dir(name) / "submissions.json").read_text())[0]
    if "plan" in first:
        first = json.loads((plan_dir(first["plan"]) / "submissions.json").read_text())[0]
    return first["time"]


def wait_and_cpu(names):
    """Your wait (from submission to the finished report, see _submitted) and the CPU hours simulating of runs
    launched together, one row per run and a total row: the earliest submission to the last report, and the summed
    CPU hours. A stage two's CPU hours include its pilot's."""
    rows = []
    for name in names:
        runs = [name] + [pilot for pilot in [load_run(name).get("pilot")] if pilot]
        rows.append({"run": name, "submitted": _submitted(name),
                     # finalize writes verification.txt last, so its mtime is when the report was done
                     "report": (run_dir(name) / "report" / "verification.txt").stat().st_mtime,
                     "cpu_hours": sum(load_report(run, [])["speed"]["cpu_hours"] for run in runs)})
    table = pd.DataFrame(rows)
    total = {"run": "total", "submitted": table["submitted"].min(), "report": table["report"].max(),
             "cpu_hours": table["cpu_hours"].sum()}
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    table.insert(3, "wait_hours", (table["report"] - table["submitted"]) / 3600)
    for column in ("submitted", "report"):
        table[column] = [time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) for t in table[column]]
    return table.round({"wait_hours": 2, "cpu_hours": 1})


def load(runs):
    """results and histograms of every run, with `run`, `update_rule`, `engine`, `graph_type` and `absorption_time`
    columns and the comparison with matched random graphs and with the controls (see _versus_random, _versus_controls).
    graph_type is the category, with
    " (directed)" added for a directed graph: a type of its own in figures that list types. Raises if
    a run has not been finalized, or if the runs mix update rules: their random graphs would pool into
    one reference."""
    results, hists = [], []
    for name in runs:
        report, run = load_report(name, ["results", "histograms"]), load_run(name)
        results.append(report["results"].assign(run=name, update_rule=run["update_rule"], engine=run["engine"]))
        hists.append(report["histograms"].assign(run=name))
    results = pd.concat(results, ignore_index=True)
    results["graph_type"] = results["category"].where(~results["is_directed"], results["category"] + " (directed)")
    if results["update_rule"].nunique() > 1:
        raise ValueError(f"runs mix update rules {sorted(results['update_rule'].unique())}: load each rule separately")
    repeated = results.groupby(["hash", "r"])["run"].nunique().gt(1).sum()
    if repeated:
        print(f"{repeated} (graph, r) cells appear in more than one run, each is drawn once per run")
    _add_absorption_time(results)
    return _versus_controls(_versus_random(results)), pd.concat(hists, ignore_index=True)


def _add_absorption_time(results):
    """absorption_time: mean steps to fixation or extinction over the fixed and extinct runs (censored runs left out),
    and its SE absorption_time_se. The pooled runs' sample variance is exact from each outcome's count, mean and SD:
    the sum of squares within each outcome plus each outcome's count times its mean's squared distance from the
    pooled mean."""
    counts = results[["n_fixed", "n_extinct"]].to_numpy(dtype=float)
    # NaN where an outcome has no runs (mean) or one run (SD): its count, or count - 1, is then 0
    means = results[["mean_fixation_time", "mean_extinction_time"]].fillna(0).to_numpy()
    sds = results[["fixation_time_sd", "extinction_time_sd"]].fillna(0).to_numpy()
    n = counts.sum(axis=1)
    mean = (counts * means).sum(axis=1) / n
    squares = ((counts - 1) * sds**2 + counts * (means - mean[:, None]) ** 2).sum(axis=1)
    results["absorption_time"] = mean
    results["absorption_time_se"] = np.sqrt(squares / (n - 1) / n)


def _relative_se(results):
    """Relative SE of each graph's own estimates: Katz's SE of log p for a proportion, SE / mean for a mean."""
    return {"fixation_prob": np.sqrt((1 - results["fixation_prob"]) / results["n_fixed"]),
            "mean_fixation_time": results["mean_fixation_time_se"] / results["mean_fixation_time"],
            "absorption_time": results["absorption_time_se"] / results["absorption_time"]}


def _add_ratio(results, metric, control, reference, relative_se, reference_relative_se):
    """<metric>_over_<control>: results' metric over reference, with its 95% CI _lo/_hi. Delta method on
    log(ratio): the two estimates are independent, so their relative SEs add in quadrature."""
    ratio = results[metric] / reference
    log_se = np.hypot(relative_se, reference_relative_se)
    results[f"{metric}_over_{control}"] = ratio
    results[f"{metric}_over_{control}_lo"] = ratio * np.exp(-Z95 * log_se)
    results[f"{metric}_over_{control}_hi"] = ratio * np.exp(Z95 * log_se)


def _versus_random(results):
    """Compares each graph with the random graphs of the same N, E and r (in any loaded
    run). Adds, per metric: <metric>_random_mean and its SE <metric>_random_mean_se,
    <metric>_random_lo/_hi (their 2.5 and 97.5 percentiles), <metric>_over_random (the graph
    over that mean) with its 95% CI <metric>_over_random_lo/_hi, and <metric>_stands_out
    (outside the middle 95%); and n_random_matches. NaN (stands_out False) where there are no
    matches. A random graph is compared with its own cloud."""
    size = ["n_nodes", "n_edges", "r"]
    random = results[results["category"] == "Random"].groupby(size)[list(RATIO_METRICS)]
    # the SE of the mean comes from the spread across random graphs, which already holds their Monte Carlo noise
    cloud = pd.concat({"mean": random.mean(), "mean_se": random.sem(), "lo": random.quantile(0.025),
                       "hi": random.quantile(0.975)}, axis=1)
    cloud.columns = [f"{metric}_random_{stat}" for stat, metric in cloud.columns]
    cloud["n_random_matches"] = random.size()
    results = results.join(cloud, on=size)
    relative_se = _relative_se(results)
    for metric in RATIO_METRICS:
        mean = results[f"{metric}_random_mean"]
        _add_ratio(results, metric, "random", mean, relative_se[metric], results[f"{metric}_random_mean_se"] / mean)
        results[f"{metric}_stands_out"] = ((results[metric] < results[f"{metric}_random_lo"])
                                           | (results[metric] > results[f"{metric}_random_hi"]))
    results["n_random_matches"] = results["n_random_matches"].fillna(0).astype(int)
    return results


def _versus_controls(results):
    """Compares each graph with the complete graph and the grid of the same N and r (CONTROLS, in any
    loaded run): adds <metric>_over_complete and <metric>_over_grid with their 95% CIs, as for random.
    NaN where the loaded runs have no such control."""
    relative_se = pd.DataFrame(_relative_se(results))
    for control in CONTROLS:
        rows = results[(results["category"] == control) & ~results["is_directed"]].drop_duplicates(["hash", "r"])
        if rows.duplicated(["n_nodes", "r"]).any():
            raise ValueError(f"several {control} graphs share an N and r: which one is the control is ambiguous")
        reference = pd.concat([rows[["n_nodes", "r", *RATIO_METRICS]],
                               relative_se.loc[rows.index].add_suffix("_relative_se")], axis=1)
        matched = results[["n_nodes", "r"]].join(reference.set_index(["n_nodes", "r"]), on=["n_nodes", "r"])
        for metric in RATIO_METRICS:
            _add_ratio(results, metric, control.lower(), matched[metric], relative_se[metric],
                       matched[f"{metric}_relative_se"])
    return results


# Shown by the notebooks under every ratio figure with error bars; kept here so it changes with _versus_random
RATIO_ERROR_NOTE = r"""
**Error bars on a ratio against a control.** The ratio is $z = x / y$: $x$ is the graph's estimate, $y$ the
mean of the $M$ random graphs with the same N, E and r, or the complete graph's or the grid's estimate at the
same N and r. The two are independent, since every graph's runs
draw from their own seeds (`plan.cell_seed` hashes the graph in), so the covariance term is zero and the
relative errors add in quadrature (first-order error propagation, the delta method):

$$\frac{\sigma_z}{z} = \sqrt{\left(\frac{\sigma_x}{x}\right)^2 + \left(\frac{\sigma_y}{y}\right)^2}$$

- $\sigma_x / x$, the graph's own Monte Carlo error: $\sqrt{(1 - p) / n_\text{fixed}}$ for `fixation_prob`
  (the binomial SE $\sqrt{p(1 - p) / n}$ over $p$), and `mean_fixation_time_se` / `mean_fixation_time` for
  time (the mean over fixed runs only).
- $\sigma_y / y$, the error of the random mean: $\text{sd} / \sqrt{M}$ over $y$, with sd the spread of
  the $M$ random graphs' values. That spread already holds each random graph's Monte Carlo noise, so
  their own errors are not added on top. For the complete graph or the grid (one graph each), $\sigma_y / y$
  is that graph's own Monte Carlo error, computed as for $x$.
- The 95% interval is $z \cdot e^{\pm 1.96\, \sigma_z / z}$. $\sigma_z / z$ is the SE of $\ln z$, so
  this agrees with $z \pm 1.96\, \sigma_z$ to first order (a 2.9% half-width becomes +2.94% / -2.86%)
  and stays positive.

The error bar asks whether the graph differs from the average random graph, and it shrinks with more
runs and more random graphs. The grey spread of the random graphs asks whether the graph is unusual
among them, and it does not shrink.
"""


def stamp(fig, results):
    """Writes the names of the runs `results` comes from (its `run` column, from load()) in a corner of
    fig, so a figure always says which batch made it. Returns fig, so a notebook cell can end with it."""
    text = ", ".join(sorted(results["run"].unique()))
    if isinstance(fig, go.Figure):
        fig.add_annotation(text=text, xref="paper", yref="paper", x=1, y=1, xanchor="right", yanchor="bottom",
                           showarrow=False, font=dict(size=9, color="grey"))
    else:  # matplotlib; bottom right, clear of the suptitle and of legends centered below the panels
        fig.text(0.995, 0.003, text, ha="right", va="bottom", fontsize=6, color="0.5")
    return fig


def _error(df, col):
    """Error bar of a column as [below, above]: its 95% interval (<col>_lo/_hi) or 1.96 SE (<col>_se) if df has
    one, else None."""
    if f"{col}_lo" in df:
        return [df[col] - df[f"{col}_lo"], df[f"{col}_hi"] - df[col]]
    se = f"{col}_se"
    return [1.96 * df[se]] * 2 if se in df else None


def scatter(ax, df, x, y, marker_by=None):
    """y against x, one color per category. Background categories are a faint cloud.
    marker_by names a column (e.g. "r") whose values get one marker shape each."""
    markers = _markers(df, marker_by)
    for category, part in df.groupby("category"):
        label = category  # one legend entry per category, not per marker
        for value, sub in part.groupby(marker_by) if marker_by else [(None, part)]:
            if category in BACKGROUND:
                ax.scatter(sub[x], sub[y], s=10, alpha=0.5, linewidths=0, marker=markers[value],
                           color=COLORS[category], label=label)
            else:
                ax.errorbar(sub[x], sub[y], xerr=_error(sub, x), yerr=_error(sub, y), fmt=markers[value], ms=5,
                            capsize=2, color=COLORS[category], label=label, zorder=3)
            label = None
    if marker_by:
        for value, marker in markers.items():
            ax.scatter([], [], marker=marker, color="0.4", label=f"{LABELS.get(marker_by, marker_by)} = {value}")
    ax.set(xlabel=LABELS.get(x, x), ylabel=LABELS.get(y, y))


def _markers(df, marker_by):
    """Marker shape per value of the marker_by column, in sorted order."""
    if marker_by is None:
        return {None: "o"}
    values = sorted(df[marker_by].unique())
    if len(values) > len(MARKERS):
        raise ValueError(f"{len(values)} values of {marker_by}, only {len(MARKERS)} marker shapes")
    return dict(zip(values, MARKERS))


def hover_scatter(df, x, y, size=None, hover=HOVER, marker_by=None):
    """scatter() as an interactive plotly figure, one color per graph_type: a directed type has its
    category's color and hollow markers. Hovering a point shows the graph's name, x, y, and the
    `hover` columns of df. size names a column (e.g. n_nodes) that sets the marker area, linear in
    its value. Each point's customdata starts with its graph's hash, so a selection in mo.ui.plotly
    (trace and index of each point) maps back to graphs."""
    errors = {}
    for axis, col in (("x", x), ("y", y)):
        err = _error(df, col)
        if err is not None:
            df = df.assign(**{f"{axis}_below": err[0], f"{axis}_above": err[1]})
            errors.update({f"error_{axis}": f"{axis}_above", f"error_{axis}_minus": f"{axis}_below"})
    types = df.drop_duplicates("graph_type").set_index("graph_type")
    colors = types["category"].map(COLORS)
    # alphabetical puts each directed type right after its undirected one
    background_first = sorted(types.index, key=lambda graph_type: (graph_type not in BACKGROUND, graph_type))
    markers = _markers(df, marker_by)
    fig = px.scatter(df, x=x, y=y, size=size, color="graph_type", color_discrete_map=colors.to_dict(),
                     symbol=marker_by, symbol_map={value: MARKERS[marker] for value, marker in markers.items()},
                     hover_name="name", hover_data=dict.fromkeys(hover, True), custom_data=["hash"], labels=LABELS,
                     category_orders={"graph_type": background_first}, template="simple_white",
                     width=800, height=500, **errors)

    def style(trace):
        graph_type = trace.name.split(", ")[0]  # with marker_by, plotly names traces "<graph_type>, <value>"
        trace.update(showlegend=False, legendgroup=graph_type)
        if graph_type in BACKGROUND:
            trace.update(marker_opacity=0.5, error_x_visible=False, error_y_visible=False)
        if types.at[graph_type, "is_directed"]:  # without marker_by plotly leaves the symbol unset: a circle
            trace.update(marker_symbol=f"{trace.marker.symbol or 'circle'}-open", marker_line_width=2)

    # Plotly's legend would list every (graph_type, value) pair: instead one entry per graph type and
    # one per shape. Clicking a graph type hides all its points.
    fig.for_each_trace(style)
    for graph_type in background_first:
        marker = (dict(symbol="circle-open", line_width=2) if types.at[graph_type, "is_directed"]
                  else dict(symbol="circle"))
        fig.add_scatter(x=[None], y=[None], mode="markers", name=graph_type, legendgroup=graph_type,
                        marker=dict(color=colors[graph_type], **marker))
    if marker_by:
        for value, marker in markers.items():
            fig.add_scatter(x=[None], y=[None], mode="markers", marker=dict(color="grey", symbol=MARKERS[marker]),
                            name=f"{LABELS.get(marker_by, marker_by)} = {value}")
    return stamp(fig, df)


def graph_gallery(rows, n_cols=6):
    """One drawing per row of results (one row per graph), in its category's color and titled with its
    name. Drawn from the zoo's stored W and node positions; graphs without positions (random ones) get
    a seeded spring layout."""
    zoos = {run: load_run(run)["zoo"] for run in rows["run"].unique()}
    n_rows = -(-len(rows) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.2 * n_cols, 2.2 * n_rows), squeeze=False, layout="constrained")
    for ax, row in zip(axes.flat, rows.itertuples()):
        G = graph_from_W(read_graph(zoos[row.run], row.graph_idx))
        positions = read_positions(zoos[row.run], row.graph_idx)
        pos = nx.spring_layout(G, seed=0) if np.isnan(positions).any() else dict(enumerate(positions))
        arrows = {"arrowsize": 4} if G.is_directed() else {}  # networkx warns about arrowsize on undirected graphs
        nx.draw(G, pos, ax=ax, node_size=6, node_color=COLORS[row.category], width=0.4, **arrows)
        ax.set_title(row.name, fontsize=7)
    for ax in axes.flat[len(rows):]:
        ax.set_axis_off()
    return fig


def type_thumbnails(results, n_nodes=16, n_cols=8):
    """A small drawing of each graph type in results (random graphs left out), in graph_vs_control's order: the
    type's graph with N closest to n_nodes (the smaller on a tie), in its category's color, titled with its type
    and N. A visual legend for the figures that draw one line per graph type."""
    picks = _thumbnail_graphs(results, n_nodes)
    n_rows = -(-len(picks) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.4 * n_cols, 1.5 * n_rows), squeeze=False, layout="constrained")
    for ax, (_, row) in zip(axes.flat, picks.iterrows()):
        _draw(ax, row, COLORS[row["category"]], node_size=10)
        ax.set_title(f"{row['graph_type']}\nN = {row['n_nodes']}", fontsize=8, color=COLORS[row["category"]])
    for ax in axes.flat[len(picks):]:
        ax.set_axis_off()
    return fig


def _thumbnail_graphs(results, n_nodes=16):
    """One results row per graph type (random graphs left out), in graph_vs_control's order: the type's graph with
    N closest to n_nodes, the smaller on a tie."""
    graphs = results[results["category"] != "Random"]
    picks = (graphs.assign(distance=(graphs["n_nodes"] - n_nodes).abs()).sort_values(["distance", "n_nodes"])
             .drop_duplicates("graph_type"))
    return picks.sort_values(["category", "is_directed"], key=lambda column: column.map(list(COLORS).index)
                             if column.name == "category" else column)


def _thumbnail_layout(row):
    """One graph (a results row) laid out as _draw lays it out, each axis scaled into [0, 1] as matplotlib's autoscale
    does (stored positions can be anisotropic, a lung's x spans 100 and its y 3), an axis with no extent centered:
    the node positions (N, 2) and the edges as one line with NaN breaks."""
    zoo = load_run(row["run"])["zoo"]
    G = graph_from_W(read_graph(zoo, row["graph_idx"]))
    positions = read_positions(zoo, row["graph_idx"])
    pos = nx.kamada_kawai_layout(G) if np.isnan(positions).any() else dict(enumerate(positions))
    xy = np.array([pos[node] for node in range(len(pos))], dtype=float)
    extent = np.ptp(xy, axis=0)
    xy = np.where(extent > 0, (xy - xy.min(axis=0)) / np.where(extent > 0, extent, 1), 0.5)
    edges = np.array(G.edges(), dtype=int).reshape(-1, 2)
    segments = np.full((len(edges), 3, 2), np.nan)
    segments[:, 0], segments[:, 1] = xy[edges[:, 0]], xy[edges[:, 1]]
    return xy, segments.reshape(-1, 2)


def sweep(ax, df, category, kwarg, y):
    """y of one category's graphs against a kwarg of their recipe, colored by N (a sweep
    can change it). At each graph's x, a grey bar spans the middle 95% of its random
    matches: the random graphs with the same N, E and r. Returns the points, for a colorbar."""
    size = ["n_nodes", "n_edges", "r"]
    graphs = df[df["category"] == category]
    x = graphs["kwargs"].map(lambda kwargs: json.loads(kwargs)[kwarg])
    random = df[df["category"] == "Random"].groupby(size)[y].quantile([0.025, 0.975]).unstack()
    matched = graphs.join(random, on=size)
    ax.vlines(x, matched[0.025], matched[0.975], color=COLORS["Random"], lw=5, alpha=0.6,
              label="random, same N and E (middle 95%)")
    ax.errorbar(x, graphs[y], yerr=_error(graphs, y), fmt="none", ecolor="0.4", capsize=2)
    points = ax.scatter(x, graphs[y], c=graphs["n_nodes"], cmap="viridis", s=30, zorder=3, label=category)
    ax.set(xlabel=kwarg, ylabel=LABELS.get(y, y))
    return points


def lines(ax, df, x, y, by, cmap="viridis"):
    """y against x, one line per value of `by`, colored in order along cmap, with the
    same error bars as scatter()."""
    values = sorted(df[by].unique())
    for value, color in zip(values, plt.get_cmap(cmap)(np.linspace(0, 0.9, len(values)))):
        part = df[df[by] == value].sort_values(x)
        ax.errorbar(part[x], part[y], yerr=_error(part, y), fmt="o-", ms=4, lw=1.5, capsize=0, color=color,
                    label=f"{LABELS.get(by, by)} = {value}")
    ax.set(xlabel=LABELS.get(x, x), ylabel=LABELS.get(y, y))


def heatmap(ax, df, x, y, by, title, scale):
    """y on a grid of x (columns) by `by` (rows), one row of df per cell, its value written in
    it, grey where df has no row. A ratio (`_over_` in its name) gets a diverging scale
    symmetric around 1, so 1 is white; scale "log" makes x2 and x1/2 equally strong. Cells
    whose graph stands out from its random cloud (`<metric>_stands_out` from load(), for y
    a metric or its _over_random) are written in bold. Returns the grid, so the caller can
    draw on cells by their labels."""
    grid = df.pivot(index=by, columns=x, values=y)
    values = grid.to_numpy()
    stands_out = f"{y.removesuffix('_over_random')}_stands_out"
    bold = (df.pivot(index=by, columns=x, values=stands_out).eq(True).to_numpy() if stands_out in df
            else np.zeros(values.shape, dtype=bool))
    if "_over_" in y:
        cmap = "RdBu_r"
        if scale == "log":
            extreme = max(np.nanmax(values), 1 / np.nanmin(values))
            norm = LogNorm(1 / extreme, extreme)
        else:
            spread = np.nanmax(np.abs(values - 1))
            norm = Normalize(1 - spread, 1 + spread)
    else:
        cmap, norm = "viridis", LogNorm() if scale == "log" else Normalize()
    cmap = plt.get_cmap(cmap).with_extremes(bad="0.85")
    image = ax.imshow(values, origin="lower", aspect="auto", cmap=cmap, norm=norm)
    for (i, j), value in np.ndenumerate(values):
        if not np.isnan(value):
            dark = np.dot(cmap(norm(value))[:3], (0.299, 0.587, 0.114)) < 0.5  # luminance of the cell's color
            ax.text(j, i, f"{value:.3g}", ha="center", va="center", fontsize=7, color="white" if dark else "black",
                    fontweight="bold" if bold[i, j] else "normal")
    ax.grid(False)  # the seaborn theme's grid would cut through the cells
    ax.set_xticks(range(grid.shape[1]), grid.columns)
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.set(xlabel=LABELS.get(x, x), ylabel=LABELS.get(by, by), title=title)
    ax.figure.colorbar(image, ax=ax)
    return grid


def graph_vs_control(results, metric="fixation_prob"):
    """Plotly figure, one column of panels per control and one row per r: each graph type's metric over the mean
    of its random graphs ensemble (same N, E and r), over the complete graph and over the grid (same N and r),
    against N, one line per graph type in its category's color, dashed if directed. Above 1 the graph fixes more
    often (or slower) than the control. Error bars: the ratio's 95% CI; in the random graphs ensemble column the
    band is the graph over the ensemble's middle 95% (see _ratio_line). Every panel shares one y axis, log only where the ratios
    span more than 100x. Hovering a point shows its graph, N, E and ratio; a click on a legend entry hides that
    graph type in every panel. Takes results from load(). A type needs one graph per N and r; what is left out
    is printed. A control is not drawn over itself. The controls are undirected, so for a directed type they
    match N (and E) but not the edge directions."""
    graphs = results[results["category"] != "Random"]
    sized = []
    for graph_type, part in graphs.groupby("graph_type"):
        if part.duplicated(["n_nodes", "r"]).any():
            print(f"  several {graph_type} graphs share one N, not drawn (a shape sweep, not a size sweep)")
        else:
            sized.append(graph_type)
    if not sized:
        raise ValueError("no graph type has one graph per N")
    graphs = graphs[graphs["graph_type"].isin(sized)].sort_values("n_nodes")
    kinds = graphs.drop_duplicates("graph_type").set_index("graph_type")
    types = sorted(kinds.index, key=lambda graph_type: (list(COLORS).index(kinds.at[graph_type, "category"]),
                                                        kinds.at[graph_type, "is_directed"]))
    r_values = sorted(graphs["r"].unique())
    quantity = {"fixation_prob": "fixation probability", "mean_fixation_time": "mean fixation time",
                "absorption_time": "mean absorption time"}[metric]
    # short: with the legend on the right a column is about 225 px wide in a notebook, and longer titles overlap
    columns = {"random": "random graphs ensemble (mean)", "complete": "complete graph", "grid": "grid"}
    not_itself = {control: graphs[graphs["category"].str.lower() != control] for control in columns}

    fig = make_subplots(rows=len(r_values), cols=len(columns), shared_xaxes=True, shared_yaxes="all",
                        subplot_titles=list(columns.values()), horizontal_spacing=0.03, vertical_spacing=0.08)
    fig.update_annotations(font_size=13)  # the column titles, the only annotations so far
    in_legend = set()
    for row, r in enumerate(r_values, start=1):
        for col, control in enumerate(columns, start=1):
            ratio = f"{metric}_over_{control}"
            at_r = not_itself[control][not_itself[control]["r"] == r]
            if at_r[ratio].isna().all():
                fig.add_annotation(text="no such control in these runs", x=0.5, y=0.5, xref="x domain",
                                   yref="y domain", showarrow=False, font_color="grey", row=row, col=col)
            for graph_type in types:
                part = at_r[at_r["graph_type"] == graph_type]
                color = COLORS[kinds.at[graph_type, "category"]]
                if control == "random":  # band: the graph over its random graphs' 97.5% and 2.5% points
                    band = "rgba({:.0f},{:.0f},{:.0f},0.15)".format(*(255 * c for c in to_rgb(color)))
                    for bound, fill in (("hi", "none"), ("lo", "tonexty")):
                        fig.add_scatter(x=part["n_nodes"], y=part[metric] / part[f"{metric}_random_{bound}"],
                                        mode="lines", line_width=0, fill=fill, fillcolor=band, hoverinfo="skip",
                                        legendgroup=graph_type, showlegend=False, row=row, col=col)
                below, above = _error(part, ratio)
                fig.add_scatter(
                    x=part["n_nodes"], y=part[ratio], mode="lines+markers", name=graph_type, legendgroup=graph_type,
                    showlegend=graph_type not in in_legend,
                    line=dict(color=color, dash="dash" if kinds.at[graph_type, "is_directed"] else "solid"),
                    error_y=dict(type="data", array=above, arrayminus=below, thickness=1, width=3),
                    customdata=part[["name", "n_edges", f"{ratio}_lo", f"{ratio}_hi"]].to_numpy(),
                    hovertemplate="%{customdata[0]}<br>N = %{x}, E = %{customdata[1]}<br>%{y:.3f} "
                                  "(95% CI %{customdata[2]:.3f} to %{customdata[3]:.3f})", row=row, col=col)
                in_legend.add(graph_type)
        fig.update_yaxes(title_text=f"r = {r:g}<br>{quantity} / control", row=row, col=1)
    fig.add_hline(y=1, line_dash="dash", line_color="#333", line_width=1, row="all", col="all")
    fig.update_xaxes(type=_scale(graphs["n_nodes"].to_numpy()))
    fig.update_xaxes(title_text="N", row=len(r_values))
    fig.update_yaxes(type=_scale(np.concatenate([not_itself[control][f"{metric}_over_{control}"].to_numpy()
                                                 for control in columns])))
    engines = ", ".join(sorted(results["engine"].unique()))
    fig.update_layout(title=f"{quantity.capitalize()} over each control, {results['update_rule'].iloc[0]} · {engines}, "
                            f"r = {', '.join(f'{r:g}' for r in r_values)}",
                      template="simple_white", height=150 + 400 * len(r_values))
    stamp(fig, results).layout.annotations[-1].yshift = 24  # the stamp, above the third column's title
    return fig


def _bd_share(update_rule):
    """Where a rule sits between dB (0) and Bd (1): mixed:q at its share q of Bd steps; None for link."""
    shares = {"dB": 0.0, "Bd": 1.0, "link": None}
    return shares[update_rule] if update_rule in shares else float(update_rule.removeprefix("mixed:"))


def rule_order(update_rule):
    """Sort key of an update rule: dB, the mixes by their share of Bd steps, Bd, then link."""
    share = _bd_share(update_rule)
    return share is None, share or 0


def _rule_line(update_rule):
    """Plotly line of a rule: dB to Bd on one scale between RULE_STYLE's two colors, mixed:q at its Bd share q, so
    the mixes read as steps from one rule to the other; link off that scale, blue and dotted."""
    share = _bd_share(update_rule)
    if share is None:
        return dict(color="#0072B2", dash="dot")
    db_color, bd_color = (np.array(to_rgb(RULE_STYLE[rule]["color"])) for rule in ("dB", "Bd"))
    return dict(color="rgb({:.0f},{:.0f},{:.0f})".format(*255 * ((1 - share) * db_color + share * bd_color)))


def rules_vs_control(results, metric="fixation_prob", thumbnails=False):
    """Plotly figure at one r, one row of panels per graph type and one column per control (as in
    graph_vs_control): the type's metric over each control against N, one line per update rule and engine, named
    "rule · engine" and colored by rule (_rule_line). Takes several batches' load() results concatenated: load()
    computes each rule's ratios against that rule's own random graphs, so rules never share a reference. Error
    bars: the ratio's 95% CI (no ensemble band: one per line would hide the lines). Each row has its own y axis, log
    only where its ratios span more than 100x. A type needs one graph per N on each line; what is left out is
    printed. A click on a legend entry hides that line in every panel. thumbnails: a first column with each row's
    graph type drawn small (N about 16, see _thumbnail_graphs)."""
    if results["r"].nunique() != 1:
        raise ValueError(f"one r at a time, got r = {sorted(results['r'].unique())}")
    graphs = results[results["category"] != "Random"]
    sized = []
    for graph_type, part in graphs.groupby("graph_type"):
        if part.duplicated(["n_nodes", "update_rule", "engine"]).any():
            print(f"  several {graph_type} graphs share one N under one rule and engine, not drawn (a shape sweep)")
        else:
            sized.append(graph_type)
    if not sized:
        raise ValueError("no graph type has one graph per N")
    graphs = graphs[graphs["graph_type"].isin(sized)].sort_values("n_nodes")
    kinds = graphs.drop_duplicates("graph_type").set_index("graph_type")
    types = sorted(kinds.index, key=lambda graph_type: (list(COLORS).index(kinds.at[graph_type, "category"]),
                                                        kinds.at[graph_type, "is_directed"]))
    lines = sorted(graphs[["update_rule", "engine"]].drop_duplicates().itertuples(index=False),
                   key=lambda line: (*rule_order(line.update_rule), line.engine))
    quantity = {"fixation_prob": "fixation probability", "mean_fixation_time": "mean fixation time",
                "absorption_time": "mean absorption time"}[metric]
    columns = {"random": "random graphs ensemble (mean)", "complete": "complete graph", "grid": "grid"}
    offset = int(thumbnails)  # the thumbnail column, if drawn, comes before the control columns
    n_cols = offset + len(columns)

    # x shared within each control column and y within each row's control columns (below), never with the
    # thumbnail column; wider gaps with thumbnails, so the first control column's y title clears the drawing
    fig = make_subplots(rows=len(types), cols=n_cols,
                        subplot_titles=[""] * offset + list(columns.values()),
                        horizontal_spacing=0.07 if thumbnails else 0.03, vertical_spacing=0.03)
    fig.update_annotations(font_size=13)  # the column titles, the only annotations so far
    in_legend = set()
    thumbnail_graphs = _thumbnail_graphs(graphs).set_index("graph_type") if thumbnails else None
    for row, graph_type in enumerate(types, start=1):
        of_type = graphs[graphs["graph_type"] == graph_type]
        for col, control in enumerate(columns, start=1 + offset):
            ratio = f"{metric}_over_{control}"
            if kinds.at[graph_type, "category"].lower() == control:  # a control is not drawn over itself
                continue
            if of_type[ratio].isna().all():
                fig.add_annotation(text="no such control in these runs", x=0.5, y=0.5, xref="x domain",
                                   yref="y domain", showarrow=False, font_color="grey", row=row, col=col)
            for rule, engine in lines:
                part = of_type[(of_type["update_rule"] == rule) & (of_type["engine"] == engine)]
                name = f"{rule} · {engine}"
                below, above = _error(part, ratio)
                fig.add_scatter(
                    x=part["n_nodes"], y=part[ratio], mode="lines+markers", name=name, legendgroup=name,
                    showlegend=name not in in_legend, line=_rule_line(rule),
                    error_y=dict(type="data", array=above, arrayminus=below, thickness=1, width=3),
                    customdata=part[["name", "n_edges", f"{ratio}_lo", f"{ratio}_hi"]].to_numpy(),
                    hovertemplate="%{customdata[0]}<br>N = %{x}, E = %{customdata[1]}<br>%{y:.3f} "
                                  "(95% CI %{customdata[2]:.3f} to %{customdata[3]:.3f})", row=row, col=col)
                in_legend.add(name)
        fig.update_yaxes(type=_scale(of_type[[f"{metric}_over_{control}" for control in columns]].to_numpy().ravel()),
                         row=row)
        # with thumbnails the type's name moves beside its drawing
        fig.update_yaxes(title_text="/ control" if thumbnails else f"{graph_type}<br>/ control", row=row,
                         col=1 + offset)
        first = (row - 1) * n_cols + offset + 1  # the number of the row's first control panel's axes
        for col in range(offset + 2, n_cols + 1):
            fig.update_yaxes(matches="y" if first == 1 else f"y{first}", showticklabels=False, row=row, col=col)
        if thumbnails:  # the graph drawn as plotly traces in its own panel, so it scales and stays in place
            nodes, edges = _thumbnail_layout(thumbnail_graphs.loc[graph_type])
            fig.add_scatter(x=edges[:, 0], y=edges[:, 1], mode="lines", line=dict(color="#aaa", width=0.8),
                            hoverinfo="skip", showlegend=False, row=row, col=1)
            fig.add_scatter(x=nodes[:, 0], y=nodes[:, 1], mode="markers", hoverinfo="skip", showlegend=False,
                            marker=dict(color=COLORS[kinds.at[graph_type, "category"]], size=6), row=row, col=1)
            fig.update_yaxes(title_text=graph_type, type="linear", showticklabels=False, showline=False, ticks="",
                             showgrid=False, zeroline=False, row=row, col=1)
    for col in range(1 + offset, n_cols + 1):
        fig.add_hline(y=1, line_dash="dash", line_color="#333", line_width=1, row="all", col=col)
        fig.update_xaxes(type=_scale(graphs["n_nodes"].to_numpy()), col=col)
        bottom = (len(types) - 1) * n_cols + col  # the number of the column's bottom panel's axes
        for row in range(1, len(types)):
            fig.update_xaxes(matches=f"x{bottom}", showticklabels=False, row=row, col=col)
        fig.update_xaxes(title_text="N", row=len(types), col=col)
    if thumbnails:
        fig.update_xaxes(visible=False, type="linear", col=1)
    fig.update_layout(title=f"{quantity.capitalize()} over each control, by update rule, r = {results['r'].iloc[0]:g}",
                      template="simple_white", height=150 + 260 * len(types))
    stamp(fig, results).layout.annotations[-1].yshift = 24  # the stamp, above the third column's title
    return fig


def _scale(values):
    """'log' if the positive values span more than two orders of magnitude, else 'linear': the rule for every axis."""
    values = values[np.isfinite(values) & (values > 0)]
    return "log" if values.size and values.max() > 100 * values.min() else "linear"


def _ratio_line(ax, part, y, color, label=None, ls="-", control="random", band_alpha=0.3):
    """part's y over a control against N, part being one graph per N sorted by N. The error bars are the
    ratio's 95% CI: whether the graph differs from the control. Against random, the band is the graph over
    its cloud's 97.5% and 2.5% points: where it excludes 1, the graph falls outside the middle 95% of its
    random graphs."""
    n = part["n_nodes"]
    if control == "random":
        ax.fill_between(n, part[y] / part[f"{y}_random_hi"], part[y] / part[f"{y}_random_lo"], color=color,
                        alpha=band_alpha, lw=0)
    ratio = f"{y}_over_{control}"
    ax.errorbar(n, part[ratio], yerr=_error(part, ratio), fmt="o", ls=ls, ms=5, capsize=2, color=color, label=label)


def size_sweep_versus_random(results):
    """Paper figure: each organ's fixation probability and mean fixation time over its random mean
    (same N, E and r) against N, Bd in the top row and dB below. The organs are undirected, plus the
    one-way (directed) avian lung, dashed, against the same undirected random graphs as the two-way
    one. Takes the results of a Bd and a dB size sweep at one r, each from its own load() so each
    rule keeps its own random clouds, concatenated. Sized for the paper's 5.75 in text width. No
    stamp: the notebook paper_figures.py names the runs and writes them into the PDF's metadata."""
    if results["r"].nunique() != 1 or set(results["update_rule"]) != {"Bd", "dB"}:
        raise ValueError(f"needs one r and both update rules, got r {sorted(results['r'].unique())} "
                         f"and rules {sorted(results['update_rule'].unique())}")
    lines = [("Mammalian lung", False, "Mammalian lung"), ("Avian lung", False, "Avian lung, two-way"),
             ("Avian lung", True, "Avian lung, one-way flow"), ("Fish gill", False, "Fish gill")]
    results = results.sort_values("n_nodes")
    with plt.rc_context(PAPER_FONTS):
        # x shared by all panels and y within each column, so Bd and dB compare at a glance
        fig, axes = plt.subplots(2, 2, figsize=(5.75, 4.2), sharex=True, sharey="col", layout="constrained")
        for row, rule in zip(axes, ("Bd", "dB")):
            at_rule = results[results["update_rule"] == rule]
            for ax, y, title in zip(row, MATCHED_METRICS, ("fixation probability", "mean fixation time")):
                for category, directed, label in lines:
                    part = at_rule[(at_rule["category"] == category) & (at_rule["is_directed"] == directed)]
                    _ratio_line(ax, part, y, COLORS[category], label, "--" if directed else "-")
                ax.axhline(1, color="0.2", ls="--", lw=1)
                # on one line the label is taller than the panel at print size
                ax.set(xscale="log", title=f"{rule}: {title}",
                       ylabel=LABELS[f"{y}_over_random"].replace(" / ", " /\n"))
        # Ticks are shared like the axes. Time ratios get plain numbers between the decades too (0.1, 0.2,
        # 0.5, 1, ...); N is labeled at the lungs' sizes, since the fish gill's (one larger) would crowd them.
        axes[0, 1].set_yscale("log")
        axes[0, 1].yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        axes[0, 1].yaxis.set_major_formatter("{x:g}")
        axes[0, 0].set_xticks(results.loc[results["category"] == "Mammalian lung", "n_nodes"].unique())
        axes[0, 0].xaxis.set_major_formatter("{x:g}")
        for ax, letter in zip(axes.flat, "ABCD"):
            ax.set_title(letter, loc="left", fontweight="bold")
        for ax in axes[1]:
            ax.set_xlabel("N")
        # The data lines alone: an error-bar glyph would hide the dashes. Tight spacing keeps one row in the width.
        errorbars, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend([errorbar.lines[0] for errorbar in errorbars], labels, loc="outside upper center", ncols=len(lines),
                   frameon=False, handlelength=2.5, handletextpad=0.4, columnspacing=1)
    return fig


def node_roles(row, W):
    """Anatomical role of each node of an organ (a results row), in W's row order. Lungs: node 0 is the
    trachea and leaves are alveoli. Gills: leaves are lamellae, the nodes that carry them filament, the rest
    the arch. Avian roles are the node labels of the rebuilt recipe, which must match W."""
    undirected = (W + W.T).tocsr()
    degree = np.diff(undirected.indptr)
    leaf = degree == 1
    if row["category"] in ("Mammalian lung", "Asymmetric lung"):
        return np.where(np.arange(len(degree)) == 0, "trachea", np.where(leaf, "alveolus", "airway"))
    if row["category"] == "Fish gill":
        carries_leaf = undirected @ leaf.astype(float) > 0
        return np.where(leaf, "lamella", np.where(carries_leaf, "filament", "arch"))
    if row["category"] != "Avian lung":
        raise ValueError(f"no node roles for {row['category']}")
    graph = getattr(PopulationGraph, row["factory"])(**json.loads(row["kwargs"])).graph
    if ((nx.to_scipy_sparse_array(graph, nodelist=range(len(degree))) != 0) != (W != 0)).nnz:
        raise ValueError(f"{row['name']}: the rebuilt recipe differs from the stored graph")
    label = nx.get_node_attributes(graph, "label")
    return np.array(["air sac" if label[i] in ("posterior-air-sac", "anterior-air-sac")
                     else "trachea" if label[i] == "trachea" else "parabronchus" for i in range(len(degree))])


def _start_nodes(row, nodes):
    """The per-start-node table of one graph (a results row) in node order, from nodes (the runs'
    load_report()["nodes"] with a run column)."""
    return nodes[(nodes["run"] == row["run"]) & (nodes["graph_idx"] == row["graph_idx"])].sort_values("start_node")


def _draw(ax, row, node_color, node_size=8):
    """One graph (a results row) from its zoo's W and node positions; Kamada-Kawai where the factory sets none."""
    zoo = load_run(row["run"])["zoo"]
    G = graph_from_W(read_graph(zoo, row["graph_idx"]))
    positions = read_positions(zoo, row["graph_idx"])
    pos = nx.kamada_kawai_layout(G) if np.isnan(positions).any() else dict(enumerate(positions))
    arrows = {"arrowsize": 5} if G.is_directed() else {}  # networkx warns about arrowsize on undirected graphs
    nx.draw(G, pos, ax=ax, node_size=node_size, node_color=node_color, width=0.4, edge_color="0.6", **arrows)


def organ_gallery(results, organs):
    """Paper figure: the organs (rows of results with a label column), nodes colored by node_roles, above one
    random graph with the same N and E from the same run. The one-way avian lung shares the two-way lung's random
    graphs, so its cell below stays empty. No stamp (see size_sweep_versus_random)."""
    with plt.rc_context(PAPER_FONTS):
        fig, axes = plt.subplots(2, len(organs), figsize=(PAPER_WIDTH, 3), layout="constrained")
        for (ax_organ, ax_random), (_, row) in zip(axes.T, organs.iterrows()):
            W = read_graph(load_run(row["run"])["zoo"], row["graph_idx"])
            _draw(ax_organ, row, [ROLE_COLORS[role] for role in node_roles(row, W)])
            ax_organ.set_title(f"{row['label']}\nN = {row['n_nodes']}, E = {row['n_edges']}", fontsize=7)
            ax_random.set_axis_off()
            if not row["is_directed"]:
                random = results[(results["run"] == row["run"]) & (results["category"] == "Random")
                                 & (results["n_nodes"] == row["n_nodes"]) & (results["n_edges"] == row["n_edges"])]
                _draw(ax_random, random.iloc[0], COLORS["Random"])
                ax_random.set_title("random, same N and E", fontsize=7)
        handles = [plt.Line2D([], [], ls="", marker="o", color=color, label=role) for role, color in ROLE_COLORS.items()]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    return fig


def probability_time_plane(results):
    """Paper figure: fixation probability against mean fixation time of each organ at its largest size, among its
    random graphs (same N and E, small dots), with the complete graph (well-mixed) and the star of the same N, Bd
    left and dB right. Takes Bd and dB results at one r, each from its own load(), concatenated. No stamp."""
    if results["r"].nunique() != 1 or set(results["update_rule"]) != {"Bd", "dB"}:
        raise ValueError("needs one r and both update rules")
    organs = [("Mammalian lung", False, "Mammalian lung"), ("Asymmetric lung", False, "Human lung (flow ratio 0.326)"),
              ("Fish gill", False, "Fish gill"), ("Avian lung", False, "Avian lung, two-way"),
              ("Avian lung", True, "Avian lung, one-way flow")]
    landmarks = [("Complete", "well-mixed (complete)", "*", 9), ("Star", "star", "P", 6)]
    with plt.rc_context(PAPER_FONTS):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH, 3.1), sharex=True, layout="constrained")
        for ax, rule in zip(axes, ("Bd", "dB")):
            at_rule = results[results["update_rule"] == rule]
            for category, directed, label in organs:
                part = at_rule[(at_rule["category"] == category) & (at_rule["is_directed"] == directed)]
                organ = part[part["n_nodes"] == part["n_nodes"].max()]
                color = COLORS[category]
                if not directed:  # the one-way lung is compared with the two-way lung's random graphs
                    cloud = at_rule[(at_rule["category"] == "Random") & at_rule["n_nodes"].isin(organ["n_nodes"])
                                    & at_rule["n_edges"].isin(organ["n_edges"])]
                    ax.scatter(cloud["mean_fixation_time"], cloud["fixation_prob"], s=3, color=color, alpha=0.35, lw=0)
                ax.errorbar(organ["mean_fixation_time"], organ["fixation_prob"], xerr=_error(organ, "mean_fixation_time"),
                            yerr=_error(organ, "fixation_prob"), fmt="o", ms=5, mfc="white" if directed else color,
                            mec=color, ecolor=color, capsize=2, label=label, zorder=3)
            n = at_rule.loc[at_rule["category"] == "Mammalian lung", "n_nodes"].max()
            for category, label, marker, size in landmarks:
                point = at_rule[(at_rule["category"] == category) & ~at_rule["is_directed"] & (at_rule["n_nodes"] == n)]
                ax.plot(point["mean_fixation_time"], point["fixation_prob"], marker, ms=size, color=COLORS[category],
                        mec="black", mew=0.5, ls="", label=f"{label}, N = {n}", zorder=4)
            ax.set(xscale="log", xlabel=LABELS["mean_fixation_time"], title=rule)
        axes[0].set_ylabel(LABELS["fixation_prob"])
        for ax, letter in zip(axes, "AB"):
            ax.set_title(letter, loc="left", fontweight="bold")
        # organs first, then the landmarks (matplotlib would put the errorbar containers last)
        by_label = dict(zip(*axes[0].get_legend_handles_labels()[::-1]))
        labels = [label for *_, label in organs] + [f"{label}, N = {n}" for _, label, *_ in landmarks]
        cloud = plt.Line2D([], [], ls="", marker="o", ms=3, color="0.5", alpha=0.6)
        fig.legend([by_label[label] for label in labels] + [cloud],
                   labels + ["random graphs, same N and E\n(in the color of their organ)"], loc="outside lower center",
                   ncols=2, frameon=False)
    return fig


def start_node_roles(results, nodes):
    """Fixation probability and mean fixation time (given fixation) of the runs started on each anatomical role
    (node_roles), over the organ's mean, for each organ in results (with run and update_rule columns). nodes holds
    the runs' per-start-node tables with a run column. Runs cycle evenly over the start nodes, so a role's pooled
    runs weigh its nodes equally."""
    rows = []
    for _, row in results.iterrows():
        part = _start_nodes(row, nodes)
        table = pd.DataFrame({"role": node_roles(row, read_graph(load_run(row["run"])["zoo"], row["graph_idx"])),
                              "n": part["n"].to_numpy(), "n_fixed": part["n_fixed"].to_numpy(),
                              "fixed_time": (part["n_fixed"] * part["mean_fixation_time"].fillna(0)).to_numpy()})
        by_role = table.groupby("role").agg(nodes=("n", "size"), n=("n", "sum"), n_fixed=("n_fixed", "sum"),
                                            fixed_time=("fixed_time", "sum"))
        total = table[["n", "n_fixed", "fixed_time"]].sum()
        rows.append(by_role.reset_index().assign(
            name=row["name"], category=row["category"], is_directed=row["is_directed"], n_nodes=row["n_nodes"],
            update_rule=row["update_rule"],
            fixation_prob_over_mean=by_role["n_fixed"].to_numpy() / by_role["n"].to_numpy() / (total["n_fixed"] / total["n"]),
            mean_fixation_time_over_mean=(by_role["fixed_time"] / by_role["n_fixed"]).to_numpy()
            / (total["fixed_time"] / total["n_fixed"])))
    return pd.concat(rows, ignore_index=True)


def start_node_degrees(results, nodes, top_degree=5):
    """For the random graphs in results (with run and update_rule columns): each start node's fixation probability
    over its graph's mean, averaged by the node's degree (top_degree and above pooled), next to the neutral
    prediction. At r = 1 a node's fixation probability is its reproductive value: proportional to 1/degree under
    Bd and to degree under dB, on undirected graphs."""
    rows = []
    for _, row in results.iterrows():
        degree = np.diff(read_graph(load_run(row["run"])["zoo"], row["graph_idx"]).indptr)
        part = _start_nodes(row, nodes)
        prob = (part["n_fixed"] / part["n"]).to_numpy()
        neutral = {"Bd": 1 / degree, "dB": degree.astype(float)}[row["update_rule"]]
        rows.append(pd.DataFrame({"update_rule": row["update_rule"], "degree": np.minimum(degree, top_degree),
                                  "fixation_prob_over_mean": prob / prob.mean(), "neutral": neutral / neutral.mean()}))
    return pd.concat(rows).groupby(["update_rule", "degree"]).mean().reset_index()


def _start_node_maps(fig, drawn, nodes, column, norm, cmap, label, extend="neither"):
    """The organs in drawn (their results rows under both rules), Bd above and dB below, each node colored by column
    ("fixation_prob" or "mean_fixation_time") of the runs started on it over the organ's mean, with a colorbar
    (extend marks the clipped side)."""
    names = list(dict.fromkeys(drawn["name"]))
    axes = fig.subplots(2, len(names))
    for ax_row, rule in zip(axes, ("Bd", "dB")):
        for ax, name in zip(ax_row, names):
            row = drawn[(drawn["name"] == name) & (drawn["update_rule"] == rule)].iloc[0]
            part = _start_nodes(row, nodes)
            # the organ's mean is over the runs the column averages: all runs for the probability, fixed runs for time
            weights = part["n"] if column == "fixation_prob" else part["n_fixed"]
            ratio = (part[column] / np.average(part[column].fillna(0), weights=weights)).to_numpy()
            _draw(ax, row, cmap(norm(np.clip(ratio, norm.vmin, norm.vmax))), node_size=14)
            ax.set_title(f"{rule}: {row['category']}, N = {row['n_nodes']}", fontsize=7)
    fig.colorbar(ScalarMappable(norm, cmap), ax=axes, shrink=0.6, format="{x:g}", label=label, extend=extend)


def start_site(drawn, nodes, roles, degrees):
    """Paper figure: where the mutant starts. A and B: organs (drawn: their results rows under both rules), Bd
    above dB, nodes colored by the fixation probability (A) and the mean fixation time given fixation (B) of the
    runs started there over the organ's mean. C: fixation probability by start role over the organ's mean, from
    start_node_roles. D: random graphs by start degree with the neutral prediction, from start_node_degrees.
    No stamp."""
    order = ["alveolus", "airway", "lamella", "filament", "arch", "parabronchus", "air sac"]
    x = {role: i for i, role in enumerate(order)}
    floor = 1 / 300  # an air sac under Bd almost never fixes; drawn at the bottom as a down triangle
    with plt.rc_context(PAPER_FONTS):
        fig = plt.figure(figsize=(PAPER_WIDTH, 7.4), layout="constrained")
        probability_maps, time_maps, bottom = fig.subfigures(3, 1, height_ratios=(1, 1, 0.95))
        # linear, since per-node ratios at N about 31 span 0.15 to 5 (under 100-fold); centered on 1 so a node at
        # 1.5 and one at 0.5 look equally strong, which clips the dB air sacs (5) and filaments (3) at 2
        _start_node_maps(probability_maps, drawn, nodes, "fixation_prob", Normalize(0, 2), plt.get_cmap("RdBu_r"),
                         "fixation probability from\nthe node / organ mean", extend="max")
        # per-node times span 0.88 to 1.12 of the organ mean; centered on 1, nothing clips
        _start_node_maps(time_maps, drawn, nodes, "mean_fixation_time", Normalize(0.85, 1.15), plt.get_cmap("PuOr_r"),
                         "mean fixation time from\nthe node / organ mean")
        for subfigure, letter in ((probability_maps, "A"), (time_maps, "B")):
            subfigure.text(0, 1, letter, fontweight="bold", fontsize=9, va="top")
        ax_prob, ax_degree = bottom.subplots(1, 2, width_ratios=(1.3, 1))
        roles = roles[roles["role"].isin(order)]
        for rule, offset in (("Bd", -0.15), ("dB", 0.15)):
            part = roles[roles["update_rule"] == rule]
            xs = part["role"].map(x) + offset
            prob = part["fixation_prob_over_mean"]
            ax_prob.scatter(xs[prob >= floor], prob[prob >= floor], s=16, label=rule, **RULE_STYLE[rule])
            ax_prob.scatter(xs[prob < floor], np.full((prob < floor).sum(), floor), s=16,
                            **(RULE_STYLE[rule] | {"marker": "v"}))
            at_rule = degrees[degrees["update_rule"] == rule]
            ax_degree.scatter(at_rule["degree"], at_rule["fixation_prob_over_mean"], s=16, **RULE_STYLE[rule])
            ax_degree.plot(at_rule["degree"], at_rule["neutral"], "-", lw=1, color=RULE_STYLE[rule]["color"])
        ax_prob.axhline(1, color="0.2", ls="--", lw=1)
        ax_prob.set_xticks(range(len(order)), order, rotation=45, ha="right")
        for boundary in (1.5, 4.5):  # mammalian | fish | avian
            ax_prob.axvline(boundary, color="0.7", lw=0.8)
        ax_prob.set(yscale="log", ylabel="fixation probability\nfrom the role / organ mean")
        ax_prob.set_title("C", loc="left", fontweight="bold")
        ax_prob.grid(axis="x", visible=False)
        ax_prob.legend(frameon=False, loc="lower left")
        ax_degree.axhline(1, color="0.2", ls="--", lw=1)
        ax_degree.set(yscale="log", xlabel="start-node degree", ylabel="fixation probability\nfrom the node / tree mean",
                      xticks=range(1, degrees["degree"].max() + 1))
        ax_degree.set_xticklabels([*map(str, range(1, degrees["degree"].max())), f"{degrees['degree'].max()}+"])
        ax_degree.set_yticks((0.3, 0.5, 1, 2))
        ax_degree.text(3.1, 0.8, "lines: neutral\nprediction", fontsize=7, color="0.3", va="center")
        ax_degree.set_title("D", loc="left", fontweight="bold")
        for ax in (ax_prob, ax_degree):
            ax.yaxis.set_major_formatter("{x:g}")
            ax.yaxis.set_minor_formatter("")
    return fig


def structure(lungs, avian, fish):
    """Paper figure: which structure sets each verdict, Bd above and dB below. A: mammalian and asymmetric lungs and
    random trees (N >= 63), mean fixation time over random against mean path length over random. B: avian shapes,
    fixation probability over random against the largest degree over N (one-way flow open). C: fish gills, against
    lamellae per filament node. D: mammalian and asymmetric lungs (N >= 63), against the flow ratio (0.5 is the
    symmetric lung, the dotted line the human lung); color is N. Each argument holds both rules' results, each rule
    from its own load(). No stamp."""
    size = ["n_nodes", "n_edges", "r"]
    lungs = lungs[~lungs["is_directed"] & (lungs["n_nodes"] >= 63)]
    flow_ratio = lungs["kwargs"].map(lambda kwargs: json.loads(kwargs).get("flow_ratio", 0.5))
    fish = fish[(fish["category"] == "Fish gill") & ~fish["is_directed"]]
    lamellae = fish["kwargs"].map(lambda kwargs: json.loads(kwargs)["lamellae"])
    jitter = np.exp(np.random.default_rng(0).uniform(-0.1, 0.1, len(fish)))  # lamellae is an integer; spread the points
    with plt.rc_context(PAPER_FONTS):
        fig, axes = plt.subplots(2, 4, figsize=(PAPER_WIDTH, 4.2), layout="constrained")
        for (ax_depth, ax_avian, ax_fish, ax_flow), rule in zip(axes, ("Bd", "dB")):
            at_rule = lungs[lungs["update_rule"] == rule]
            trees = at_rule[at_rule["category"].isin(["Random", "Mammalian lung", "Asymmetric lung"])
                            & (at_rule["n_edges"] == at_rule["n_nodes"] - 1)]
            path = trees[trees["category"] == "Random"].groupby(size)["average_shortest_path_length"].mean()
            trees = trees.join(path.rename("path_random"), on=size)
            for category, part in trees.groupby("category"):
                ax_depth.scatter(part["average_shortest_path_length"] / part["path_random"],
                                 part["mean_fixation_time_over_random"], s=4 if category == "Random" else 10,
                                 color=COLORS[category], alpha=0.4 if category == "Random" else 1, lw=0,
                                 label="random trees" if category == "Random" else category)
            ax_depth.set(xscale="log", yscale="log", ylabel=f"{rule}\nmean fixation time / random", xticks=(0.4, 0.6, 1),
                         yticks=(0.3, 0.5, 1))

            shapes = avian[(avian["update_rule"] == rule) & (avian["category"] == "Avian lung")]
            two_way = shapes[~shapes["is_directed"]]
            rho = (two_way["max_degree"] / two_way["n_nodes"]).corr(two_way["fixation_prob_over_random"], method="spearman")
            for directed, part in shapes.groupby("is_directed"):
                ax_avian.scatter(part["max_degree"] / part["n_nodes"], part["fixation_prob_over_random"], s=10,
                                 facecolors="white" if directed else COLORS["Avian lung"], edgecolors=COLORS["Avian lung"],
                                 lw=0.6, label="one-way" if directed else f"two-way\n(Spearman {rho:+.2f})")
            ax_avian.set(yscale="log", ylabel="fixation probability / random")
            if rule == "Bd":
                ax_avian.legend(frameon=False, fontsize=6, loc="lower right")
            else:  # the corner the dB points leave empty
                ax_avian.text(0.96, 0.96, f"Spearman {rho:+.2f}", transform=ax_avian.transAxes, ha="right", va="top",
                              fontsize=6)

            gills = fish["update_rule"] == rule
            rho = lamellae[gills].corr(fish.loc[gills, "fixation_prob_over_random"], method="spearman")
            ax_fish.scatter(lamellae[gills] * jitter[gills.to_numpy()], fish.loc[gills, "fixation_prob_over_random"], s=4,
                            color=COLORS["Fish gill"], alpha=0.6, lw=0)
            ax_fish.text(0.96, 0.04 if rule == "Bd" else 0.96, f"Spearman {rho:+.2f}", transform=ax_fish.transAxes,
                         ha="right", va="bottom" if rule == "Bd" else "top", fontsize=6)
            ax_fish.set(xscale="log", yscale="log")

            asymmetric = at_rule["category"].isin(["Mammalian lung", "Asymmetric lung"])
            ax_flow.scatter(flow_ratio[asymmetric.index[asymmetric]], at_rule.loc[asymmetric, "fixation_prob_over_random"],
                            c=np.log2(at_rule.loc[asymmetric, "n_nodes"]), cmap="viridis", s=8, lw=0)
            ax_flow.axvline(0.326, color="0.4", ls=":", lw=1)
            for ax in (ax_depth, ax_avian, ax_fish, ax_flow):
                ax.axhline(1, color="0.2", ls="--", lw=1)
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_formatter("{x:g}")
                    axis.set_minor_formatter("")
        axes[0, 0].legend(frameon=False, fontsize=6, markerscale=1.5, loc="lower right")
        for ax, xlabel in zip(axes[1], ("mean path length / random", "largest degree / N", "lamellae per filament node",
                                         "flow ratio")):
            ax.set_xlabel(xlabel)
        for ax, title in zip(axes[0], ("A: depth", "B: avian hubs", "C: fish lamellae", "D: asymmetry")):
            ax.set_title(title, loc="left", fontweight="bold")
    return fig


def property_grid(df, y, properties, n_cols=4):
    """One scatter panel per structural property, all against y."""
    n_rows = -(-len(properties) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.2 * n_rows), squeeze=False,
                             layout="constrained")
    for ax, prop in zip(axes.flat, properties):
        scatter(ax, df, prop, y)
        ax.set_ylabel("")
    for ax in axes.flat[len(properties):]:
        ax.set_visible(False)
    fig.supylabel(LABELS.get(y, y))
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncols=df["category"].nunique(),
               frameon=False)
    return stamp(fig, df)


def precision(results, target=HALF_WIDTH_TARGET):
    """How well each (graph, r) cell is measured, against N. Top row, fixation probability:
    runs, fixed runs (they set the precision of both metrics), SE, and the relative 95% CI
    half-width (Wilson). Bottom row, fixation time given fixation: CV and sd of one run's
    time, SE of the mean (sd / sqrt(fixed runs)), and its relative 95% half-width. The
    dashed line is the half-width stage_two_run sizes n for."""
    p = results["fixation_prob"]
    df = results.assign(
        fixation_prob_se=np.sqrt(p * (1 - p) / results["n"]),
        fixation_prob_rel_half_width=(results["fixation_prob_hi"] - results["fixation_prob_lo"]) / (2 * p),
        fixation_time_cv=results["fixation_time_sd"] / results["mean_fixation_time"],
        mean_fixation_time_rel_half_width=Z95 * results["mean_fixation_time_se"] / results["mean_fixation_time"],
    )
    panels = [
        [("n", "runs"), ("n_fixed", "fixed runs"), ("fixation_prob_se", "SE of fixation probability"),
         ("fixation_prob_rel_half_width", "95% CI half-width / fixation probability")],
        [("fixation_time_cv", "CV of fixation time (sd / mean)"), ("fixation_time_sd", LABELS["fixation_time_sd"]),
         ("mean_fixation_time_se", "SE of mean fixation time (steps)"),
         ("mean_fixation_time_rel_half_width", "95% CI half-width / mean fixation time")],
    ]
    marker_by = "r" if df["r"].nunique() > 1 else None
    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5), layout="constrained")
    for row_axes, row in zip(axes, panels):
        for ax, (y, label) in zip(row_axes, row):
            scatter(ax, df, "n_nodes", y, marker_by)
            ax.set_ylabel(label)
            if y.endswith("_rel_half_width"):
                ax.axhline(target, color="red", ls="--", lw=1)
    for ax in axes[1, 1:3]:
        ax.set_yscale("log")  # times, the only log axes
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=df["category"].nunique() + (df["r"].nunique() if marker_by else 0), frameon=False)
    fig.suptitle(f"Monte Carlo precision per (graph, r); dashed: target half-width {target:.0%}")
    return stamp(fig, results)


def _density(hists):
    """Pooled fixation-time histogram of some cells as (steps, density), density peaking at 1.
    Bin k of engine.steps_bin spans log2(steps + 1) in [k/4, (k+1)/4): equal widths on a
    log axis, so counts are already densities there."""
    counts = np.vstack(hists.to_numpy()).sum(axis=0).astype(float)
    k = np.flatnonzero(counts)
    k = np.arange(k[0], k[-1] + 1)
    return 2 ** ((k + 0.5) / 4), counts[k] / counts[k].max()


def time_violins(results, hists, r, rows=None):
    """Fixation-time distribution (given fixation) at one r: a row per graph type, or per
    value of the column `rows` (e.g. flow_ratio, added from the recipe), and a split violin
    per N, the graphs on the left and their random cloud (same N and E, all graphs pooled)
    on the right. Drawn from the binned histograms, so no runs need to be kept. Each half
    is scaled to its own peak, so compare shapes and positions, not widths. The text is the
    median CV (sd / mean) of the graphs on each side, which sets how many fixed runs a
    precise mean needs. Several graphs of one row and N (a shape sweep) are pooled: filter
    results to one per N first. Each row has its own N axis, so rows of different sizes
    stay compact."""
    results = results[results["r"] == r]
    fixed = hists[(hists["r"] == r) & (hists["outcome"] == FIXED)].set_index(["run", "graph_idx"])["steps_hist"]
    cv = results["fixation_time_sd"] / results["mean_fixation_time"]
    random = results[results["category"] == "Random"]
    graphs = results[(results["category"] != "Random") & (results["n_random_matches"] > 0)]
    groups = list(graphs.groupby([rows] if rows else ["category", "is_directed"]))  # keys are tuples either way
    if not groups:
        raise ValueError(f"no graphs with random graphs of their N and E at r = {r}")
    width = max(part["n_nodes"].nunique() for _, part in groups)
    fig, axes = plt.subplots(len(groups), 1, figsize=(max(8, 1.1 * width), 3.2 * len(groups)), squeeze=False,
                             sharey=True, layout="constrained")  # one time scale, so rows compare
    for ax, (key, part) in zip(axes[:, 0], groups):
        category = part["category"].iloc[0]
        for x, (n, at_n) in enumerate(part.groupby("n_nodes")):
            cloud = random[random["n_nodes"].eq(n) & random["n_edges"].isin(at_n["n_edges"])]
            for side, cells, color in ((-1, at_n, COLORS[category]), (1, cloud, COLORS["Random"])):
                steps, density = _density(fixed.loc[list(zip(cells["run"], cells["graph_idx"]))])
                ax.fill_betweenx(steps, x, x + side * 0.42 * density, color=color, alpha=0.8, lw=0)
                ax.text(x + side * 0.22, 0.02, f"{cv[cells.index].median():.2f}", transform=ax.get_xaxis_transform(),
                        ha="center", fontsize=8, color="0.3")
        label = f"{rows} = {key[0]}" if rows else f"{category}{' (directed)' if key[1] else ''}"
        ax.set_xticks(range(part["n_nodes"].nunique()), sorted(part["n_nodes"].unique()))
        ax.set_xlim(-0.6, width - 0.4)
        ax.set(yscale="log", ylabel="fixation time (steps)", title=f"{label}, left; random, same N and E, right")
    axes[-1, 0].set_xlabel("N (numbers at the bottom: median CV of fixation time)")
    fig.suptitle(f"Fixation time given fixation, r = {r}")
    return stamp(fig, results)


def pilot_agreement(results):
    """Stage two against its pilot: for each (graph, r) cell, the two independent estimates
    as z = (stage two - pilot) / sqrt(SE_pilot^2 + SE_stage_two^2), per metric. If the engine,
    the seeding and the SEs are right, z is standard normal: about 5% of cells beyond 1.96.
    Takes stage-two results; the pilot is the one named in each run's run.json. Returns None
    when no loaded run has a pilot."""
    pilots = {name: load_run(name).get("pilot") for name in results["run"].unique()}
    stage_two = results[results["run"].map(pilots).notna()]
    if stage_two.empty:
        print("no stage-two run loaded (no pilot in any run.json), pilot_agreement draws nothing")
        return None
    pilot = pd.concat([load_report(p, ["results"])["results"] for p in set(pilots.values()) - {None}])
    both = stage_two.merge(pilot, on=["hash", "r"], suffixes=("", "_pilot"), validate="one_to_one")
    for suffix in ("", "_pilot"):
        p = both[f"fixation_prob{suffix}"]
        both[f"fixation_prob_se{suffix}"] = np.sqrt(p * (1 - p) / both[f"n{suffix}"])
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), layout="constrained")
    grid = np.linspace(-5, 5, 201)
    for (ax_n, ax_hist), metric in zip(axes, MATCHED_METRICS):
        z = ((both[metric] - both[f"{metric}_pilot"])
             / np.sqrt(both[f"{metric}_se"] ** 2 + both[f"{metric}_se_pilot"] ** 2))
        scatter(ax_n, both.assign(z=z), "n_nodes", "z")
        for line in (-Z95, Z95):
            ax_n.axhline(line, color="0.2", ls="--", lw=1)
        ax_n.set_ylabel(f"z, {LABELS[metric]}")
        ax_hist.hist(z, bins=40, density=True, color="0.6")
        ax_hist.plot(grid, np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi), color="red", label="standard normal")
        ax_hist.set(xlabel=f"z, {LABELS[metric]}", ylabel="density",
                    title=f"{(z.abs() > Z95).mean():.1%} of {len(z)} cells beyond 1.96 (5% expected)")
        ax_hist.legend(frameon=False)
    fig.suptitle("Stage two against its pilot: independent estimates of the same cells")
    return stamp(fig, stage_two)


def random_noise_share(results):
    """For each random cloud (same N, E and r): the share of the spread between its graphs
    that is Monte Carlo noise, the mean squared SE over the observed variance. Near 0 the
    middle-95% band measures structure; near 1 it is mostly noise (the stage-two target
    for random graphs sets it)."""
    random = results[results["category"] == "Random"]
    p = random["fixation_prob"]
    random = random.assign(fixation_prob_var=p * (1 - p) / random["n"],
                           mean_fixation_time_var=random["mean_fixation_time_se"] ** 2)
    clouds = random.groupby(["n_nodes", "n_edges", "r"])
    share = pd.DataFrame({metric: clouds[f"{metric}_var"].mean() / clouds[metric].var()
                          for metric in MATCHED_METRICS}).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    markers = _markers(share, "r")
    for ax, metric in zip(axes, MATCHED_METRICS):
        for r, part in share.groupby("r"):
            ax.scatter(part["n_nodes"], part[metric], marker=markers[r], color="0.3", label=f"r = {r}")
        ax.axhline(1, color="red", ls="--", lw=1)
        ax.set(xlabel="N", ylabel="Monte Carlo variance / observed variance", ylim=(0, None),
               title=f"{LABELS[metric]}: median {share[metric].median():.2f}")
    axes[0].legend(frameon=False)
    fig.suptitle("Random clouds: how much of the spread between random graphs is simulation noise")
    return stamp(fig, results)


def _save(fig, path):
    """Writes path (a .png, for a quick look) and the same name as .pdf, for the paper."""
    for out in (path, path.with_suffix(".pdf")):
        fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path} and its .pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", type=Path, help="default: <data root>/figures/<run names joined by +>")
    a = parser.parse_args()

    for name in a.runs:
        print_run(name)
        print_run_report(name)
    results, _ = load(a.runs)
    out = a.out or DATA_ROOT / "figures" / "+".join(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    varying = [p for p in PROPERTIES if results[p].dtype != bool and results[p].nunique() > 1]

    _save(precision(results), out / "precision.png")
    for r, part in results.groupby("r"):
        fig, (ax_joint, ax_spread) = plt.subplots(1, 2, figsize=(12, 4.5))
        scatter(ax_joint, part, "mean_fixation_time", "fixation_prob")
        scatter(ax_spread, part, "mean_fixation_time", "fixation_time_sd")
        ax_joint.legend(frameon=False)
        fig.suptitle(f"r = {r}")
        _save(stamp(fig, part), out / f"fixation_prob_vs_time_r{r}.png")
        for y in ("fixation_prob", "mean_fixation_time"):
            fig = property_grid(part, y, varying)
            fig.suptitle(f"r = {r}")
            _save(fig, out / f"{y}_vs_properties_r{r}.png")

    if results["r"].nunique() > 1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        scatter(ax, results, "r", "fixation_prob")
        ax.legend(frameon=False)
        _save(stamp(fig, results), out / "fixation_prob_vs_r.png")


if __name__ == "__main__":
    main()
