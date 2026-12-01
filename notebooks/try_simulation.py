import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import time

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import ks_2samp

    from moran_graphs import PopulationGraph, simulate, theory
    from moran_graphs.engine import CENSORED, EXTINCT, FIXED
    from moran_graphs.plan import block_inputs
    from moran_graphs.plots import COLORS

    return (CENSORED, COLORS, EXTINCT, FIXED, PopulationGraph, block_inputs, ks_2samp, mo, np, plt, simulate,
            theory, time)


@app.cell
def _(mo):
    mo.md("""
    # Playing with the Moran engine

    `simulate(W, initial, r, seeds, update_rule, max_steps)` runs the Moran process once per seed on
    the graph `W`, every run from `initial`. `W[i, j]` is the weight of the edge i -> j
    (`PopulationGraph.csr()` builds it). `initial[i]` is True where node i starts as a mutant, with
    fitness r; the wild type has fitness 1. It returns per-run arrays: `outcome` (`FIXED`, `EXTINCT`,
    or `CENSORED` when `max_steps` is reached), `steps` and `n_changes` (steps in which a node
    changed type).

    - `update_rule="Bd"`: a reproducer drawn by fitness places its offspring on a neighbor drawn by
      its row of W.
    - `update_rule="dB"`: a node drawn uniformly dies, and neighbor j replaces it with probability
      f_j W[j, i] / sum_k f_k W[k, i].

    ## One graph, one call
    """)
    return


@app.cell
def _(PopulationGraph):
    lung = PopulationGraph.mammalian_lung_graph(depth=4)
    lung.draw().figure
    return (lung,)


@app.cell
def _(lung, np, simulate):
    _initial = np.zeros(lung.graph.number_of_nodes(), dtype=bool)
    _initial[0] = True  # node 0 is the root of the tree
    root_runs = simulate(lung.csr(), _initial, 1.5, np.arange(10_000, dtype=np.uint64))
    root_runs
    return (root_runs,)


@app.cell
def _(mo):
    mo.md("""
    `summarize` gives the fixation probability over all runs (a censored run counts as neither
    fixed nor extinct, as in `hpc finalize`) and the mean fixation time **conditional on
    fixation**. A pipeline run spreads its runs evenly over the start nodes
    (`plan.block_inputs`); `simulate_uniform` does the same, so the table compares a mutant
    that starts at the root with one that starts anywhere.
    """)
    return


@app.cell
def _(CENSORED, FIXED, block_inputs, np, simulate):
    def simulate_uniform(W, r, n_runs, seed, update_rule="Bd", skip_null_steps=False):
        # As one cell of a pipeline run: run i has seed seed + i, and every N consecutive runs start
        # once at every node.
        seeds, start_nodes = block_inputs(seed, W.shape[0], 0, n_runs)
        runs = {}
        for node in np.unique(start_nodes):
            here = start_nodes == node
            initial = np.zeros(W.shape[0], dtype=bool)
            initial[node] = True
            part = simulate(W, initial, r, seeds[here], update_rule, skip_null_steps=skip_null_steps)
            for name, values in part.items():
                runs.setdefault(name, np.empty(n_runs, values.dtype))[here] = values
        return runs

    def summarize(runs):
        fixed = runs["outcome"] == FIXED
        return {
            "fixation_prob": fixed.mean(),
            "mean_fixation_time": runs["steps"][fixed].mean() if fixed.any() else np.nan,
            "n_censored": int((runs["outcome"] == CENSORED).sum()),
        }

    def axis_scale(values):
        # a log axis only when the values span more than two orders of magnitude
        values = np.asarray(values, dtype=float)
        return "log" if np.nanmax(values) / np.nanmin(values) > 100 else "linear"

    return axis_scale, simulate_uniform, summarize


@app.cell
def _(lung, root_runs, simulate_uniform, summarize):
    [{"start": "root", **summarize(root_runs)},
     {"start": "uniform", **summarize(simulate_uniform(lung.csr(), 1.5, 10_000, seed=0))}]
    return


@app.cell
def _(mo):
    rule_choice = mo.ui.dropdown(["Bd", "dB"], value="Bd", label="update rule")
    mo.vstack([mo.md("""
    ## Fixation probability against r, across topologies

    Every graph has N = 31, and 5,000 runs per point. Under Bd the dashed line is the exact value
    for the complete graph (`theory.complete`).
    """), rule_choice])
    return (rule_choice,)


@app.cell
def _(PopulationGraph, np, rule_choice, simulate_uniform, summarize):
    N = 31
    topologies = [
        PopulationGraph.complete_graph(N),
        PopulationGraph.cycle_graph(N),
        PopulationGraph.star_graph(N),
        PopulationGraph.mammalian_lung_graph(depth=4),
        PopulationGraph.random_graph(N, 40, seed=1),
    ]
    r_values = np.linspace(0.8, 2.0, 7)
    by_r = {
        graph.category: [summarize(simulate_uniform(graph.csr(), r, 5_000, seed=i, update_rule=rule_choice.value))
                         for i, r in enumerate(r_values)]
        for graph in topologies
    }
    return N, by_r, r_values


@app.cell
def _(COLORS, N, axis_scale, by_r, plt, r_values, rule_choice, theory):
    _fig, (_ax_prob, _ax_time) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for _category, _rows in by_r.items():
        _ax_prob.plot(r_values, [row["fixation_prob"] for row in _rows], "o-", color=COLORS[_category],
                      label=_category)
        _ax_time.plot(r_values, [row["mean_fixation_time"] for row in _rows], "o-", color=COLORS[_category])
    if rule_choice.value == "Bd":
        _ax_prob.plot(r_values, [theory.complete(N, r)[0] for r in r_values], "k--", lw=1,
                      label="complete graph, exact")
    _ax_prob.set(xlabel="r", ylabel="fixation probability")
    _ax_time.set(xlabel="r", ylabel="mean fixation time (steps, given fixation)",
                 yscale=axis_scale([row["mean_fixation_time"] for rows in by_r.values() for row in rows]))
    _ax_prob.legend(frameon=False)
    _fig.suptitle(f"{rule_choice.value}, N = {N}")
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Directed graphs

    On the directed star (hub -> leaves) nothing ever replaces the hub, so a mutant fixes only
    when it starts there: fixation probability 1/N = 0.1 for every r, under both rules. A
    reproducer without out-edges (Bd), or a dying node without in-edges (dB), wastes the step.
    """)
    return


@app.cell
def _(PopulationGraph, simulate_uniform, summarize):
    _star = PopulationGraph.star_graph(10, directed=True).csr()
    [{"update_rule": rule, "r": r,
      "fixation_prob": summarize(simulate_uniform(_star, r, 20_000, seed=3, update_rule=rule))["fixation_prob"]}
     for rule in ("Bd", "dB") for r in (0.5, 1.0, 3.0)]
    return


@app.cell
def _(mo):
    run_timing = mo.ui.run_button(label="Run the timing cells")
    mo.vstack([mo.md("""
    ## Skipping null steps

    `skip_null_steps=True` (Bd only) simulates only the steps in which a node changes type, and
    draws how many null steps passed in between, so the runs have the same distribution
    (checked below) but are not the same numbers from the same seeds. The cells below take
    from seconds to a few minutes, so they wait for the button.

    Both engines run the same 300 runs on graphs of about 127 nodes. Each time is a single
    measurement, so expect some noise, mostly in the fastest cases.
    """), run_timing])
    return (run_timing,)


@app.cell
def _(PopulationGraph, mo, run_timing, simulate_uniform, time):
    mo.stop(not run_timing.value, mo.md("Press the button above to run this cell."))
    _bench_graphs = [
        PopulationGraph.complete_graph(127),
        PopulationGraph.cycle_graph(127),
        PopulationGraph.star_graph(127),
        PopulationGraph.mammalian_lung_graph(depth=6),
        PopulationGraph.avian_graph(n_parabronchi=8, l_parabronchi=15),
        PopulationGraph.fish_graph(n_rods=7, l_rod=6),
        PopulationGraph.random_graph(127, 190, seed=1),
    ]
    _n_runs = 300

    def _seconds(W, r, skip_null_steps):
        start = time.perf_counter()
        runs = simulate_uniform(W, r, _n_runs, seed=0, skip_null_steps=skip_null_steps)
        return time.perf_counter() - start, runs

    timings = []
    for _graph in _bench_graphs:
        _W = _graph.csr()
        for _r in [1.05, 1.25, 1.5, 2.0, 3.0]:
            _plain_seconds, _runs = _seconds(_W, _r, False)
            _skip_seconds, _ = _seconds(_W, _r, True)
            timings.append({
                "category": _graph.category, "N": _W.shape[0], "r": _r,
                "plain_ms_per_run": 1e3 * _plain_seconds / _n_runs, "skip_ms_per_run": 1e3 * _skip_seconds / _n_runs,
                "speedup": _plain_seconds / _skip_seconds,
                "null_share": 1 - _runs["n_changes"].sum() / _runs["steps"].sum(),
            })
    timings
    return (timings,)


@app.cell
def _(COLORS, axis_scale, plt, timings):
    _fig, (_ax_r, _ax_null) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, layout="constrained")
    for _category in dict.fromkeys(row["category"] for row in timings):
        _rows = [row for row in timings if row["category"] == _category]
        _speedup = [row["speedup"] for row in _rows]
        _ax_r.plot([row["r"] for row in _rows], _speedup, "o-", color=COLORS[_category], label=_category)
        _ax_null.plot([row["null_share"] for row in _rows], _speedup, "o", color=COLORS[_category])
    for _ax in (_ax_r, _ax_null):
        _ax.axhline(1, color="0.5", lw=1, ls="--")
        _ax.set_yscale(axis_scale([row["speedup"] for row in timings]))
    _ax_r.set(xlabel="r", ylabel="speed-up (plain time / skipping time)", title="Skipping null steps, N about 127")
    _ax_null.set(xlabel="share of null steps in the plain engine", title="It pays off when most steps change nothing")
    _ax_null.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    _ax_r.legend(frameon=False, fontsize=9)
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ### Same distribution? Check it yourself

    Both engines on the same lung, compared by their empirical CDFs. `steps` is Moran time;
    `steps - n_changes` are the null steps the skipping engine never simulates. The p-values are
    two-sample Kolmogorov-Smirnov tests. The Rust test `cargo test engines_agree -- --nocapture`
    (in `rust/engine/`) does the same on three small graphs.
    """)
    return


@app.cell
def _(EXTINCT, FIXED, PopulationGraph, axis_scale, ks_2samp, mo, np, plt, run_timing, simulate_uniform, summarize):
    mo.stop(not run_timing.value, mo.md("Press the button above to run this cell."))
    _W = PopulationGraph.mammalian_lung_graph(depth=5).csr()
    _plain = simulate_uniform(_W, 1.2, 20_000, seed=1)
    _skip = simulate_uniform(_W, 1.2, 20_000, seed=2, skip_null_steps=True)

    _fig, _axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for _row, (_ending, _outcome) in enumerate([("fixation", FIXED), ("extinction", EXTINCT)]):
        for _ax, _column in zip(_axes[_row], ["steps", "n_changes"]):
            _samples = [runs[_column][runs["outcome"] == _outcome] for runs in (_plain, _skip)]
            for _label, _x in zip(["plain", "skip null steps"], _samples):
                _ax.ecdf(_x, label=f"{_label} (n = {len(_x)})")
            _ax.set(xscale=axis_scale(np.concatenate(_samples)), xlabel=_column, ylabel="CDF",
                    title=f"{_column}, runs ending in {_ending}: KS p = {ks_2samp(*_samples).pvalue:.2f}")
            _ax.legend(frameon=False)
    mo.vstack([_fig, [{"engine": "plain", **summarize(_plain)}, {"engine": "skip null steps", **summarize(_skip)}],
               mo.md(f"Share of null steps (plain): {1 - _plain['n_changes'].sum() / _plain['steps'].sum():.1%}")])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Speed

    Steps per second is the number to watch; runs per second depends on how long fixation takes.
    """)
    return


@app.cell
def _(PopulationGraph, mo, run_timing, simulate_uniform, time):
    mo.stop(not run_timing.value, mo.md("Press the button above to run this cell."))
    _W = PopulationGraph.mammalian_lung_graph(depth=9).csr()
    _start = time.perf_counter()
    _runs = simulate_uniform(_W, 1.5, 500, seed=11)
    _seconds = time.perf_counter() - _start
    mo.md(f"N = {_W.shape[0]}: {500 / _seconds:.0f} runs/s, {_runs['steps'].sum() / _seconds / 1e6:.0f}M steps/s")
    return


if __name__ == "__main__":
    app.run()
