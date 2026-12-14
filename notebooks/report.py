import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md("""
    # Run report

    How one finished run went: what ran, whether verification passed, speed, and
    whether n was enough. Reads only the report written by `hpc finalize`; nothing here
    simulates. The science figures live in the notebook of the run's family.
    """)


@app.cell
def _(DATA_ROOT, load_run, mo):
    # Finalized runs only: finalize writes verification.json last. Names start with the date. Pilots are left
    # out once their stage two is done: its report compares the two (pilot agreement).
    _finished = sorted(p.parent.parent.name for p in (DATA_ROOT / "runs").glob("*/report/verification.json"))
    _pilots = {load_run(name).get("pilot") for name in _finished}
    runs = [name for name in _finished if name not in _pilots]
    run = mo.ui.dropdown(runs, value=runs[-1], label="run")
    run
    return run, runs


@app.cell
def _(load, load_report, run):
    report = load_report(run.value, ["blocks"])
    results, _hists = load([run.value])
    return report, results


@app.cell
def _(mo):
    mo.md("""
    ## How the run went

    Your wait from submission to the finished report, CPU time, block lengths, how many
    workers got work, and the tail.
    """)


@app.cell
def _(print_run_report, run):
    print_run_report(run.value)


@app.cell
def _(mo, runs):
    together = mo.ui.multiselect(runs, label="runs launched together")
    mo.vstack([mo.md("""
    Runs you launched together: your wait from submission to the report and the CPU hours
    simulating, of each run and in total (the earliest submission to the last report). A run
    its plan's dispatcher served waits from the plan's first launch; a stage two counts its pilot.
    """), together])
    return (together,)


@app.cell
def _(together, wait_and_cpu):
    wait_and_cpu(together.value) if together.value else None


@app.cell
def _(mo):
    mo.md("""
    ## What ran

    Settings, zoo recipes, submissions, graphs built, then the verification report.
    """)


@app.cell
def _(print_run, run):
    print_run(run.value)


@app.cell
def _(plt, report, results, stamp):
    _blocks = report["blocks"].assign(started=lambda d: d["received"] - d["seconds"])
    _fig, (_ax_workers, _ax_durations) = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    _t0 = _blocks["started"].min()
    # one line per block, all in one LineCollection: a bar each is tens of thousands of patches in a big run
    _ax_workers.hlines(_blocks["worker"].astype("category").cat.codes, _blocks["started"] - _t0,
                       _blocks["received"] - _t0, color="#2a78d6")
    _ax_workers.set(xlabel="seconds since the first block started", ylabel="worker",
                    title="Blocks per worker (gaps are idle time)")
    _ax_durations.hist(_blocks["seconds"], bins=30, color="#2a78d6")
    _ax_durations.set(xlabel="block time in simulate (s)", ylabel="blocks", title="Block durations (aim: 60 s)")
    stamp(_fig, results)


@app.cell
def _(mo):
    mo.md("""
    ## Monte Carlo precision

    How well each (graph, r) cell is measured: runs, fixed runs, SE and the relative 95% CI
    half-width of both metrics, against N. The dashed line is the target half-width
    `stage_two_run` sizes n for. Fixed runs set the precision of both metrics, so cells with a
    small fixation probability are the noisiest. Mean fixation time is conditional on fixation;
    `fixation_prob` counts censored runs as not fixed (the verification report says if there
    were any).
    """)


@app.cell
def _(precision, results):
    precision(results)


@app.cell
def _(mo):
    mo.md("""
    How much of each random cloud's spread is simulation noise (Monte Carlo variance over the
    observed variance between its graphs). Near 0 the middle-95% band measures structure; near 1
    the band, and the stands-out test built on it, is mostly noise.
    """)


@app.cell
def _(random_noise_share, results):
    random_noise_share(results)


@app.cell
def _(mo):
    mo.md("""
    Stage-two runs only: each cell's estimate against its independent pilot estimate as a
    z-score. About 5% of cells should fall beyond 1.96; many more means the engine, the seeding
    or the SE is wrong.
    """)


@app.cell
def _(pilot_agreement, results):
    pilot_agreement(results)


@app.cell
def _(mo, plt, results, stamp):
    # One errorbar per graph only reads in a small run; large runs use their family notebook.
    _n_graphs = results["hash"].nunique()
    if _n_graphs > 30:
        _out = mo.md(f"{_n_graphs} graphs: too many for a per-graph plot.")
    else:
        _out, _ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for _r, _part in results.groupby("r"):
            _part = _part.sort_values("name")
            _ax.errorbar(_part["name"], _part["fixation_prob"],
                         yerr=[_part["fixation_prob"] - _part["fixation_prob_lo"],
                               _part["fixation_prob_hi"] - _part["fixation_prob"]],
                         fmt="o", capsize=3, label=f"r = {_r}")
        _ax.set(ylabel="fixation probability (95% Wilson CI)")
        _ax.tick_params(axis="x", rotation=45)
        _ax.legend(frameon=False)
        stamp(_out, results)
    _out


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt

    from moran_graphs.hpc import load_report
    from moran_graphs.plan import DATA_ROOT, load_run
    from moran_graphs.plots import (load, pilot_agreement, precision, print_run, print_run_report, random_noise_share,
                                    stamp, wait_and_cpu)

    return (
        DATA_ROOT,
        load,
        load_report,
        load_run,
        mo,
        pilot_agreement,
        plt,
        precision,
        print_run,
        print_run_report,
        random_noise_share,
        stamp,
        wait_and_cpu,
    )


if __name__ == "__main__":
    app.run()
