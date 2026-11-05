import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt

    from moran_graphs.hpc import DATA_ROOT, load_report
    from moran_graphs.plots import load, pilot_agreement, precision, print_batch, print_run_report, random_noise_share
    return (DATA_ROOT, load, load_report, mo, pilot_agreement, plt, precision, print_batch, print_run_report,
            random_noise_share)


@app.cell
def _(mo):
    mo.md("""
    # Batch report

    How one finished batch went: what ran, whether verification passed, speed and waste, and
    whether n was enough. Reads only the report written by `hpc finalize`; nothing here
    simulates. The science figures live in the notebook of the batch's family.
    """)
    return


@app.cell
def _(DATA_ROOT, mo):
    # Finalized batches only: finalize writes verification.json last. Names start with the date.
    finished = sorted(p.parent.parent.name for p in DATA_ROOT.glob("*/report/verification.json"))
    batch = mo.ui.dropdown(finished, value=finished[-1], label="batch")
    batch
    return (batch,)


@app.cell
def _(batch, load, load_report):
    report = load_report(batch.value)
    results, _hists = load([batch.value])
    return report, results


@app.cell
def _(mo):
    mo.md("""
    ## What ran

    Plan, submission, graphs built, then the verification report.
    """)
    return


@app.cell
def _(batch, print_batch):
    print_batch(batch.value)
    return


@app.cell
def _(mo):
    mo.md("""
    ## How the batch went

    Your wait from submission to the finished report, CPU time and speed, how much worker time
    went to waste, and what each r cost.
    """)
    return


@app.cell
def _(batch, print_run_report):
    print_run_report(batch.value)
    return


@app.cell
def _(plt, report):
    _t = report["chunk_timing"]
    _fig, (_ax_workers, _ax_durations) = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    _t0 = _t["start"].min()
    for _k, (_worker, _part) in enumerate(_t.groupby(["job", "index"])):
        _ax_workers.barh(_k, _part["end"] - _part["start"], left=_part["start"] - _t0, height=0.8, color="#2a78d6")
    _ax_workers.set(xlabel="seconds since the first chunk started", ylabel="worker",
                    title="Chunks per worker (gaps are idle time)")
    _ax_durations.hist(_t["end"] - _t["start"], bins=30, color="#2a78d6")
    _ax_durations.set(xlabel="chunk wall time (s)", ylabel="chunks", title="Chunk durations (tune chunk_target_steps)")
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Monte Carlo precision

    How well each (graph, r) cell is measured: runs, fixed runs, SE and the relative 95% CI
    half-width of both metrics, against N. The dashed line is the target half-width
    `stage_two_plan` sizes n for. Fixed runs set the precision of both metrics, so cells with a
    small fixation probability are the noisiest. Mean fixation time is conditional on fixation;
    `fixation_prob` counts censored runs as not fixed (the verification report says if there
    were any).
    """)
    return


@app.cell
def _(precision, results):
    precision(results)
    return


@app.cell
def _(mo):
    mo.md("""
    How much of each random cloud's spread is simulation noise (Monte Carlo variance over the
    observed variance between its graphs). Near 0 the middle-95% band measures structure; near 1
    the band, and the stands-out test built on it, is mostly noise.
    """)
    return


@app.cell
def _(random_noise_share, results):
    random_noise_share(results)
    return


@app.cell
def _(mo):
    mo.md("""
    Stage-two batches only: each cell's estimate against its independent pilot estimate as a
    z-score. About 5% of cells should fall beyond 1.96; many more means the engine, the seeding
    or the SE is wrong.
    """)
    return


@app.cell
def _(pilot_agreement, results):
    pilot_agreement(results)
    return


@app.cell
def _(mo, plt, results):
    # One errorbar per graph only reads in a small batch; large batches use their family notebook.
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
    _out
    return


if __name__ == "__main__":
    app.run()
