import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from moran_graphs.plots import COLORS, LABELS, lines, load, stamp, time_violins


    return load, mo


@app.cell
def _(mo):
    batch_choices = mo.ui.multiselect(
        ["2026-11-24-fish-factorial-sweep", "2026-11-24-fish-factorial-sweep-dB"])
    batch_choices
    return (batch_choices,)


@app.cell
def _(batch_choices, load):
    results, hists = {}, {}

    for _batch in batch_choices.value:
        results[_batch], hists[_batch] = load([batch_choices.value])
    # I see that load is already getting a list so maybe this is a better line: results, hists = load([batch_choices.value])
    return


if __name__ == "__main__":
    app.run()
