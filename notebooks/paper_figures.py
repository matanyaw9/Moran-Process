import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import pandas as pd

    from moran_graphs.hpc import load_report
    from moran_graphs.plots import (RATIO_ERROR_NOTE, load, organ_gallery, probability_time_plane,
                                    size_sweep_versus_random, start_node_degrees, start_node_roles, start_site,
                                    structure)
    return (Path, RATIO_ERROR_NOTE, load, load_report, mo, organ_gallery, pd, probability_time_plane,
            size_sweep_versus_random, start_node_degrees, start_node_roles, start_site, structure)


@app.cell
def _(mo):
    mo.md("""
    # Paper figures

    Draws the paper's figures at print size and writes them as PDFs into the paper's `figures/`
    folder, so `\\includegraphics[width=\\linewidth]` shows the fonts at their true size (8 pt,
    titles 9 pt). Running this file as a script rebuilds every PDF. Reads only the reports
    written by `hpc finalize` (`load` raises if one is missing); nothing here simulates.

    The figures carry no run stamp: the cell below names the runs, and each PDF stores them in
    its metadata (Subject). Mean times are conditional on fixation.
    """)
    return


@app.cell
def _(Path):
    FIGURES = Path("/home/labs/pilpel/matanyaw/paper/figures")
    R = 1.1
    # Each pair is a Bd run and its dB twin. The 2026-11-25 size sweep replicates 2026-11-18 and adds the human lung.
    SIZE_SWEEP_RUNS = ["2026-11-25-respiratory-size-sweep-stage-two", "2026-11-25-respiratory-size-sweep-dB-stage-two"]
    ASYMMETRIC_RUNS = ["2026-11-25-asymmetric-lungs-size-sweep-stage-two",
                       "2026-11-25-asymmetric-lungs-size-sweep-dB-stage-two"]
    AVIAN_RUNS = ["2026-11-18-avian-shape-sweep-stage-two", "2026-11-18-avian-shape-sweep-dB-stage-two"]
    FISH_RUNS = ["2026-11-24-fish-factorial-sweep-stage-two", "2026-11-24-fish-factorial-sweep-dB-stage-two"]
    # The organs drawn in Fig 4, run again with every start node held to the 2% standard (stage two holds the graph)
    START_SITE_RUNS = ["2026-12-02-start-site", "2026-12-02-start-site-dB"]
    FIGURES.mkdir(exist_ok=True)
    return ASYMMETRIC_RUNS, AVIAN_RUNS, FIGURES, FISH_RUNS, R, SIZE_SWEEP_RUNS, START_SITE_RUNS


@app.cell
def _(R, SIZE_SWEEP_RUNS, load, pd):
    def both_rules(runs):
        # load() refuses to mix update rules (their random clouds would pool), so each rule is loaded on its own
        return pd.concat([load([run])[0] for run in runs], ignore_index=True)

    def closest(results, category, directed, n):
        """The graphs of one category whose N is closest to n."""
        graphs = results[(results["category"] == category) & (results["is_directed"] == directed)]
        return graphs[graphs["n_nodes"].sub(n).abs() == graphs["n_nodes"].sub(n).abs().min()]

    size_sweep = both_rules(SIZE_SWEEP_RUNS)
    size_sweep = size_sweep[size_sweep["r"] == R]
    return both_rules, closest, size_sweep


@app.cell
def _(mo):
    mo.md("""
    ## Figure 1: the organs as graphs, each above a random graph of the same N and E
    """)
    return


@app.cell
def _(FIGURES, SIZE_SWEEP_RUNS, closest, organ_gallery, pd, size_sweep):
    _bd = size_sweep[size_sweep["update_rule"] == "Bd"]
    _organs = pd.concat([closest(_bd, "Mammalian lung", False, 31).assign(label="Mammalian lung"),
                         closest(_bd, "Asymmetric lung", False, 31).assign(label="Human lung"),
                         closest(_bd, "Avian lung", False, 31).assign(label="Avian lung, two-way"),
                         closest(_bd, "Avian lung", True, 31).assign(label="Avian lung, one-way"),
                         closest(_bd, "Fish gill", False, 31).assign(label="Fish gill")])
    _fig = organ_gallery(_bd, _organs)
    _fig.savefig(FIGURES / "organs.pdf", metadata={"Subject": SIZE_SWEEP_RUNS[0]})
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Figure 2: the probability-time plane at N about 1,000, Bd and dB
    """)
    return


@app.cell
def _(FIGURES, SIZE_SWEEP_RUNS, probability_time_plane, size_sweep):
    _fig = probability_time_plane(size_sweep)
    _fig.savefig(FIGURES / "probability_time_plane.pdf", metadata={"Subject": ", ".join(SIZE_SWEEP_RUNS)})
    _fig
    return


@app.cell
def _(RATIO_ERROR_NOTE, mo):
    mo.vstack([mo.md("""
    ## Figure 3: the organs against random graphs of the same N and E, Bd and dB
    """), mo.callout(mo.md(RATIO_ERROR_NOTE), kind="info")])
    return


@app.cell
def _(FIGURES, SIZE_SWEEP_RUNS, size_sweep, size_sweep_versus_random):
    _fig = size_sweep_versus_random(size_sweep)
    _fig.savefig(FIGURES / "size_sweep_versus_random.pdf", metadata={"Subject": ", ".join(SIZE_SWEEP_RUNS)})
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Figure 4: where the mutant starts

    Read from the per-start-node tables (`nodes.parquet`): every run cycles its start evenly over the nodes.
    Panels A and B read the start-site runs, sized so that every start node, not only the whole graph, has a 95%
    half-width of 2%. Panels C and D read the size sweep. The tables below are the numbers behind C and D.
    """)
    return


@app.cell
def _(R, SIZE_SWEEP_RUNS, START_SITE_RUNS, both_rules, closest, load_report, pd, size_sweep, start_node_degrees,
      start_node_roles):
    nodes = pd.concat([load_report(run)["nodes"].assign(run=run) for run in SIZE_SWEEP_RUNS], ignore_index=True)
    drawn_nodes = pd.concat([load_report(run)["nodes"].assign(run=run) for run in START_SITE_RUNS], ignore_index=True)
    _organs = ("Mammalian lung", "Fish gill", "Avian lung")
    _start_site = both_rules(START_SITE_RUNS)
    drawn = pd.concat([closest(_start_site[_start_site["r"] == R], category, False, 31) for category in _organs])
    roles = start_node_roles(pd.concat([closest(size_sweep, category, False, 1023) for category in _organs]), nodes)
    _trees = size_sweep[(size_sweep["category"] == "Random") & (size_sweep["n_nodes"] == 31) & (size_sweep["n_edges"] == 30)]
    degrees = start_node_degrees(_trees, nodes)
    roles[["category", "n_nodes", "update_rule", "role", "nodes", "n", "n_fixed", "fixation_prob_over_mean"]].round(3)
    return degrees, drawn, drawn_nodes, roles


@app.cell
def _(degrees):
    degrees.round(3)
    return


@app.cell
def _(FIGURES, SIZE_SWEEP_RUNS, START_SITE_RUNS, degrees, drawn, drawn_nodes, roles, start_site):
    _fig = start_site(drawn, drawn_nodes, roles, degrees)
    _fig.savefig(FIGURES / "start_site.pdf", metadata={"Subject": ", ".join(START_SITE_RUNS + SIZE_SWEEP_RUNS)})
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Figure 5: what structure sets each verdict

    The asymmetric lungs are loaded with the size sweep, which holds the symmetric lung (flow ratio 0.5) and the
    human lung (0.326). The two runs share some graphs, which are drawn once per run.
    """)
    return


@app.cell
def _(ASYMMETRIC_RUNS, AVIAN_RUNS, FIGURES, FISH_RUNS, SIZE_SWEEP_RUNS, both_rules, load, pd, structure):
    _lungs = pd.concat([load([asymmetric, size])[0] for asymmetric, size in zip(ASYMMETRIC_RUNS, SIZE_SWEEP_RUNS)],
                       ignore_index=True)
    _fig = structure(_lungs, both_rules(AVIAN_RUNS), both_rules(FISH_RUNS))
    _fig.savefig(FIGURES / "structure.pdf",
                 metadata={"Subject": ", ".join(ASYMMETRIC_RUNS + SIZE_SWEEP_RUNS + AVIAN_RUNS + FISH_RUNS)})
    _fig
    return


if __name__ == "__main__":
    app.run()
