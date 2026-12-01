import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt

    from moran_graphs import PopulationGraph
    from moran_graphs.plots import COLORS

    return COLORS, PopulationGraph, mo, plt


@app.cell
def _(mo):
    mo.md("""
    # Population graphs

    Every `PopulationGraph` factory at N about 63, undirected and directed, drawn with its stored
    layout (random graphs get a spring layout). Pick one below the gallery to draw it large.
    """)
    return


@app.cell
def _(PopulationGraph):
    _graphs = [
        PopulationGraph.complete_graph(n_nodes=63),
        PopulationGraph.grid_graph(width=8, height=8),
        PopulationGraph.cycle_graph(n_nodes=63),
        PopulationGraph.cycle_graph(n_nodes=63, directed=True),
        PopulationGraph.line_graph(n_nodes=63),
        PopulationGraph.line_graph(n_nodes=63, directed=True),
        PopulationGraph.star_graph(n_nodes=63),
        PopulationGraph.star_graph(n_nodes=63, directed=True),
        PopulationGraph.mammalian_lung_graph(depth=5),
        PopulationGraph.mammalian_lung_graph(depth=5, directed=True),
        PopulationGraph.asymmetric_lung_graph(flow_ratio=0.326, n_nodes=63),
        PopulationGraph.random_graph(n_nodes=63, n_edges=62, seed=0),
        PopulationGraph.avian_graph(n_parabronchi=30, l_parabronchi=2),
        PopulationGraph.avian_graph(n_parabronchi=30, l_parabronchi=2, directed=True),
        PopulationGraph.fish_graph(n_rods=2, l_rod=3, lamellae=10),
        PopulationGraph.fish_graph(n_rods=2, l_rod=3, lamellae=10, directed=True),
    ]
    gallery = {graph.name: graph for graph in _graphs}
    return (gallery,)


@app.cell
def _(COLORS, gallery, plt):
    _fig, _axes = plt.subplots(4, 4, figsize=(14, 14), layout="constrained")
    for _ax, (_label, _graph) in zip(_axes.flat, gallery.items()):
        _graph.draw(ax=_ax, descriptive=False, node_size=12, node_color=COLORS[_graph.category])
        _ax.set_title(f"{_label}\nN = {_graph.graph.number_of_nodes()}, E = {_graph.graph.number_of_edges()}",
                      fontsize=9)
    _fig
    return


@app.cell
def _(gallery, mo):
    graph_choice = mo.ui.dropdown(gallery, value=next(iter(gallery)), label="graph")
    graph_choice
    return (graph_choice,)


@app.cell
def _(COLORS, graph_choice):
    graph_choice.value.draw(node_color=COLORS[graph_choice.value.category]).figure
    return


if __name__ == "__main__":
    app.run()
