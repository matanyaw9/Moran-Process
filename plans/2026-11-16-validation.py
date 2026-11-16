# First runs of the new pipeline. The graphs are the N = 31 validation set (complete, cycle, star,
# mammalian lung, one random tree) plus the avian and fish graph of the same size. Every one has
# old-engine results under the same hash: 2026-10-08-classical-old-batch-31N-2 (r = 1.0 to 2.0,
# 100k runs per cell) and the 2026-11-02 precision test (cycle and star, r = 1.1).
#
# The smoke run checks the LSF machinery (dispatcher, worker array, finalize) in about a minute.
# The validation run (1M runs per cell, about 15 CPU minutes) is compared with the old results and
# with exact values: the Moran formula, the star's Markov chain, neutral fixation probability per node.
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe, save_run, save_zoo
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem
R_VALUES = [1.0, 1.1, 1.2, 1.3, 2.0]

zoo = make_zoo(NAME, [
    recipe(PopulationGraph.complete_graph, n_nodes=31),
    recipe(PopulationGraph.cycle_graph, n_nodes=31),
    recipe(PopulationGraph.star_graph, n_nodes=31),
    recipe(PopulationGraph.mammalian_lung_graph, depth=4),
    recipe(PopulationGraph.avian_graph, n_parabronchi=7, l_parabronchi=4),
    recipe(PopulationGraph.fish_graph, n_rods=3, l_rod=3, lamellae=2),
    recipe(PopulationGraph.random_graph, n_nodes=30, n_edges=29, seed=3223194452),  # the old batch's random_n30_e29_i0
], seed=16, description="N = 31 validation graphs, all with old-engine results")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(f"{NAME}-smoke", NAME, R_VALUES, n=1_000, seed=1,
                                description="LSF smoke test")))
print("run:", save_run(make_run(NAME, NAME, R_VALUES, n=1_000_000, seed=2,
                                description="validation against the old engine and exact values")))
