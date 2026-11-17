# Rerun of 2026-10-08-classical-old-batch-31N-2 (archived as archive/2026-10-08-classical-old-batch-31N-2) with
# the same recipes, order and zoo seed: classical and respiratory graphs near N = 31 against 600 random graphs
# with N = 30 and E = 29 to 34, across five r values. The shapes and the E = 29 random trees come back hash for
# hash; E = 30 to 34 are new draws (exact sampler since 342b200).
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe, save_run, save_zoo
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem

zoo = make_zoo(NAME, [
    recipe(PopulationGraph.complete_graph, n_nodes=31),
    recipe(PopulationGraph.mammalian_lung_graph, depth=4),
    recipe(PopulationGraph.avian_graph, n_parabronchi=7, l_parabronchi=4),
    recipe(PopulationGraph.fish_graph, n_rods=3, l_rod=3, lamellae=2),
    *[recipe(PopulationGraph.random_graph, count=100, n_nodes=30, n_edges=30 + e) for e in range(-1, 5)],
], seed=1, description="complete, mammalian lung, avian and fish near N = 31; 100 random graphs per E = 29 to 34 at N = 30")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(NAME, NAME, [1, 1.1, 1.2, 1.3, 2], n=100_000, seed=1, engine="rust",
                                description="rerun of 2026-10-08-classical-old-batch-31N-2")))
