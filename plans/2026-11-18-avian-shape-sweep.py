# Rerun of 2026-10-25-avian-shape-sweep (archived as archive/2026-10-25-avian-shape-sweep) with the same recipes,
# order and zoo seed. The avian shapes come back hash for hash; 54 of the 56 random clouds are new draws (exact
# sampler since 342b200, where the old ones came from an edge-swap MCMC), so their clouds compare by spread.
# Avian shape at fixed N. The size sweep holds l_parabronchi = 2, and the 31-node batch used (7, 4), so avian points
# from different batches differ in shape, not only in size. Here n l = 2^k for k = 4 ... 10, so N = n l + 3 = 19,
# 35, ..., 1027 is fixed within a slice and n runs over every power of two (56 shapes), undirected and directed.
# (N = 2^k itself does not work: N - 3 is prime for 16, 32, 64, 512, 1024.) n = 1 is the cycle C_N, so those
# points should match Moran.
# Each undirected shape gets 100 random graphs of its own N and E (E = N - 1 + n, so no two shapes share them),
# as explicit recipes in the old batch's order.
# One engine per run, plain: skipping made avian (510, 2) 37x slower, though it speeds the sparse random graphs
# up about 5x. Expect 160 to 230 CPU h (old: 60, skipping for the random graphs only).
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe, save_run, save_zoo
from moran_graphs.PopulationGraph import PopulationGraph, graph_size

NAME = Path(__file__).stem

shapes = [(2**a, 2**(k - a)) for k in range(4, 11) for a in range(k + 1)]  # (n_parabronchi, l_parabronchi)
recipes = []
for n, l in shapes:
    n_nodes, n_edges = graph_size("avian_graph", n_parabronchi=n, l_parabronchi=l)
    recipes += [
        recipe(PopulationGraph.avian_graph, n_parabronchi=n, l_parabronchi=l),
        recipe(PopulationGraph.avian_graph, n_parabronchi=n, l_parabronchi=l, directed=True),
        recipe(PopulationGraph.random_graph, count=100, up_to=True, n_nodes=n_nodes, n_edges=n_edges),
    ]

zoo = make_zoo(NAME, recipes, seed=5, description="avian (+ directed), every power-of-two n_parabronchi x "
                                                  "l_parabronchi = 2^k, N 19 to 1027, 100 random matches")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(NAME, NAME, [1.1], n=100_000, seed=5, engine="rust",
                                description="rerun of 2026-10-25-avian-shape-sweep")))
