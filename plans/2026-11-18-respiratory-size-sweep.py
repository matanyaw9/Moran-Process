# Redo of 2026-10-14-respiratory-size-sweep-2 (archived as archive/2026-10-14-respiratory-size-sweep-2) with the
# same order and zoo seed, but every family now grows along one axis only. Fish used to switch from 4 to 10
# lamellae after N = 16, so its first step was a change of shape; it now keeps 4 lamellae. The other shapes come
# back hash for hash; the fish, cycle, avian and most grid clouds are new draws (exact sampler since 342b200).
# Question: does fixation time keep the order fish > mammal > avian > complete as N grows from 15 to 1023?
# - mammal: complete binary tree, depth 3 to 9, N = 15 ... 1023.
# - avian: parabronchi of length 2, N = 2 n + 3 = 15 ... 1023. Only n grows, so the inlet and outlet air sacs
#   have degree n + 1 and the graph tends to a double star; the avian shape sweep covers the other axes.
# - fish: rods of 3 center nodes with 4 lamellae each (16 nodes per rod), n_rods = 1 ... 64, N = 16 ... 1024.
#   The fish shape sweep covers the other axes.
# - references: complete, grid, cycle, line, star at about the same N.
# - every shape except complete and grid also runs directed (no random matches: random_graph is undirected).
# - each undirected shape except complete gets 100 random graphs of its own N and E (shapes of the same N and E
#   share them).
# One engine per run, plain: null-step skipping cost 712 CPU h on the undirected stars (2026-10-12) and made avian
# (510, 2) 37x slower; it would only speed up the random graphs. Expect about 150 CPU h (old: 81).
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe, save_run, save_zoo
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem

N_RANDOM = 100  # random graphs per (N, E)
N_VALUES = [2**k - 1 for k in range(4, 11)]  # 15 ... 1023
GRID_SIDES = [round(N**0.5) for N in N_VALUES]  # 4 ... 32, the square grid closest to N
LUNG_DEPTHS = range(3, 10)  # N = 2^(depth + 1) - 1
N_PARABRONCHI = [(N - 3) // 2 for N in N_VALUES]  # 6 ... 510, avian N = 2 n + 3
FISH_N_RODS = [(N + 1) // 16 for N in N_VALUES]  # 1 ... 64, fish N = 16 n_rods = N + 1

recipes = []
for N, side, depth, n_parabronchi, n_rods in zip(N_VALUES, GRID_SIDES, LUNG_DEPTHS, N_PARABRONCHI, FISH_N_RODS):
    recipes += [
        recipe(PopulationGraph.complete_graph, n_nodes=N),
        recipe(PopulationGraph.grid_graph, width=side, height=side, random_matches=N_RANDOM),
        recipe(PopulationGraph.cycle_graph, n_nodes=N, random_matches=N_RANDOM),
        recipe(PopulationGraph.cycle_graph, n_nodes=N, directed=True),
        recipe(PopulationGraph.line_graph, n_nodes=N, random_matches=N_RANDOM),
        recipe(PopulationGraph.line_graph, n_nodes=N, directed=True),
        recipe(PopulationGraph.star_graph, n_nodes=N, random_matches=N_RANDOM),
        recipe(PopulationGraph.star_graph, n_nodes=N, directed=True),
        recipe(PopulationGraph.mammalian_lung_graph, depth=depth, random_matches=N_RANDOM),
        recipe(PopulationGraph.mammalian_lung_graph, depth=depth, directed=True),
        recipe(PopulationGraph.avian_graph, n_parabronchi=n_parabronchi, l_parabronchi=2, random_matches=N_RANDOM),
        recipe(PopulationGraph.avian_graph, n_parabronchi=n_parabronchi, l_parabronchi=2, directed=True),
        recipe(PopulationGraph.fish_graph, n_rods=n_rods, l_rod=3, lamellae=4, random_matches=N_RANDOM),
        recipe(PopulationGraph.fish_graph, n_rods=n_rods, l_rod=3, lamellae=4, directed=True),
    ]

zoo = make_zoo(NAME, recipes, seed=4, description="complete, grid, cycle, line, star, mammal, avian, fish (+ directed) "
                                                  "and random matches, N 15 to 1023")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(NAME, NAME, [1.1], n=100_000, seed=4, engine="rust",
                                description="redo of 2026-10-14-respiratory-size-sweep-2, fish with 4 lamellae")))
