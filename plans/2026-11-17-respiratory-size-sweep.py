# Rerun of 2026-10-14-respiratory-size-sweep-2 (archived as archive/2026-10-14-respiratory-size-sweep-2) with the
# same recipes, order and zoo seed. The shapes and the random-tree clouds come back hash for hash; the cycle,
# avian and most grid clouds are new draws (exact sampler since 342b200).
# Question: does fixation time keep the order fish > mammal > avian > complete as N grows from 15 to 1023?
# - mammal: complete binary tree, depth 3 to 9, N = 15 ... 1023.
# - avian: parabronchi of length 2, N = 2 n + 3 = 15 ... 1023.
# - fish: rods of 3 center nodes; 4 lamellae each at N = 16, then 10 lamellae (34 nodes per rod), N = 34 ... 1020.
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
# Fish: one rod of length 3 with 10 lamellae is already 34 nodes, so N = 15 uses 4 lamellae.
sizes = [  # N, grid side, lung depth, n_parabronchi, fish n_rods, fish lamellae
    (15, 4, 3, 6, 1, 4),
    (31, 6, 4, 14, 1, 10),
    (63, 8, 5, 30, 2, 10),
    (127, 11, 6, 62, 4, 10),
    (255, 16, 7, 126, 8, 10),
    (511, 23, 8, 254, 15, 10),
    (1023, 32, 9, 510, 30, 10),
]
recipes = []
for N, side, depth, n_parabronchi, n_rods, lamellae in sizes:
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
        recipe(PopulationGraph.fish_graph, n_rods=n_rods, l_rod=3, lamellae=lamellae, random_matches=N_RANDOM),
        recipe(PopulationGraph.fish_graph, n_rods=n_rods, l_rod=3, lamellae=lamellae, directed=True),
    ]

zoo = make_zoo(NAME, recipes, seed=4, description="complete, grid, cycle, line, star, mammal, avian, fish (+ directed) "
                                                  "and random matches, N 15 to 1023")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(NAME, NAME, [1.1], n=100_000, seed=4, engine="rust",
                                description="rerun of 2026-10-14-respiratory-size-sweep-2")))
