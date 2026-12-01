# The respiratory size sweep of 2026-11-18-respiratory-size-sweep with the human asymmetric lung added, Bd and its
# dB twin, each a pilot followed by its stage two, all from one `hpc run`.
# Question: does fixation time keep the order fish > mammal > avian > complete as N grows from 15 to 1023, and where
# does the human lung sit next to the symmetric one?
# - mammal: complete binary tree, depth 3 to 9, N = 15 ... 1023.
# - asymmetric lung: flow_ratio 0.326, the human value (Kundu & Panchagnula 2023), with the n_nodes closest to the
#   mammal's N. N grows in jumps, so it lands at 13, 33, 63, 127, 264, 525, 1018.
# - avian: parabronchi of length 2, N = 2 n + 3 = 15 ... 1023. Only n grows, so the inlet and outlet air sacs
#   have degree n + 1 and the graph tends to a double star; the avian shape sweep covers the other axes.
# - fish: rods of 3 center nodes with 4 lamellae each (16 nodes per rod), n_rods = 1 ... 64, N = 16 ... 1024.
#   The fish shape sweep covers the other axes.
# - references: complete, grid, cycle, line, star at about the same N.
# - every shape except complete and grid also runs directed (no random matches: random_graph is undirected).
# - each undirected shape except complete gets 100 random graphs of its own N and E. Shapes of the same N and E
#   share them: the asymmetric lung at N = 63 and 127 shares the trees of the mammal, line and star.
# The shapes come back hash for hash from 2026-11-18; the random clouds are new draws (a new zoo seed).
# One engine per run, plain: skipping is slow on stars and on avian (510, 2). The 2026-11-18 sweep took 337 CPU h
# for its four runs (Bd 87, dB 64, stage twos 81 and 105); the lung adds 500 random trees to about 3,600 graphs, so
# expect about 390.
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem
SEED = 8  # the dB twin takes SEED + 1000, as in 2026-11-18-dB-twins

N_RANDOM = 100  # random graphs per (N, E)
HUMAN_FLOW_RATIO = 0.326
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
        recipe(PopulationGraph.asymmetric_lung_graph, flow_ratio=HUMAN_FLOW_RATIO, n_nodes=N, random_matches=N_RANDOM),
        recipe(PopulationGraph.asymmetric_lung_graph, flow_ratio=HUMAN_FLOW_RATIO, n_nodes=N, directed=True),
        recipe(PopulationGraph.avian_graph, n_parabronchi=n_parabronchi, l_parabronchi=2, random_matches=N_RANDOM),
        recipe(PopulationGraph.avian_graph, n_parabronchi=n_parabronchi, l_parabronchi=2, directed=True),
        recipe(PopulationGraph.fish_graph, n_rods=n_rods, l_rod=3, lamellae=4, random_matches=N_RANDOM),
        recipe(PopulationGraph.fish_graph, n_rods=n_rods, l_rod=3, lamellae=4, directed=True),
    ]

zoo = make_zoo(NAME, recipes, seed=SEED, description="complete, grid, cycle, line, star, mammal, human asymmetric "
                                                     "lung, avian, fish (+ directed) and random matches, N 15 to 1023")
runs = [
    make_run(NAME, NAME, [1.1], n=100_000, seed=SEED, engine="rust", stage_two=True,
             description="respiratory size sweep with the human asymmetric lung, pilot"),
    make_run(f"{NAME}-dB", NAME, [1.1], n=100_000, seed=SEED + 1000, update_rule="dB", engine="rust", stage_two=True,
             description=f"dB twin of {NAME}: same zoo, r values and n, its own seed, pilot"),
]
