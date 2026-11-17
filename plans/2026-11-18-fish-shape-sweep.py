# Rerun of 2026-10-25-fish-shape-sweep (archived as archive/2026-10-25-fish-shape-sweep) with the same recipes,
# order and zoo seed, so every fish and random tree comes back hash for hash.
# Fish shape at fixed N. The size sweep holds l_rod = 3 and lamellae = 4 and grows n_rods, so it says nothing
# about the other two axes (its fish are the (N / 16, 3, 4) shapes here, hash for hash). Here N = n_rods (1 + l_rod (1 + lamellae)) is exactly 16, 32, ..., 1024
# and every (n_rods, l_rod, lamellae) that gives it runs: 8 to 38 shapes per size, 146 in total. n_rods is always
# a power of two (it divides 2^k); (1, 1, N - 2) is the star and (1, N - 1, 0) the line. (2, N/2 - 1, 0) is the
# line again, so the zoo drops it.
# Undirected only: a directed fish is an out-tree, so under Bd only a mutant on the root can fix and fixation
# probability = 1/N for every shape (the size sweep confirms it).
# Fish are trees, so all shapes of one N share one set of 100 random trees (700 in total), placed after their N's
# fish so that a random draw never displaces a fish shape in dedup.
# One engine per run, plain: (1, 1, N - 2) is the star, where skipping took ~2 days per chunk at N = 1023.
# Expect about 240 CPU h (old: 213, with skipping for the random trees).
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe, save_run, save_zoo
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem

recipes = []
for N in [2**k for k in range(4, 11)]:
    for n_rods in range(1, N + 1):
        if N % n_rods:
            continue
        per_rod = N // n_rods - 1  # = l_rod * (1 + lamellae)
        for l_rod in range(1, per_rod + 1):
            if per_rod % l_rod == 0:
                recipes.append(recipe(PopulationGraph.fish_graph, n_rods=n_rods, l_rod=l_rod, lamellae=per_rod // l_rod - 1))
    recipes.append(recipe(PopulationGraph.random_graph, count=100, up_to=True, n_nodes=N, n_edges=N - 1))

zoo = make_zoo(NAME, recipes, seed=6, description="fish, every n_rods x l_rod x lamellae with N = 2^k, N 16 to 1024, "
                                                  "100 random trees per N")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(NAME, NAME, [1.1], n=100_000, seed=6, engine="rust",
                                description="rerun of 2026-10-25-fish-shape-sweep")))
