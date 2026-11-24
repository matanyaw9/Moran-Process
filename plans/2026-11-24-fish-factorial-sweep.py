# Fish gill shape along three independent axes: every n_rods x l_rod x lamellae of the grid below with
# 16 <= N <= 1024, N = n_rods (1 + l_rod (1 + lamellae)). 2026-11-18-fish-shape-sweep fixed N instead and kept the
# shapes that hit it exactly, so two parameters always pinned the third and none could move alone.
# All three axes double: n_rods and l_rod over 1, 2, 4, ..., lamellae over 0, 1, 3, 7, ..., so that 1 + lamellae
# (a center node with its lamellae) doubles. Then N = n_rods (1 + 2^m), and the shapes with the same n_rods and
# l_rod (1 + lamellae) = 2^m share N: 201 shapes over 46 sizes, each size a family trading l_rod against lamellae.
# The cap bites one doubling early: most lines end at N = 513 to 768, as their next step is over 1024.
# (n_rods, 2, 0) is (n_rods, 1, 1), a center node with one lamella being a two-node filament, so the zoo drops 6
# duplicates (n_rods 8 to 256) and keeps 195 fish; a line through either point has to read that one graph.
# Each shape gets 100 random trees of its N, one cloud per size. N >= 16 because smaller sizes have too few distinct
# trees: dedup would turn the cloud into every unlabeled tree once instead of uniform labeled draws.
# Undirected only: a directed fish is an out-tree, with fixation probability 1/N whatever its shape.
# Two stages: Bd and its dB twin on one zoo, 100k runs per graph, each a pilot followed by its stage two (fresh seed,
# n per graph for a 95% relative half-width of 2% on fixation_prob and mean_fixation_time, plan.stage_two_run).
# One engine per run, plain: skipping is slow on stars and multi-hub fish. Expect about 160 CPU h for the Bd pilot
# (cost model fitted on 2026-11-18-fish-shape-sweep, within 2x), 20 for the dB pilot and about 105 for both stage
# twos: the 2026-11-18 fish stage two took half its Bd pilot and 1.5x its dB pilot, since hub shapes rarely fix
# under dB.
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem
DOUBLING = [2**k for k in range(10)]  # 1 ... 512
SEED = 7  # the dB twin takes SEED + 1000, as in 2026-11-18-dB-twins

recipes = []
for n_rods in DOUBLING:
    for l_rod in DOUBLING:
        for lamellae in [d - 1 for d in DOUBLING]:
            N = n_rods * (1 + l_rod * (1 + lamellae))
            if 16 <= N <= 1024:
                recipes.append(recipe(PopulationGraph.fish_graph, n_rods=n_rods, l_rod=l_rod, lamellae=lamellae,
                                      random_matches=100))

zoo = make_zoo(NAME, recipes, seed=SEED, description="fish, n_rods x l_rod x (1 + lamellae) over powers of two, "
                                                     "N 16 to 1024, 100 random trees per N")
runs = [
    make_run(NAME, NAME, [1.1], n=100_000, seed=SEED, engine="rust", stage_two=True,
             description="fish shape along three independent axes, pilot"),
    make_run(f"{NAME}-dB", NAME, [1.1], n=100_000, seed=SEED + 1000, update_rule="dB", engine="rust", stage_two=True,
             description=f"dB twin of {NAME}: same zoo, r values and n, its own seed, pilot"),
]
