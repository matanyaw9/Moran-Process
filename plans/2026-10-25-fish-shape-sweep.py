# Fish shape at fixed N. The size sweep holds l_rod = 3 and lamellae = 10 (4 at N = 16) and
# grows n_rods, so it says nothing about the other two axes.
# Here N = n_rods (1 + l_rod (1 + lamellae)) is exactly 16, 32, ..., 1024 and every
# (n_rods, l_rod, lamellae) that gives it runs: 8 to 38 shapes per size, 146 in total.
# n_rods is always a power of two (it divides 2^k); (1, 1, N - 2) is the star and (1, N - 1, 0)
# the line. (2, N/2 - 1, 0) is the line again, so build_zoo drops it.
# Undirected only: a directed fish is an out-tree, so under Bd only a mutant on the root can fix
# and fixation probability = 1/N for every shape (the size sweep confirms it).
# Fish are trees, so all shapes of one N share a single set of 100 random trees (700 in total).
#
# Cost: roughly 50 CPU h, mostly the hub-heavy shapes at N = 1024 run plain (the plain star
# took 4 CPU h there).
from pathlib import Path

from moran_graphs.plan import describe, make_plan, save_plan, spec

BATCH = Path(__file__).stem

# Fish runs plain: (1, 1, N - 2) is the star, where skipping took ~2 days per chunk at N = 1023.
# The random trees skip (sparse, ~5x faster) and come after their N's fish, so a random draw
# never displaces a fish shape in build_zoo.
specs = []
for N in [2**k for k in range(4, 11)]:
    for n_rods in range(1, N + 1):
        if N % n_rods:
            continue
        per_rod = N // n_rods - 1  # = l_rod * (1 + lamellae)
        for l_rod in range(1, per_rod + 1):
            if per_rod % l_rod == 0:
                specs.append(spec("fish_graph", n_rods=n_rods, l_rod=l_rod, lamellae=per_rod // l_rod - 1))
    specs.append(spec("random_graph", count=100, up_to=True, skip_null_steps=True, n_nodes=N, n_edges=N - 1))

plan = make_plan(BATCH, specs, r_values=[1.1], n_repeats=100_000,
                 zoo_seed=6, batch_seed=6, n_workers=800, queue="gsla-cpu",
                 description="fish, every n_rods x l_rod x lamellae with N = 2^k, N 16 to 1024, 100 random trees per N")
describe(plan)
path = save_plan(plan, Path(__file__).with_suffix(".json"))
print(f"check with:  uv run python -m moran_graphs.hpc submit {path} --dry-run")
print(f"submit with: uv run python -m moran_graphs.hpc submit {path}")
print(f"watch with:  watch -n 10 uv run python -m moran_graphs.hpc status {BATCH}")
