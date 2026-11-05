# Avian shape at fixed N. The size sweep holds l_parabronchi = 2, and the 31-node batch used
# (7, 4), so avian points from different batches differ in shape, not only in size.
# Here n l = 2^k for k = 4 ... 10, so N = n l + 3 = 19, 35, ..., 1027 is fixed within a slice
# and n runs over every power of two (56 shapes), undirected and directed.
# (N = 2^k itself does not work: N - 3 is prime for 16, 32, 64, 512, 1024.) n = 1 is the cycle
# C_N, so those points should match Moran.
# Each undirected shape gets 100 random graphs of its own N and E (E = N - 1 + n, so no two
# shapes share them).
#
# Cost: roughly 75 CPU h (from the size sweep's measured rates; `describe` assumes N^2 steps
# per run and ignores skipping).
from pathlib import Path

from moran_graphs.plan import describe, make_plan, save_plan, spec
from moran_graphs.PopulationGraph import graph_size

BATCH = Path(__file__).stem

shapes = [(2**a, 2**(k - a)) for k in range(4, 11) for a in range(k + 1)]  # (n_parabronchi, l_parabronchi)
# Avian runs plain: in 2026-10-14-respiratory-size-sweep-2, skipping made avian (510, 2) at N = 1023
# 37x slower than plain. Random matches are explicit specs because a random_matches cloud copies the
# avian spec's skip setting, and these sparse random graphs run ~5x faster with skipping.
specs = []
for n, l in shapes:
    n_nodes, n_edges = graph_size("avian_graph", n_parabronchi=n, l_parabronchi=l)
    specs.append(spec("avian_graph", n_parabronchi=n, l_parabronchi=l))
    specs.append(spec("avian_graph", n_parabronchi=n, l_parabronchi=l, directed=True))
    specs.append(spec("random_graph", count=100, up_to=True, skip_null_steps=True, n_nodes=n_nodes, n_edges=n_edges))

plan = make_plan(BATCH, specs, r_values=[1.1], n_repeats=100_000,
                 zoo_seed=5, batch_seed=5, n_workers=300, queue="gsla-cpu",
                 description="avian (+ directed), every power-of-two n_parabronchi x l_parabronchi = 2^k, N 19 to 1027, 100 random matches")
describe(plan)
path = save_plan(plan, Path(__file__).with_suffix(".json"))
print(f"check with:  uv run python -m moran_graphs.hpc submit {path} --dry-run")
print(f"submit with: uv run python -m moran_graphs.hpc submit {path}")
print(f"watch with:  watch -n 10 uv run python -m moran_graphs.hpc status {BATCH}")
