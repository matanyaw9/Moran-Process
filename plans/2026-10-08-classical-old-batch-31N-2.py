# Classical and respiratory graphs near N = 31 against 600 random graphs with N = 30 and
# E = 29 to 34, across five r values.
from pathlib import Path

from moran_graphs.plan import describe, make_plan, save_plan, spec

BATCH = Path(__file__).stem

specs = [
    spec("complete_graph", n_nodes=31),
    spec("mammalian_lung_graph", depth=4, skip_null_steps=True, random_matches=0),
    spec("avian_graph", n_parabronchi=7, l_parabronchi=4, random_matches=0),
    spec("fish_graph", n_rods=3, l_rod=3, lamellae=2, random_matches=0),
]
for e in range(-1, 5):
    specs.append(spec("random_graph", count=100, n_nodes=30, n_edges=30 + e))

plan = make_plan(BATCH, specs, r_values=[1, 1.1, 1.2, 1.3, 2], n_repeats=100_000,
                 zoo_seed=1, batch_seed=1, n_workers=100, queue="gsla-cpu")
describe(plan)
path = save_plan(plan, Path(__file__).with_suffix(".json"))
print(f"check with:  uv run python -m moran_graphs.hpc submit {path} --dry-run")
print(f"submit with: uv run python -m moran_graphs.hpc submit {path}")
print(f"watch with:  watch -n 10 uv run python -m moran_graphs.hpc status {BATCH}")
