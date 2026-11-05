# Small pilot for testing stage_two_plan (N = 31, about a minute of CPU).
from pathlib import Path

from moran_graphs.plan import describe, make_plan, save_plan, spec

BATCH = Path(__file__).stem

specs = [
    spec("complete_graph", n_nodes=31),
    spec("cycle_graph", n_nodes=31),
    spec("star_graph", n_nodes=31, random_matches=10),
    spec("mammalian_lung_graph", depth=4, random_matches=10),
]
plan = make_plan(BATCH, specs, r_values=[1.1], n_repeats=10_000, zoo_seed=7, batch_seed=7, n_workers=10,
                 description="pilot for testing stage_two_plan")
describe(plan)
path = save_plan(plan, Path(__file__).with_suffix(".json"))
print(f"check with:  uv run python -m moran_graphs.hpc submit {path} --dry-run")
print(f"submit with: uv run python -m moran_graphs.hpc submit {path}")
print(f"watch with:  watch -n 10 uv run python -m moran_graphs.hpc status {BATCH}")
