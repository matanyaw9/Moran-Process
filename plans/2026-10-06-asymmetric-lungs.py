# Symmetric vs asymmetric lungs. flow_ratio 0.5 is the symmetric tree, 0.326 the human value.
# N only lands near 31 (28 to 33), and nearby flow ratios often give the same tree, which
# build_zoo drops as duplicates.
from pathlib import Path

import numpy as np

from moran_graphs.plan import describe, make_plan, save_plan, spec

BATCH = Path(__file__).stem

# Rounded so names and plan JSON stay readable; 0.326 is not on the grid, so add it.
flow_ratios = sorted(set(np.round(np.linspace(0.01, 0.5, 50), 3)) | {0.326})
# N misses 31 in jumps, so each lung gets 5 random graphs of its own N and E.
lung_specs = [spec("asymmetric_lung_graph", flow_ratio=float(f), n_nodes=31, random_matches=5) for f in flow_ratios]
plan = make_plan(BATCH, lung_specs, r_values=[1.1], n_repeats=100_000,
                 zoo_seed=2, batch_seed=2, n_workers=100, queue="gsla-cpu",
                 description="asymmetric lungs, n_nodes=31, flow_ratio in (0, 0.5]")
describe(plan)
path = save_plan(plan, Path(__file__).with_suffix(".json"))
print(f"check with:  uv run python -m moran_graphs.hpc submit {path} --dry-run")
print(f"submit with: uv run python -m moran_graphs.hpc submit {path}")
print(f"watch with:  watch -n 60 uv run python -m moran_graphs.hpc status {BATCH}")
