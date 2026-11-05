# Asymmetric lungs across sizes. flow_ratio 0.1 to 0.5 in steps of 0.05, plus 0.326 (human),
# at target N = 15, 31, ..., 1023: at 0.5 these are exactly the complete binary trees.
# Other flow ratios land near the target (e.g. 964 to 1070 for 1023). 68 of 70 lung specs
# survive dedup, plus 10 random matches per (N, E): 568 graphs.
#
# Cost: `describe` assumes N^2 steps per run, but lungs and random trees at N = 31 took about
# 9 N^2, so expect roughly 10x its figure (about 450 CPU h, under an hour on 1000 workers if
# the N^2 scaling holds; slower if large trees scale worse).
from pathlib import Path

import numpy as np

from moran_graphs.plan import describe, make_plan, save_plan, spec

BATCH = Path(__file__).stem

HUMAN_FLOW_RATIO = 0.326  # Kundu & Panchagnula 2023
flow_ratios = sorted(set(np.round(np.arange(0.1, 0.5 + 1e-9, 0.05), 3)) | {HUMAN_FLOW_RATIO})
target_sizes = [2**k - 1 for k in range(4, 11)]  # 15 ... 1023, the sizes of complete binary trees
lung_specs = [spec("asymmetric_lung_graph", flow_ratio=float(f), n_nodes=n, random_matches=10)
              for n in target_sizes for f in flow_ratios]
plan = make_plan(BATCH, lung_specs, r_values=[1.1], n_repeats=100_000,
                 zoo_seed=3, batch_seed=3, n_workers=1000, queue="gsla-cpu",
                 description="asymmetric lungs, flow_ratio 0.1 to 0.5 by 0.05 and 0.326, n_nodes 15 to 1023")
describe(plan)
path = save_plan(plan, Path(__file__).with_suffix(".json"))
print(f"check with:  uv run python -m moran_graphs.hpc submit {path} --dry-run")
print(f"submit with: uv run python -m moran_graphs.hpc submit {path}")
print(f"watch with:  watch -n 60 uv run python -m moran_graphs.hpc status {BATCH}")
