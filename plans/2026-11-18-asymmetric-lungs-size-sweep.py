# Rerun of 2026-10-07-asymmetric-lungs-size-sweep (archived as archive/2026-10-07-asymmetric-lungs-size-sweep)
# with the same recipes, order and zoo seed, so every lung and random tree comes back hash for hash.
# Asymmetric lungs across sizes: flow_ratio 0.1 to 0.5 in steps of 0.05, plus 0.326 (human), at target
# N = 15, 31, ..., 1023. At 0.5 these are exactly the complete binary trees; other flow ratios land near the
# target (964 to 1070 for 1023). 68 of 70 lungs survive dedup, plus 10 random trees per (N, E): 568 graphs.
# Cost: 27 CPU h in the old batch, 25.6 of them the random trees.
from pathlib import Path

import numpy as np

from moran_graphs.plan import make_run, make_zoo, recipe, save_run, save_zoo
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem

HUMAN_FLOW_RATIO = 0.326  # Kundu & Panchagnula 2023
flow_ratios = sorted(set(np.round(np.arange(0.1, 0.5 + 1e-9, 0.05), 3)) | {HUMAN_FLOW_RATIO})
target_sizes = [2**k - 1 for k in range(4, 11)]  # 15 ... 1023, the sizes of complete binary trees
zoo = make_zoo(NAME, [recipe(PopulationGraph.asymmetric_lung_graph, flow_ratio=float(f), n_nodes=n, random_matches=10)
                      for n in target_sizes for f in flow_ratios],
               seed=3, description="asymmetric lungs, flow_ratio 0.1 to 0.5 by 0.05 and 0.326, n_nodes 15 to 1023")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(NAME, NAME, [1.1], n=100_000, seed=3, engine="rust",
                                description="rerun of 2026-10-07-asymmetric-lungs-size-sweep")))
