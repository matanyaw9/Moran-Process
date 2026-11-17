# Rerun of 2026-10-06-asymmetric-lungs (archived as archive/2026-10-06-asymmetric-lungs) with the same
# recipes, order and zoo seed, so every lung and random tree comes back hash for hash.
# Symmetric vs asymmetric lungs. flow_ratio 0.5 is the symmetric tree, 0.326 the human value. N only lands
# near 31 (28 to 33), and nearby flow ratios often give the same tree, which the zoo drops as a duplicate.
from pathlib import Path

import numpy as np

from moran_graphs.plan import make_run, make_zoo, recipe, save_run, save_zoo
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem

# Rounded so names stay readable; 0.326 is not on the grid, so add it.
flow_ratios = sorted(set(np.round(np.linspace(0.01, 0.5, 50), 3)) | {0.326})
# N misses 31 in jumps, so each lung gets 5 random graphs of its own N and E.
zoo = make_zoo(NAME, [recipe(PopulationGraph.asymmetric_lung_graph, flow_ratio=float(f), n_nodes=31, random_matches=5)
                      for f in flow_ratios],
               seed=2, description="asymmetric lungs, n_nodes=31, flow_ratio in (0, 0.5]")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(NAME, NAME, [1.1], n=100_000, seed=2, engine="rust",
                                description="rerun of 2026-10-06-asymmetric-lungs")))
