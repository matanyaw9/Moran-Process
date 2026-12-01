# Asymmetric lungs over flow ratio and depth, made to be loaded together with 2026-11-25-respiratory-size-sweep
# (Bd with Bd, dB with dB): this batch adds the flow ratios that sweep lacks, so together they show every flow ratio
# from the mammalian tree (0.5) down to 0.1 at every depth, against random trees of the same N.
# - flow_ratio 0.1 to 0.45 by 0.05. The size sweep has 0.5 (the complete binary tree, its mammal, hash for hash)
#   and 0.326 (human), so they are left out here and each lung shows up once when the batches are loaded together.
# - depth 3 to 9, as the size sweep's mammal: the asymmetric lung has no depth parameter, so each takes the
#   n_nodes of the symmetric tree of that depth, 2^(depth + 1) - 1 = 15 ... 1023. N grows in jumps and lands near
#   it (964 to 1070 for 1023, 2026-11-18-asymmetric-lungs-size-sweep). At 15 nearby flow ratios can give one tree,
#   which the zoo drops as a duplicate, and flow_ratio 0.1 gives the 15-node line, also in the size sweep as a Line.
# - 100 random trees per N, as the size sweep, so a cloud has the same size whichever batch it comes from. Where
#   both batches have trees of one N (the lungs, line, star and fish there are trees too), loading them together
#   pools the two clouds: both are uniform labeled trees.
# - undirected only: a directed lung is an out-tree, with fixation probability 1/N whatever its asymmetry.
# Bd and its dB twin, 100k runs per graph, each a pilot followed by its stage two (fresh seed, n per graph for a
# 95% relative half-width of 2% on fixation_prob and mean_fixation_time, plan.stage_two_run).
# Cost is the random trees: 2026-11-18-asymmetric-lungs-size-sweep took 90 CPU h for its four runs with 10 per N;
# here 4,400 random trees instead of 500, so expect about 800.
from pathlib import Path

import numpy as np

from moran_graphs.plan import make_run, make_zoo, recipe
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem
SEED = 9  # the dB twin takes SEED + 1000, as in 2026-11-18-dB-twins

FLOW_RATIOS = np.round(np.arange(0.1, 0.45 + 1e-9, 0.05), 2).tolist()  # 0.1 ... 0.45
DEPTHS = range(3, 10)

zoo = make_zoo(NAME, [recipe(PopulationGraph.asymmetric_lung_graph, flow_ratio=flow_ratio, n_nodes=2**(depth + 1) - 1,
                             random_matches=100)
                      for depth in DEPTHS for flow_ratio in FLOW_RATIOS],
               seed=SEED, description="asymmetric lungs, flow_ratio 0.1 to 0.45 by 0.05, n_nodes of the symmetric "
                                      "tree of depth 3 to 9, 100 random trees per N")
runs = [
    make_run(NAME, NAME, [1.1], n=100_000, seed=SEED, engine="rust", stage_two=True,
             description="asymmetric lungs over flow ratio and depth, pilot"),
    make_run(f"{NAME}-dB", NAME, [1.1], n=100_000, seed=SEED + 1000, update_rule="dB", engine="rust", stage_two=True,
             description=f"dB twin of {NAME}: same zoo, r values and n, its own seed, pilot"),
]
