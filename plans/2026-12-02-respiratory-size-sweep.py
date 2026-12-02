# The respiratory size sweep of 2026-11-25-respiratory-size-sweep, which it replaces, with three controls for every
# graph and six r values, Bd and dB, all from one `hpc run`.
# Question: is a lung an amplifier or a suppressor at every r > 1, against the well-mixed population (complete
# graph), a population spread over a plane (grid) and its ensemble of random graphs (same N and E)? And how do the
# neutral fixation times (r = 1) compare?
# - shapes as in 2026-11-25: mammal (depth 3 to 9), human asymmetric lung (flow_ratio 0.326), avian (parabronchi
#   of length 2), fish (rods of 3 centers with 4 lamellae), cycle, line, star; each also directed (no random
#   matches: random_graph is undirected). Each undirected shape gets 100 random graphs of its N and E.
# - controls at every N of a shape (13 ... 1024, 19 values): the complete graph, and the near-square grid of N
#   nodes, width ceil(sqrt N), filled row by row (a full rectangle of a prime N is a line), with its own random graphs.
# - one run per r value: a run's results.jsonl was 0.7 to 0.8 GB at one r, and finalize needed 6.3 GB for 0.7.
# - r = 1.05 ... 2 each a pilot and its stage two. r = 1 is a pilot only: fixation_prob is exactly 1/N there (a
#   check), and a 2% stage two needs n ~ 9,600 N per cell (~16,000 CPU h). Below r = 1 fixation_prob is too small
#   to measure at large N: 2026-12-02-deleterious-size-sweep takes r = 0.9 at N <= 33.
# Cost: 2026-11-25 took 480 CPU h at r = 1.1 over its four runs; 2026-11-18-classical-31N puts r = 1.2, 1.3 and 2
# at 0.85, 0.75 and 0.5 of that, and 1.05 should be about 1.6x. About 2,600 CPU h: 4 to 5 h on the 672 gsla-cpu slots.
import math
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe
from moran_graphs.PopulationGraph import PopulationGraph, graph_size

NAME = Path(__file__).stem
SEED = 10  # run i takes SEED + i, its dB twin SEED + 1000 + i

N_RANDOM = 100  # random graphs per (N, E)
HUMAN_FLOW_RATIO = 0.326
R_VALUES = [1.1, 1.2, 1.3, 2, 1.05]  # launch order: what replaces 2026-11-25 first, the slow 1.05 last
SWEEP_N = [2**k - 1 for k in range(4, 11)]  # 15 ... 1023
LUNG_DEPTHS = range(3, 10)  # N = 2^(depth + 1) - 1
N_PARABRONCHI = [(N - 3) // 2 for N in SWEEP_N]  # avian N = 2 n + 3
FISH_N_RODS = [(N + 1) // 16 for N in SWEEP_N]  # fish N = 16 n_rods = N + 1

shapes = []
for N, depth, n_parabronchi, n_rods in zip(SWEEP_N, LUNG_DEPTHS, N_PARABRONCHI, FISH_N_RODS):
    for factory, kwargs in [
        (PopulationGraph.cycle_graph, {"n_nodes": N}),
        (PopulationGraph.line_graph, {"n_nodes": N}),
        (PopulationGraph.star_graph, {"n_nodes": N}),
        (PopulationGraph.mammalian_lung_graph, {"depth": depth}),
        (PopulationGraph.asymmetric_lung_graph, {"flow_ratio": HUMAN_FLOW_RATIO, "n_nodes": N}),
        (PopulationGraph.avian_graph, {"n_parabronchi": n_parabronchi, "l_parabronchi": 2}),
        (PopulationGraph.fish_graph, {"n_rods": n_rods, "l_rod": 3, "lamellae": 4}),
    ]:
        shapes += [recipe(factory, random_matches=N_RANDOM, **kwargs), recipe(factory, directed=True, **kwargs)]

controls = []
for N in sorted({graph_size(line["factory"], **line["kwargs"])[0] for line in shapes}):
    width = math.ceil(N**0.5)
    controls += [recipe(PopulationGraph.complete_graph, n_nodes=N),
                 recipe(PopulationGraph.grid_graph, width=width, height=math.ceil(N / width), n_nodes=N,
                        random_matches=N_RANDOM)]
recipes = shapes + controls

zoo = make_zoo(NAME, recipes, seed=SEED, description="mammal, human asymmetric lung, avian, fish, cycle, line, star "
                                                     "(+ directed), complete and grid at every N, random matches, "
                                                     "N 13 to 1024")
runs = []
for i, r in enumerate(R_VALUES):
    runs += [
        make_run(f"{NAME}-r{r:g}", NAME, [r], n=100_000, seed=SEED + i, engine="rust", stage_two=True,
                 description=f"respiratory size sweep with three controls, r = {r:g}, pilot"),
        make_run(f"{NAME}-dB-r{r:g}", NAME, [r], n=100_000, seed=SEED + 1000 + i, update_rule="dB", engine="rust",
                 stage_two=True, description=f"dB twin of {NAME}-r{r:g}, pilot"),
    ]
runs += [
    make_run(f"{NAME}-r1", NAME, [1], n=100_000, seed=SEED + len(R_VALUES), engine="rust",
             description="respiratory size sweep with three controls, neutral (r = 1), no stage two"),
    make_run(f"{NAME}-dB-r1", NAME, [1], n=100_000, seed=SEED + 1000 + len(R_VALUES), update_rule="dB",
             engine="rust", description=f"dB twin of {NAME}-r1, no stage two"),
]
