# r = 0.9 (a deleterious mutant) on the graphs of 2026-12-02-respiratory-size-sweep with N <= 33, Bd and its dB
# twin, each a pilot followed by its stage two, all from one `hpc run`.
# Question: do the suppressors let deleterious mutants fix more often than the well-mixed population (complete
# graph), the grid and their ensemble of random graphs?
# Only small N: below r = 1 fixation_prob falls exponentially with N, fastest on amplifiers. On the Bd star a 100k
# pilot expects 32 fixations at N = 33 and 0.06 at N = 63, and a pilot cell without a fixation stops the stage two.
# r = 0.8 would end at N = 16 (0.12 expected at N = 31).
# Its own zoo: the shapes and controls are the same graphs (hashes) as the sweep's, the random graphs new draws.
import runpy
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo
from moran_graphs.PopulationGraph import graph_size

NAME = Path(__file__).stem
SEED = 20  # the dB twin takes SEED + 1000
MAX_N = 33
R = 0.9

sweep = runpy.run_path(str(Path(__file__).with_name("2026-12-02-respiratory-size-sweep.py")))
recipes = [line for line in sweep["recipes"] if graph_size(line["factory"], **line["kwargs"])[0] <= MAX_N]

zoo = make_zoo(NAME, recipes, seed=SEED, description=f"the graphs of 2026-12-02-respiratory-size-sweep with "
                                                     f"N <= {MAX_N} and their random matches")
runs = [
    make_run(NAME, NAME, [R], n=100_000, seed=SEED, engine="rust", stage_two=True,
             description=f"deleterious mutant (r = {R}) at small N, pilot"),
    make_run(f"{NAME}-dB", NAME, [R], n=100_000, seed=SEED + 1000, update_rule="dB", engine="rust", stage_two=True,
             description=f"dB twin of {NAME}: same zoo, r and n, its own seed, pilot"),
]
