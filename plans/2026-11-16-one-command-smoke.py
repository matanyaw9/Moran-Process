# First LSF run of the one-command flow: the zoo does not exist yet, so `run` builds it with the
# same workers (graph attempts, then each graph's properties), then simulates and reports.
# A mammalian lung and an avian lung of N = 31, each with 20 random matches: random trees (E = N - 1,
# drawn exactly) for the lung, and random connected graphs with E = 37 for the avian lung, which
# takes random_graph's slower path. 42 graphs x 10k runs at r = 1.1: about a CPU minute.
#
#   python plans/2026-11-16-one-command-smoke.py
#   python -m moran_graphs.hpc run 2026-11-16-one-command-smoke --workers 10
#   watch -n 10 python -m moran_graphs.hpc status 2026-11-16-one-command-smoke
from pathlib import Path

from moran_graphs.plan import make_run, make_zoo, recipe, save_run, save_zoo
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem

zoo = make_zoo(NAME, [
    recipe(PopulationGraph.mammalian_lung_graph, depth=4, random_matches=20),
    recipe(PopulationGraph.avian_graph, n_parabronchi=7, l_parabronchi=4, random_matches=20),
], seed=17, description="one-command smoke: lung and avian lung, 20 random matches each")
print("zoo:", save_zoo(zoo))
print("run:", save_run(make_run(NAME, NAME, [1.1], n=10_000, seed=17, description="one-command smoke")))
