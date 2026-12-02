# Fig 4A at per-node precision: the three organs drawn in Fig 4A (N about 31), Bd and dB, with every start node held
# to the standard stage two holds every cell to (95% relative half-width of HALF_WIDTH_TARGET on fixation_prob and
# mean_fixation_time).
# Why: stage two sizes n for the whole graph, and runs cycle evenly over the start nodes, so a node's error is about
# sqrt(N) times the cell's: a 95% half-width of 6 to 12% on time, as large as the effect outside the fish gill.
# n comes from the size sweep's stage twos, which act as the pilot: stage_two_run's formula for every start node,
# the worst node sets n. About 65 M runs, 0.34 CPU h at the size sweep's speed for these cells.
import json
from pathlib import Path

import numpy as np

from moran_graphs.hpc import load_report
from moran_graphs.plan import HALF_WIDTH_TARGET, Z95, make_run, make_zoo, recipe
from moran_graphs.PopulationGraph import PopulationGraph

NAME = Path(__file__).stem
SEED = 10  # the dB run takes SEED + 1000, as in the other plans
PILOTS = {"Bd": "2026-11-25-respiratory-size-sweep-stage-two", "dB": "2026-11-25-respiratory-size-sweep-dB-stage-two"}

recipes = [
    recipe(PopulationGraph.mammalian_lung_graph, depth=4),
    recipe(PopulationGraph.fish_graph, n_rods=2, l_rod=3, lamellae=4),
    recipe(PopulationGraph.avian_graph, n_parabronchi=14, l_parabronchi=2),
]


def n_per_node(pilot):
    """[hash, r, n] for each recipe, from the pilot's per-start-node table (the same recipe gives the same hash)."""
    report = load_report(pilot)
    results = report["results"]
    hashes = [results.loc[(results["factory"] == line["factory"])
                          & (results["kwargs"].map(json.loads) == line["kwargs"]), "hash"].item() for line in recipes]
    nodes = report["nodes"][report["nodes"]["hash"].isin(hashes)]
    p = nodes["n_fixed"] / nodes["n"]
    cv = nodes["fixation_time_sd"] / nodes["mean_fixation_time"]
    runs_per_node = (Z95 / HALF_WIDTH_TARGET) ** 2 * np.maximum(1 - p, cv**2) / p
    by_cell = runs_per_node.groupby([nodes["hash"], nodes["r"]])
    n = np.ceil(by_cell.max() * by_cell.size() / 1000).astype(np.int64) * 1000
    return [[h, r, k] for (h, r), k in n.items()]


zoo = make_zoo(NAME, recipes, seed=SEED, description="the Fig 4A organs: mammalian lung, fish gill, avian lung, "
                                                     "N about 31")
runs = [
    make_run(NAME, NAME, [1.1], n=n_per_node(PILOTS["Bd"]), seed=SEED, engine="rust",
             description=f"every start node to the stage-two standard, n sized from {PILOTS['Bd']}"),
    make_run(f"{NAME}-dB", NAME, [1.1], n=n_per_node(PILOTS["dB"]), seed=SEED + 1000, update_rule="dB",
             engine="rust", description=f"dB twin: every start node to the stage-two standard, n sized from "
                                        f"{PILOTS['dB']}"),
]
