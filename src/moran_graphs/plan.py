"""Definitions, builders and seed helpers for graph zoos and simulation runs."""

import inspect
import json
import os
import runpy
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from moran_graphs.PopulationGraph import PopulationGraph, graph_size
from moran_graphs.engine import ENGINES
from moran_graphs.properties import graph_from_W, properties, wl_hash

MAX_SEED_REDRAWS = 100
NOT_FACTORIES = {"sample_random_graphs"}  # a classmethod, but it returns a list
Z95 = 1.96
HALF_WIDTH_TARGET = 0.02  # 95% relative CI half-width that stage two sizes n for
STAGE_TWO_SEED_OFFSET = 100  # a stage two's seed is its pilot's + 100
# The engines each update rule runs on. "mixed" is written mixed:q: each step is Bd with probability q, else dB.
RULE_ENGINES = {"Bd": ("rust", "rust-skip", "python"), "dB": ("rust",), "link": ("rust-skip",), "mixed": ("rust",)}
DATA_ROOT = Path(os.environ.get("MORAN_GRAPHS_DATA", "/home/labs/pilpel/matanyaw/moran-graphs-data"))


def factories():
    return sorted(name for name, member in vars(PopulationGraph).items()
                   if isinstance(member, classmethod) and not name.startswith("_")
                   and name not in NOT_FACTORIES)


def _factory(name):
    if name not in factories():
        raise ValueError(f"unknown factory {name!r}, available: {', '.join(factories())}")
    return getattr(PopulationGraph, name)


def _seedable(fn):
    return "seed" in inspect.signature(fn).parameters


def zoo_dir(name):
    return DATA_ROOT / "zoos" / name


def run_dir(name):
    return DATA_ROOT / "runs" / name


def plan_dir(name):
    return DATA_ROOT / "plans" / name


def recipe(factory, count=1, up_to=False, random_matches=0, **kwargs):
    """One zoo line: `count` graphs from `factory(**kwargs)`, e.g. recipe(PopulationGraph.avian_graph,
    n_parabronchi=4, l_parabronchi=2). Stored by the factory's name, so a zoo.json can rebuild it.

    random_matches > 0 asks for that many random graphs with the same N and E. up_to makes count a
    maximum, for sizes with fewer distinct graphs.
    """
    name = factory.__name__ if callable(factory) else factory
    fn = _factory(name)
    inspect.signature(fn).bind(**kwargs)
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if random_matches and name == "random_graph":
        raise ValueError("random_matches on a random_graph recipe: raise its count instead")
    if count > 1 and not (_seedable(fn) and "seed" not in kwargs):
        raise ValueError(f"{name}({kwargs}) is deterministic, count={count} would repeat one graph")
    return {"factory": name, "count": int(count), "up_to": bool(up_to),
            "random_matches": int(random_matches), "kwargs": kwargs}


def _random_match_specs(recipes):
    """One up_to random_graph recipe per (N, E) that recipes with random_matches ask for. Recipes of
    the same size share one cloud of the largest random_matches, and random_graph recipes already in
    the zoo count toward it. They come after the given recipes, so they never change those graphs'
    seeds."""
    cloud = {}
    for line in recipes:
        if line["random_matches"]:
            if line["kwargs"].get("directed"):
                raise ValueError(f"{line['factory']}({line['kwargs']}) is directed, random_graph has no directed match")
            size = graph_size(line["factory"], **line["kwargs"])
            cloud[size] = max(cloud.get(size, 0), line["random_matches"])
    for line in recipes:
        size = (line["kwargs"].get("n_nodes"), line["kwargs"].get("n_edges"))
        if line["factory"] == "random_graph" and size in cloud:
            cloud[size] -= line["count"]
    return [recipe("random_graph", count=count, up_to=True, n_nodes=n, n_edges=e)
            for (n, e), count in cloud.items() if count > 0]


def make_zoo(name, recipes, seed, description=""):
    recipes = list(recipes)
    if not recipes or not all(isinstance(line, dict) and "factory" in line for line in recipes):
        raise TypeError("recipes must be a non-empty list of recipe(...) dicts")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an int, every random draw needs a recorded seed")
    return {"name": name, "description": description, "seed": int(seed),
            "recipes": recipes + _random_match_specs(recipes)}


def write_atomic(path, write):
    """Writes path through write(tmp), then renames tmp to path, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    write(tmp)
    os.replace(tmp, path)


def _save_frozen(path, value):
    """Writes a zoo.json or run.json. Saving the same again does nothing, so a plan can be launched again;
    a change raises: it needs a new name."""
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise FileExistsError(f"{path} is saved already and differs: a change needs a new name")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
    return path


def save_zoo(zoo):
    return _save_frozen(zoo_dir(zoo["name"]) / "zoo.json", zoo)


def load_zoo(name):
    zoo = json.loads((zoo_dir(name) / "zoo.json").read_text())
    for line in zoo["recipes"]:
        _factory(line["factory"])
    return zoo


def _draws_seeds(line):
    """A recipe whose graphs get drawn seeds: its factory takes one and the recipe fixes none."""
    return _seedable(_factory(line["factory"])) and "seed" not in line["kwargs"]


def attempt_seeds(zoo, recipe_idx, n_attempts=None):
    """The seeds of a recipe's first n_attempts attempts (default: its count), or [None] for a recipe
    that draws none: it has a single attempt. Attempt k always takes the k-th draw of the recipe's
    own stream, SeedSequence(zoo seed).spawn(n_recipes)[recipe_idx], whether earlier attempts were
    kept or not, so attempts can be built in any order, on any worker. Appending a recipe never
    changes earlier graphs."""
    line = zoo["recipes"][recipe_idx]
    if not _draws_seeds(line):
        return [None]
    rng = np.random.default_rng(np.random.SeedSequence(zoo["seed"]).spawn(len(zoo["recipes"]))[recipe_idx])
    # one draw per call: a single call for n numbers would give other seeds than the zoos built so far
    return [int(rng.integers(2**32)) for _ in range(n_attempts or line["count"])]


def build_candidate(zoo, recipe_idx, seed):
    """One attempt of a recipe, as a zoo stores it: W, node positions, hash, name, category, the
    kwargs it was built with (seed included) and its edge count."""
    line = zoo["recipes"][recipe_idx]
    kwargs = dict(line["kwargs"]) if seed is None else {**line["kwargs"], "seed": seed}
    graph = _factory(line["factory"])(**kwargs)
    W = graph.csr()
    return {"W": W, "positions": _positions(graph.graph), "hash": wl_hash(W), "name": graph.name,
            "category": graph.category, "kwargs": kwargs, "n_edges": graph.graph.number_of_edges()}


def select_graphs(zoo, candidates):
    """Deduplicates a zoo by hash, over candidates[i] = [(hash, name), ...]: recipe i's attempts so
    far, in order. Recipe by recipe, a graph whose hash is already kept is skipped. A seedable recipe
    then takes its next attempt and raises if it cannot find `count` distinct graphs in
    MAX_SEED_REDRAWS attempts in a row, unless it is up_to: then it stops. A deterministic recipe
    that collides is a duplicate line and is dropped. Graphs of a series (count > 1) are named
    random_n31_e40_i0, random_n31_e40_i1, ..., numbered across the whole zoo.

    Returns (kept, None), kept = [(recipe_idx, attempt, name)] in zoo order, or (None, (recipe_idx,
    n_attempts)) when a recipe runs out of attempts: every later recipe depends on what it keeps."""
    kept, seen, series_index = [], set(), Counter()
    for recipe_idx, line in enumerate(zoo["recipes"]):
        attempts, attempt, seedable = candidates[recipe_idx], 0, _draws_seeds(line)
        for n_drawn in range(line["count"]):
            for _ in range(MAX_SEED_REDRAWS if seedable else 1):
                if attempt == len(attempts):
                    # the draws still to make, plus as many again as have collided so far
                    return None, (recipe_idx, attempt + (line["count"] - n_drawn) + (attempt - n_drawn))
                graph_hash, name = attempts[attempt]
                attempt += 1
                if graph_hash not in seen:
                    seen.add(graph_hash)
                    if line["count"] > 1:
                        base, name = name, f"{name}_i{series_index[name]}"
                        series_index[base] += 1
                    kept.append((recipe_idx, attempt - 1, name))
                    break
            else:
                if line["up_to"]:
                    print(f"recipe[{recipe_idx}] {name}: drew {n_drawn} of {line['count']}, "
                          f"no new graph of this size after {MAX_SEED_REDRAWS} redraws", flush=True)
                    break
                if seedable:
                    raise ValueError(f"recipe[{recipe_idx}] {line['factory']}({line['kwargs']}): "
                                     f"only {n_drawn} of {line['count']} distinct graphs after "
                                     f"{MAX_SEED_REDRAWS} redraws, lower count")
                print(f"recipe[{recipe_idx}] {line['factory']}: duplicate graph dropped", flush=True)
    return kept, None


def build_zoo(zoo):
    """The zoo's graphs built here, one after another: build_candidate records plus recipe_idx and
    the graph's name in the zoo, in zoo order. hpc builds the same zoo with the attempts spread over
    workers: same seeds, same select_graphs."""
    seeds = [attempt_seeds(zoo, recipe_idx) for recipe_idx in range(len(zoo["recipes"]))]
    built = [[] for _ in zoo["recipes"]]
    while True:
        for recipe_idx, recipe_seeds in enumerate(seeds):
            built[recipe_idx] += [build_candidate(zoo, recipe_idx, seed) for seed in recipe_seeds[len(built[recipe_idx]):]]
        kept, more = select_graphs(zoo, [[(c["hash"], c["name"]) for c in attempts] for attempts in built])
        if kept is not None:
            return [{**built[recipe_idx][attempt], "recipe_idx": recipe_idx, "name": name}
                    for recipe_idx, attempt, name in kept]
        recipe_idx, n_attempts = more
        seeds[recipe_idx] = attempt_seeds(zoo, recipe_idx, n_attempts)


def _positions(G):
    """Node positions in the row order of csr(), which follows G.nodes(); NaN where a factory sets none."""
    return np.array([G.nodes[node].get("pos", (np.nan, np.nan)) for node in G.nodes()], dtype=np.float64)


def write_zoo_graphs(name, records):
    """Writes a zoo's graphs (records as build_zoo returns them): the CSR arrays and node positions
    of all graphs concatenated in four graphs/*.npy files (one file per graph would mean thousands of
    files and open memory maps), and graphs.parquet with each graph's offsets into them, written
    last: it means "built"."""
    zoo = load_zoo(name)
    matrices = [sp.csr_array(record["W"]) for record in records]
    n_nodes = np.array([W.shape[0] for W in matrices])
    n_entries = np.array([W.nnz for W in matrices])
    directory = zoo_dir(name) / "graphs"
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "indptr.npy", np.concatenate([W.indptr for W in matrices]))
    np.save(directory / "indices.npy", np.concatenate([W.indices for W in matrices]))
    np.save(directory / "data.npy", np.concatenate([W.data for W in matrices]).astype(np.float64))
    np.save(directory / "positions.npy", np.concatenate([record["positions"] for record in records]))
    graphs = pd.DataFrame({
        "graph_idx": np.arange(len(records)),
        "hash": [record["hash"] for record in records],
        "name": [record["name"] for record in records],
        "category": [record["category"] for record in records],
        "factory": [zoo["recipes"][record["recipe_idx"]]["factory"] for record in records],
        "recipe_idx": [record["recipe_idx"] for record in records],
        "kwargs": [json.dumps(record["kwargs"], sort_keys=True) for record in records],
        "n_nodes": n_nodes,
        "n_edges": [record["n_edges"] for record in records],
        # offsets into the concatenated arrays; each graph's indptr has n_nodes + 1 entries
        "node_start": np.cumsum(n_nodes) - n_nodes,
        "indptr_start": np.cumsum(n_nodes + 1) - (n_nodes + 1),
        "entry_start": np.cumsum(n_entries) - n_entries,
    })
    write_atomic(zoo_dir(name) / "graphs.parquet", lambda tmp: graphs.to_parquet(tmp, index=False))


@lru_cache(maxsize=None)
def _zoo_arrays(directory):
    """A zoo's concatenated arrays, memory-mapped once per process, and its offsets. Keyed by the
    directory, not the zoo name, so a changed DATA_ROOT never returns another zoo's arrays."""
    arrays = {key: np.load(Path(directory) / "graphs" / f"{key}.npy", mmap_mode="r")
              for key in ("indptr", "indices", "data", "positions")}
    table = pd.read_parquet(Path(directory) / "graphs.parquet",
                            columns=["n_nodes", "node_start", "indptr_start", "entry_start"])
    return arrays, {column: table[column].to_numpy() for column in table}


def read_graph(name, graph_idx):
    """W of one graph, reading only its part of the zoo's memory-mapped arrays."""
    arrays, offsets = _zoo_arrays(str(zoo_dir(name)))
    n, start = offsets["n_nodes"][graph_idx], offsets["indptr_start"][graph_idx]
    indptr = arrays["indptr"][start:start + n + 1]
    entries = slice(offsets["entry_start"][graph_idx], offsets["entry_start"][graph_idx] + indptr[-1])
    return sp.csr_array((arrays["data"][entries], arrays["indices"][entries], indptr), shape=(n, n))


def read_positions(name, graph_idx):
    """(N, 2) node positions of one graph in W's row order; NaN where the factory sets none."""
    arrays, offsets = _zoo_arrays(str(zoo_dir(name)))
    start = offsets["node_start"][graph_idx]
    return arrays["positions"][start:start + offsets["n_nodes"][graph_idx]]


def graph_properties(name, graph_idx):
    return properties(graph_from_W(read_graph(name, graph_idx)))


def write_zoo_properties(name, rows):
    """Writes properties.parquet from one row per graph ({"hash", <property>: value}), in graph order.
    Written after graphs.parquet: a zoo with properties is complete."""
    write_atomic(zoo_dir(name) / "properties.parquet", lambda tmp: pd.DataFrame(rows).to_parquet(tmp, index=False))


def compute_zoo_properties(name):
    """The properties of a built zoo, computed here one graph after another (hpc spreads them over workers)."""
    graphs = pd.read_parquet(zoo_dir(name) / "graphs.parquet")
    write_zoo_properties(name, [{"hash": row.hash, **graph_properties(name, row.graph_idx)} for row in graphs.itertuples()])


def make_run(name, zoo, r_values, n, seed, update_rule="Bd", engine="rust", max_steps=10**10,
             description="", stage_two=False):
    """stage_two makes this run a pilot: once it is done, the plan's dispatcher saves and runs its stage
    two (stage_two_run). True sizes the stage two for fixation_prob and the mean fixation time, "time"
    for the time alone (r = 1, where fixation_prob is exactly 1/N)."""
    if stage_two not in (False, True, "time"):
        raise ValueError(f"stage_two must be False, True or 'time', not {stage_two!r}")
    kind, colon, q = update_rule.partition(":")
    if kind not in RULE_ENGINES or bool(colon) != (kind == "mixed"):
        raise ValueError(f"unknown update_rule {update_rule!r}, available: Bd, dB, link, mixed:q")
    if kind == "mixed":
        if not 0 < float(q) < 1:
            raise ValueError("mixed:q needs 0 < q < 1 (q = 1 is Bd, q = 0 is dB)")
        update_rule = f"mixed:{float(q)}"  # one spelling per q, since results join on update_rule
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}, available: {', '.join(ENGINES)}")
    if engine not in RULE_ENGINES[kind]:
        raise ValueError(f"{kind} runs on the {' or '.join(RULE_ENGINES[kind])} engine only")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an int, every random draw needs a recorded seed")
    r_values = [float(r) for r in r_values]
    if not r_values or min(r_values) <= 0:
        raise ValueError("r_values must be non-empty and positive")
    if len(set(r_values)) < len(r_values):
        raise ValueError("repeated r values would be the same cells with the same seeds, not repeats")
    if not 1 <= max_steps < 2**64:
        raise ValueError("max_steps must be in [1, 2**64)")
    if isinstance(n, (int, np.integer)):
        if not 1 <= n < 2**32:
            raise ValueError("n must be in [1, 2**32)")
        n = int(n)
    else:
        n = [[str(h), float(r), int(k)] for h, r, k in n]
        if any(k < 1 or k >= 2**32 or r <= 0 for _, r, k in n):
            raise ValueError("stage-two cells need positive r and n in [1, 2**32)")
        if stage_two:
            raise ValueError("a pilot (stage_two set) has one n for every cell")
    return {"name": name, "description": description, "zoo": zoo, "r_values": r_values,
            "n": n, "update_rule": update_rule, "engine": engine, "seed": int(seed),
            "max_steps": int(max_steps), "stage_two": stage_two if stage_two == "time" else bool(stage_two)}


def save_run(run):
    return _save_frozen(run_dir(run["name"]) / "run.json", run)


def load_run(name):
    return json.loads((run_dir(name) / "run.json").read_text())


def stage_two_name(pilot_name):
    return f"{pilot_name}-stage-two"


def save_plan(path):
    """Runs a plan script, which defines `zoo` (make_zoo, or load_zoo for a saved one) and `runs`
    (make_run on that zoo), and saves them with <data>/plans/<script name>/plan.json: the runs in the
    order the plan's dispatcher serves them, and the script's path. Returns the plan."""
    script = runpy.run_path(str(path))
    if not {"zoo", "runs"} <= script.keys():
        raise ValueError(f"{path} must define `zoo` and `runs`")
    zoo, runs = script["zoo"], script["runs"]
    if any(run["zoo"] != zoo["name"] for run in runs):
        raise ValueError(f"every run of {path} must be on its zoo {zoo['name']}")
    # stage twos included: two runs with one seed on one zoo would draw the same random numbers
    seeds = [run["seed"] for run in runs] + [run["seed"] + STAGE_TWO_SEED_OFFSET for run in runs if run["stage_two"]]
    if len(set(seeds)) < len(seeds):
        raise ValueError(f"two runs of {path} share a seed (a stage two's is its pilot's + {STAGE_TWO_SEED_OFFSET})")
    save_zoo(zoo)
    for run in runs:
        save_run(run)
    plan = {"name": Path(path).stem, "script": str(Path(path).resolve()), "zoo": zoo["name"],
            "runs": [run["name"] for run in runs]}
    write_atomic(plan_dir(plan["name"]) / "plan.json", lambda tmp: tmp.write_text(json.dumps(plan, indent=2) + "\n"))
    return plan


def load_plan(name):
    return json.loads((plan_dir(name) / "plan.json").read_text())


def cell_seed(run_seed, graph_hash, r):
    """The seed of one (graph, r) cell of a run. It depends on nothing else, so adding graphs or r
    values to a run never changes another cell's runs."""
    hash_words = [int(graph_hash[i:i + 8], 16) for i in range(0, len(graph_hash), 8)]
    r_words = np.asarray([r], dtype=np.float64).view(np.uint32).tolist()
    return int(np.random.SeedSequence([int(run_seed), *hash_words, *r_words]).generate_state(1, np.uint64)[0])


def block_inputs(cell_seed, n_nodes, start, stop):
    """Seeds and start nodes of runs start .. stop - 1 of a cell. Run i has seed cell_seed + i (the
    engine expands it with splitmix64) and starts at order[i % N], order a permutation fixed by the
    cell seed, so every N consecutive runs start once at every node. Both depend only on i, so any
    split into blocks gives the same runs."""
    seeds = np.add(np.uint64(cell_seed), np.arange(start, stop, dtype=np.uint64), dtype=np.uint64)
    order = np.random.default_rng(cell_seed).permutation(n_nodes)
    start_nodes = order[np.arange(start, stop) % n_nodes]
    return seeds, start_nodes


def cells(run, graphs):
    """One row per (graph, r) of the run, largest N first: n rounded up to a multiple of N (every
    start node gets the same number of runs) and the cell seed."""
    graph_cells = graphs[["graph_idx", "hash", "n_nodes"]].merge(
        pd.DataFrame({"r": run["r_values"]}), how="cross")
    if isinstance(run["n"], int):
        graph_cells["n_runs"] = run["n"]
    else:
        table = pd.DataFrame(run["n"], columns=["hash", "r", "n_runs"])
        graph_cells = graph_cells.merge(table, on=["hash", "r"], how="left")
        if graph_cells["n_runs"].isna().any():
            raise ValueError(f"{graph_cells['n_runs'].isna().sum()} cells are missing from the stage-two table")
    graph_cells["n_runs"] = (-(-graph_cells["n_runs"].astype(np.int64) // graph_cells["n_nodes"]) *
                              graph_cells["n_nodes"])
    graph_cells = graph_cells.sort_values("n_nodes", ascending=False, kind="stable").reset_index(drop=True)
    graph_cells.insert(0, "cell_idx", np.arange(len(graph_cells)))
    graph_cells["seed"] = [cell_seed(run["seed"], h, r) for h, r in zip(graph_cells["hash"], graph_cells["r"])]
    return graph_cells


def stage_two_run(pilot_run, pilot_results, name, seed, target=HALF_WIDTH_TARGET,
                  random_target=HALF_WIDTH_TARGET):
    """The pilot's zoo again with a fresh seed, and n per (hash, r) sized from the pilot: a 95%
    relative CI half-width of at most `target` on both fixation_prob and mean_fixation_time, or on
    the time alone when the pilot's stage_two is "time" (`random_target` for random graphs). The
    pilot only sizes n; its runs are not pooled.

    pilot_results is the pilot's report results table. Normal approximation, with p the fixation
    probability and CV the coefficient of variation of the fixation time: half-width / p =
    1.96 sqrt((1 - p) / (n p)), and half-width / mean time = 1.96 CV / sqrt(n p), since the mean time
    is over the n p fixed runs only.
    """
    if seed == pilot_run["seed"]:
        raise ValueError("seed equals the pilot's: the runs would not be fresh")
    if (pilot_results["n_fixed"] == 0).any():
        raise ValueError("pilot cells with no fixation cannot size n: rerun the pilot with more repeats")
    p = pilot_results["fixation_prob"]
    cv = pilot_results["fixation_time_sd"] / pilot_results["mean_fixation_time"]
    eps = np.where(pilot_results["factory"] == "random_graph", random_target, target)
    time_only = pilot_run["stage_two"] == "time"
    need = cv ** 2 if time_only else np.maximum(1 - p, cv ** 2)
    n = np.ceil(((Z95 / eps) ** 2 * need / p) / 1000).astype(np.int64) * 1000
    table = [[h, float(r), int(k)] for h, r, k in zip(pilot_results["hash"], pilot_results["r"], n)]
    run = make_run(name, pilot_run["zoo"], pilot_run["r_values"], table, seed,
                   pilot_run["update_rule"], pilot_run["engine"], pilot_run["max_steps"],
                   f"stage two of {pilot_run['name']}: n per cell for a 95% relative half-width"
                   + (" of the mean fixation time" if time_only else ""))
    run["pilot"] = pilot_run["name"]  # plots compare the two
    return run

