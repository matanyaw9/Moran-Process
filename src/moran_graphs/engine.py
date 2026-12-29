"""The engine contract: simulate(W, initial, r, seeds, update_rule, max_steps) -> per-run arrays.

Every engine in ENGINES has this signature and these outcome codes, so a run can name any of them.
Run k of a call uses seeds[k] alone: splitting the seeds over several calls gives identical runs.
"""

from functools import partial

import numpy as np
import scipy.sparse as sp

from moran_graphs import _engine

FIXED, EXTINCT, CENSORED = 1, 0, -1  # CENSORED: max_steps reached, never counted as extinct
HIST_BINS = 257  # 4 bins per doubling of steps + 1, enough for any uint64


def _checked(W, initial, r, seeds):
    """W as a float64 CSR without duplicate entries (copied only when it is not one already, since
    a worker calls this thousands of times per block), and the arrays as the engines need them."""
    W = sp.csr_array(W, dtype=np.float64)
    if not W.has_canonical_format:
        W = W.copy()
        W.sum_duplicates()
    n = W.shape[0]
    if W.shape != (n, n) or (W.data < 0).any():
        raise ValueError("W must be square with non-negative weights")
    initial = np.ascontiguousarray(initial)
    if initial.dtype != np.bool_ or initial.shape != (n,):
        raise ValueError("initial must be a bool array of length N")
    if initial.all() or not initial.any():
        raise ValueError("initial must contain at least one mutant and one wild type")
    seeds = np.ascontiguousarray(seeds)
    if seeds.dtype != np.uint64 or seeds.ndim != 1:
        raise ValueError("seeds must be a 1-D uint64 array")
    if r < 0:
        raise ValueError("r must be non-negative")
    return W, initial, seeds


DEME_MIGRATIONS = ("flux", "receive", "send")


def _deme_parameters(update_rule):
    """'deme:K=100,m=0.01,migration=flux' -> (100, 0.01, 'flux'). Every key is required, since the rule
    string is part of the results key."""
    fields = dict(item.split("=", 1) for item in update_rule.removeprefix("deme:").split(","))
    if fields.keys() != {"K", "m", "migration"}:
        raise ValueError(f"update_rule must be 'deme:K=..,m=..,migration=..', not {update_rule!r}")
    deme_size, m, migration = int(fields["K"]), float(fields["m"]), fields["migration"]
    if deme_size < 2 or not 0 < m <= 1 or migration not in DEME_MIGRATIONS:
        raise ValueError(f"deme rule needs K >= 2, 0 < m <= 1 and migration in {DEME_MIGRATIONS}: {update_rule!r}")
    return deme_size, m, migration


def migration_matrix(W, m, migration):
    """M[j, i]: the share of deme i's founders that come from deme j, with W[j, i] read as transport
    j -> i. Every column sums to 1; the diagonal is the share that stays home."""
    if W.diagonal().any():
        raise ValueError("W must have no self-loops: a deme's own share is the diagonal of M")
    if migration == "flux":
        M = m * W
    elif migration == "receive":
        in_weight = W.sum(axis=0)
        M = m * W @ sp.diags_array(1 / np.where(in_weight > 0, in_weight, 1))
    elif migration == "send":
        out_weight = W.sum(axis=1)
        M = m * sp.diags_array(1 / np.where(out_weight > 0, out_weight, 1)) @ W
    stay = 1 - M.sum(axis=0)
    if (stay < 0).any():
        raise ValueError(f"m = {m} gives some deme more than all its founders from others; lower m")
    return sp.csr_array(M + sp.diags_array(stay))


def simulate(W, initial, r, seeds, update_rule="Bd", max_steps=10**10, skip_null_steps=False):
    """Runs the Moran process once per seed, every run from `initial`, on the Rust engine.

    W[i, j] is the weight of edge i -> j (i can place offspring on j). initial[i] is True where node i
    starts as a mutant, with fitness r; the wild type has fitness 1. Returns per-run arrays: outcome
    (FIXED, EXTINCT, or CENSORED when max_steps is reached), steps (Moran steps, including those that
    change nothing) and n_changes (steps in which a node changed type).

    update_rule="Bd": reproducer i drawn by fitness, offspring onto j with probability
    W[i, j] / sum_k W[i, k]. update_rule="dB": dying node i drawn uniformly, parent j with
    probability f_j W[j, i] / sum_k f_k W[k, i] (raw weights, as in Allen et al. 2017).
    update_rule="link": edge j -> i (j replaces i) drawn with probability f_j W[j, i] over all edges
    (Lieberman et al. 2005); skip_null_steps=True only. update_rule="mixed:q", 0 < q < 1: each step is
    Bd with probability q, else dB; skip_null_steps=False only.
    update_rule="deme:K=..,m=..,migration=flux|receive|send": the deme model (RESEARCH_BACKGROUND.md
    section 4), one deme of K cells per node, M built from W by migration_matrix; steps are generations.

    skip_null_steps=True (Bd and link) draws the number of steps that change nothing instead of
    simulating them: the same distribution, but different numbers from the same seeds.
    """
    W, initial, seeds = _checked(W, initial, r, seeds)
    if update_rule.startswith("deme:"):
        if skip_null_steps:
            raise ValueError("deme rules have no null steps to skip")
        deme_size, m, migration = _deme_parameters(update_rule)
        M = migration_matrix(W, m, migration)
        outcome, steps, n_changes = _engine.simulate_demes(
            # M as CSR, row j = source deme j: the layout MigrationMatrix::from_csr reads
            M.indptr.astype(np.int32, copy=False), M.indices.astype(np.int32, copy=False), M.data,
            initial.astype(np.uint64), deme_size, float(r), seeds, int(max_steps),
        )
        return {"outcome": outcome, "steps": steps, "n_changes": n_changes}
    outcome, steps, n_changes = _engine.simulate(
        W.indptr.astype(np.int32, copy=False), W.indices.astype(np.int32, copy=False), W.data,
        initial, float(r), update_rule, skip_null_steps, seeds, int(max_steps),
    )
    return {"outcome": outcome, "steps": steps, "n_changes": n_changes}


def simulate_python(W, initial, r, seeds, update_rule="Bd", max_steps=10**10):
    """The same contract in plain Python, Bd only: slow, the reference for checking other engines on
    small graphs. Bd: a reproducer drawn by fitness places its offspring on a node drawn by its W row;
    a reproducer without out-edges of positive weight wastes the step."""
    W, initial, seeds = _checked(W, initial, r, seeds)
    if update_rule != "Bd":
        raise NotImplementedError("the Python engine implements Bd only")
    n = W.shape[0]
    outcome = np.empty(len(seeds), dtype=np.int8)
    steps = np.empty(len(seeds), dtype=np.uint64)
    n_changes = np.empty(len(seeds), dtype=np.uint64)
    for k, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        mutant = initial.copy()
        step = changes = 0
        while 0 < mutant.sum() < n and step < max_steps:
            step += 1
            fitness = np.where(mutant, r, 1.0)
            parent = rng.choice(n, p=fitness / fitness.sum())
            row = slice(W.indptr[parent], W.indptr[parent + 1])
            weights = W.data[row]
            if weights.sum() == 0:
                continue
            child = W.indices[row][rng.choice(len(weights), p=weights / weights.sum())]
            if mutant[child] != mutant[parent]:
                mutant[child] = mutant[parent]
                changes += 1
        outcome[k] = FIXED if mutant.all() else EXTINCT if not mutant.any() else CENSORED
        steps[k], n_changes[k] = step, changes
    return {"outcome": outcome, "steps": steps, "n_changes": n_changes}


ENGINES = {"rust": simulate, "rust-skip": partial(simulate, skip_null_steps=True), "python": simulate_python}


def steps_bin(steps):
    """Histogram bin of a step count: 4 bins per doubling, bin k starts at 2**(k/4) - 1."""
    return np.floor(4 * np.log2(np.asarray(steps, dtype=np.float64) + 1)).astype(np.int64)


def summarize_block(start_nodes, outcome, steps, n_changes):
    """Exact integer totals of a block's runs, as JSON-ready lists:
    rows: [start node, outcome, count, steps_sum, steps_sq_sum, changes_sum, changes_sq_sum]
    hist: [outcome, steps_bin, count] for every non-empty bin
    extremes: [outcome, steps_min, steps_max]
    Sums are exact integers, so they do not depend on the order blocks are added in, and merged totals are
    reproducible."""
    order = np.lexsort((outcome, start_nodes))
    nodes, codes, steps = np.asarray(start_nodes)[order], np.asarray(outcome)[order], np.asarray(steps)[order]
    # uint64 holds every sum when the block's total of squares stays below 2**64 (n_changes <= steps, so the
    # check covers both). Otherwise Python ints, which never overflow but take about 200 B per run: a 60 s
    # block of microsecond runs holds millions of runs, more than a worker's 1000 MB.
    exact = np.uint64 if len(steps) * int(steps.max()) ** 2 < 2**64 else object
    big_steps, big_changes = steps.astype(exact), np.asarray(n_changes)[order].astype(exact)
    first = np.flatnonzero(np.r_[True, (nodes[1:] != nodes[:-1]) | (codes[1:] != codes[:-1])])
    counts = np.diff(np.r_[first, len(nodes)])
    sums = [np.add.reduceat(x, first) for x in (big_steps, big_steps**2, big_changes, big_changes**2)]
    rows = [[int(nodes[i]), int(codes[i]), int(count), *(int(s) for s in group)]
            for i, count, *group in zip(first, counts, *sums)]
    hist, extremes = [], []
    for code in np.unique(codes):
        code_steps = steps[codes == code]
        bins = np.bincount(steps_bin(code_steps))
        hist += [[int(code), int(b), int(bins[b])] for b in np.flatnonzero(bins)]
        extremes.append([int(code), int(code_steps.min()), int(code_steps.max())])
    return {"rows": rows, "hist": hist, "extremes": extremes}
