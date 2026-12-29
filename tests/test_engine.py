import itertools

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.stats import binom

from moran_graphs.engine import (CENSORED, ENGINES, EXTINCT, FIXED, migration_matrix, simulate, simulate_python,
                                 summarize_block)


def complete(n):
    return sp.csr_matrix(np.ones((n, n)) - np.eye(n))


def initial(n, node=0):
    value = np.zeros(n, dtype=bool)
    value[node] = True
    return value


def test_contract_shapes_dtypes_and_codes():
    result = simulate(complete(4), initial(4), 2.0, np.arange(12, dtype=np.uint64), max_steps=10_000)
    assert set(result) == {"outcome", "steps", "n_changes"}
    assert result["outcome"].dtype == np.int8
    assert result["steps"].dtype == np.uint64
    assert result["n_changes"].dtype == np.uint64
    assert set(result["outcome"]).issubset({EXTINCT, FIXED, CENSORED})


@pytest.mark.parametrize(
    "W, initial_value, r, seeds, match",
    [
        (np.ones((2, 3)), np.array([True, False]), 1.0, np.array([1], dtype=np.uint64), "W"),
        (sp.csr_matrix(np.ones((2, 2))), np.array([True]), 1.0, np.array([1], dtype=np.uint64), "initial"),
        (sp.csr_matrix(np.ones((2, 2))), np.array([1, 0], dtype=np.int8), 1.0, np.array([1], dtype=np.uint64), "initial"),
        (sp.csr_matrix(np.ones((2, 2))), initial(2), 1.0, np.array([1], dtype=np.int64), "seeds"),
        (sp.csr_matrix(np.ones((2, 2))), initial(2), -1.0, np.array([1], dtype=np.uint64), "r"),
    ],
)
def test_validation_errors(W, initial_value, r, seeds, match):
    with pytest.raises(ValueError, match=match):
        simulate(W, initial_value, r, seeds)


def test_negative_weights_and_update_rule_errors():
    W = sp.csr_matrix(([-1.0], ([0], [0])), shape=(1, 1))
    with pytest.raises(ValueError, match="W"):
        simulate(W, np.array([True, False]), 1.0, np.array([], dtype=np.uint64))
    for update_rule, skip in (("dB", True), ("mixed:0.5", True), ("link", False)):
        with pytest.raises(ValueError, match="skip_null_steps"):
            simulate(complete(2), initial(2), 1.0, np.array([1], dtype=np.uint64), update_rule, skip_null_steps=skip)
    for update_rule in ("bad", "mixed:1", "mixed:0", "mixed:x", "mixed"):
        with pytest.raises(ValueError, match="update_rule"):
            simulate(complete(2), initial(2), 1.0, np.array([1], dtype=np.uint64), update_rule=update_rule)


def test_link_and_mixed_run():
    seeds = np.arange(20, dtype=np.uint64)
    for update_rule, skip in (("link", True), ("mixed:0.3", False)):
        result = simulate(complete(5), initial(5), 1.5, seeds, update_rule, skip_null_steps=skip, max_steps=100_000)
        assert set(result["outcome"]).issubset({EXTINCT, FIXED})


@pytest.mark.parametrize("engine", ENGINES.values())
def test_split_invariance(engine):
    W = complete(6)
    seeds = np.arange(24, dtype=np.uint64) + 17
    whole = engine(W, initial(6), 1.7, seeds, max_steps=100_000)
    first = engine(W, initial(6), 1.7, seeds[:9], max_steps=100_000)
    second = engine(W, initial(6), 1.7, seeds[9:], max_steps=100_000)
    for key in whole:
        np.testing.assert_array_equal(whole[key], np.concatenate((first[key], second[key])))


@pytest.mark.parametrize("name", ["rust", "rust-skip", "python"])
def test_complete_graph_matches_moran_formula(name):
    repeats = 5_000 if name == "python" else 20_000
    result = ENGINES[name](complete(8), initial(8), 2.0, np.arange(repeats, dtype=np.uint64), max_steps=1_000_000)
    fixation_probability = np.mean(result["outcome"] == FIXED)
    expected = (1 - 1 / 2) / (1 - 2 ** -8)
    standard_error = np.sqrt(expected * (1 - expected) / repeats)
    assert abs(fixation_probability - expected) < 4 * standard_error


def test_summarize_block_exact_integer_totals():
    start_nodes = np.array([2, 1, 2, 1, 2], dtype=np.int64)
    outcome = np.array([FIXED, EXTINCT, FIXED, CENSORED, FIXED], dtype=np.int8)
    steps = np.array([2**32 + 1, 3, 2**32 + 3, 0, 2**32 + 1], dtype=np.uint64)
    changes = np.array([5, 1, 7, 0, 5], dtype=np.uint64)
    result = summarize_block(start_nodes, outcome, steps, changes)
    assert result["rows"] == [
        [1, CENSORED, 1, 0, 0, 0, 0],
        [1, EXTINCT, 1, 3, 9, 1, 1],
        [2, FIXED, 3, 3 * (2**32 + 1) + 2, (2**32 + 1) ** 2 + (2**32 + 3) ** 2 + (2**32 + 1) ** 2, 17, 99],
    ]
    assert [FIXED, 2**32 + 1, 2**32 + 3] in result["extremes"]
    fixed_hist = [[b, count] for code, b, count in result["hist"] if code == FIXED]
    assert fixed_hist == [[128, 3]]  # floor(4 log2(2**32 + 2)) = 128 for all three


# 2**20: squares summed in uint64; 2**40: 500 squares can pass 2**64, so summed as Python ints
@pytest.mark.parametrize("max_steps", [2**20, 2**40])
def test_summarize_block_matches_brute_force_on_random_runs(max_steps):
    rng = np.random.default_rng(0)
    start_nodes = rng.integers(0, 7, size=500)
    outcome = rng.choice([FIXED, EXTINCT, CENSORED], size=500).astype(np.int8)
    steps = rng.integers(0, max_steps, size=500, dtype=np.uint64)
    changes = rng.integers(0, 1000, size=500, dtype=np.uint64)
    result = summarize_block(start_nodes, outcome, steps, changes)
    for node, code, count, steps_sum, steps_sq, changes_sum, changes_sq in result["rows"]:
        mask = (start_nodes == node) & (outcome == code)
        s, c = [int(x) for x in steps[mask]], [int(x) for x in changes[mask]]
        assert (count, steps_sum, steps_sq, changes_sum, changes_sq) == (
            len(s), sum(s), sum(x * x for x in s), sum(c), sum(x * x for x in c))
    assert sum(row[2] for row in result["rows"]) == 500
    assert sum(count for _, _, count in result["hist"]) == 500


# Undirected star whose leaf -> hub edges weigh 0: a mutant hub always fixes, a mutant leaf never
# spreads; a reproducing leaf wastes its step (no out-edge of positive weight) in every engine.
@pytest.mark.parametrize("engine", ENGINES.values())
def test_zero_weight_rows_waste_the_step(engine):
    W = sp.csr_array(([1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
                      ([0, 0, 0, 0, 1, 2, 3, 4], [1, 2, 3, 4, 0, 0, 0, 0])), shape=(5, 5))
    seeds = np.arange(50, dtype=np.uint64)
    assert (engine(W, initial(5, 0), 3.0, seeds, max_steps=100_000)["outcome"] == FIXED).all()
    assert (engine(W, initial(5, 1), 3.0, seeds, max_steps=100_000)["outcome"] == EXTINCT).all()


# W[j, i] is transport j -> i, with in-weights (3, 1, 1) and out-weights (2, 1, 2). Hand-computed M for m = 0.1.
DEME_W = sp.csr_array(np.array([[0, 1, 1], [1, 0, 0], [2, 0, 0.]]))


@pytest.mark.parametrize("migration, want", [
    ("flux", [[0.7, 0.1, 0.1], [0.1, 0.9, 0], [0.2, 0, 0.9]]),
    ("receive", [[0.9, 0.1, 0.1], [0.1 / 3, 0.9, 0], [0.2 / 3, 0, 0.9]]),
    ("send", [[0.8, 0.05, 0.05], [0.1, 0.95, 0], [0.1, 0, 0.95]]),
])
def test_migration_matrix(migration, want):
    M = migration_matrix(DEME_W, 0.1, migration)
    np.testing.assert_allclose(M.toarray(), want, atol=1e-15)
    np.testing.assert_allclose(M.sum(axis=0), 1, atol=1e-15)


def test_migration_matrix_errors():
    with pytest.raises(ValueError, match="lower m"):
        migration_matrix(DEME_W, 0.5, "flux")  # deme 0 would receive 1.5 of its founders
    with pytest.raises(ValueError, match="self-loops"):
        migration_matrix(sp.csr_array(np.ones((2, 2))), 0.1, "flux")


@pytest.mark.parametrize("update_rule", [
    "deme:K=10,m=0.1", "deme:K=10,m=0.1,migration=flux,x=1", "deme:K=1,m=0.1,migration=flux",
    "deme:K=10,m=0,migration=flux", "deme:K=10,m=1.5,migration=flux", "deme:K=10,m=0.1,migration=sideways",
])
def test_deme_rule_errors(update_rule):
    with pytest.raises(ValueError, match="update_rule|deme rule"):
        simulate(DEME_W, initial(3), 1.0, np.arange(1, dtype=np.uint64), update_rule)


def test_deme_rule_has_no_null_steps():
    with pytest.raises(ValueError, match="null steps"):
        simulate(DEME_W, initial(3), 1.0, np.arange(1, dtype=np.uint64), "deme:K=10,m=0.1,migration=flux",
                 skip_null_steps=True)


def exact_deme_chain(M, deme_size, r):
    """Every non-absorbed state of the deme model (mutant count per deme), with its exact fixation probability
    and mean fixation time (conditional on fixation), from the absorbing chain over all (K + 1)^D states.
    A generation: grow, mix through M's columns, then an independent Binomial(K, mixed share) per deme."""
    states = np.array(list(itertools.product(range(deme_size + 1), repeat=M.shape[0])))
    grown = r * states / (r * states + deme_size - states)
    mixed = grown @ M  # mixed[s, i] = sum_j grown[s, j] M[j, i]
    P = binom.pmf(states[None, :, :], deme_size, mixed[:, None, :]).prod(axis=2)  # P[from, to]
    fixed = (states == deme_size).all(axis=1)
    transient = ~fixed & (states > 0).any(axis=1)
    I_minus_P = np.eye(transient.sum()) - P[np.ix_(transient, transient)]
    fixation_prob = np.linalg.solve(I_minus_P, P[np.ix_(transient, fixed)].sum(axis=1))
    v = np.linalg.solve(I_minus_P, fixation_prob)  # v = fixation_prob * mean_fixation_time
    return states[transient], fixation_prob, v / fixation_prob


# The whole Python path (rule string, migration_matrix, the CSR handoff, the Rust engine) against the exact
# chain on a directed, unbalanced graph, from one mutant cell in each deme: fixation_prob and mean fixation
# time (conditional on fixation), each within 5 SE.
@pytest.mark.parametrize("r, migration", [(1.0, "flux"), (1.5, "flux"), (1.5, "receive"), (0.8, "send")])
def test_deme_model_matches_exact_chain(r, migration):
    W = sp.csr_array(np.array([[0, 2, 0], [0, 0, 1], [1, 1, 0.]]))
    deme_size, m, repeats = 4, 0.2, 40_000
    states, fixation_prob, mean_fixation_time = exact_deme_chain(migration_matrix(W, m, migration).toarray(),
                                                                 deme_size, r)
    for start in range(3):
        k = np.flatnonzero((states == np.eye(3, dtype=int)[start]).all(axis=1))[0]
        result = simulate(W, initial(3, start), r, np.arange(repeats, dtype=np.uint64),
                          f"deme:K={deme_size},m={m},migration={migration}")
        assert (result["outcome"] != CENSORED).all()
        fixed = result["outcome"] == FIXED
        se = np.sqrt(fixation_prob[k] * (1 - fixation_prob[k]) / repeats)
        assert abs(fixed.mean() - fixation_prob[k]) < 5 * se, (start, fixed.mean(), fixation_prob[k])
        times = result["steps"][fixed].astype(np.float64)
        time_se = times.std(ddof=1) / np.sqrt(len(times))
        assert abs(times.mean() - mean_fixation_time[k]) < 5 * time_se, (start, times.mean(), mean_fixation_time[k])
