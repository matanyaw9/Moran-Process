# The update rules link and mixed:q on the zoo of 2026-12-02-respiratory-size-sweep, at its six r values, so every
# graph and r has Bd, dB, link and three mixes, hash for hash.
# Question: do the lungs' amplification and suppression survive a rule that mixes Bd and dB steps, and how do they
# move from q = 0.2 (mostly dB) through 0.5 to 0.8 (mostly Bd)? Under link every undirected graph has exactly the
# Moran fixation_prob (a check of the engine at every N), so link's signal is in fixation time and the directed graphs.
# - mixed:q: each step is Bd with probability q, else dB (delta-dB of Tkadlec et al. 2020, delta = 1 - q), on "rust".
#   link: edge j -> i drawn with probability f_j W[j, i] over all edges (Lieberman et al. 2005), on "rust-skip".
# - as in 2026-12-02: one run per (rule, r), since a run's results.jsonl at one r nearly filled finalize's memory;
#   r = 1.05 ... 2 each a pilot and its stage two for fixation_prob and time; r = 1 a pilot and a stage two for the
#   time alone (fixation_prob is exactly 1/N there): the 2026-12-02 Bd pilot at r = 1 prices it at 31x the pilot,
#   about 2,200 CPU h per rule, against 80x for both metrics.
# - launch order: the four rules at r = 1.1 first, then 1.2, 1.3, 2, 1.05 (slowest) and 1.
# Cost: about twice 2026-12-02 (Bd and dB) for r > 1, plus about 9,000 CPU h for the four r = 1 stage twos. The mixes
# have no null-step skipping and pay dB's O(in-degree) steps, so each should cost about what dB did; link skips null
# steps, but a hub's flip costs O(N log N) there (avian, fish, star).
from pathlib import Path

from moran_graphs.plan import load_zoo, make_run

NAME = Path(__file__).stem
ZOO = "2026-12-02-respiratory-size-sweep"
R_VALUES = [1.1, 1.2, 1.3, 2, 1.05, 1]
# (update rule, engine, seed base): the run at R_VALUES[i] takes seed base + i, its stage two base + 100 + i
RULES = [("link", "rust-skip", 2010), ("mixed:0.2", "rust", 3010), ("mixed:0.5", "rust", 4010),
         ("mixed:0.8", "rust", 5010)]

zoo = load_zoo(ZOO)
runs = [
    make_run(f"{NAME}-{rule.replace(':', '')}-r{r:g}", ZOO, [r], n=100_000, seed=seed + i, update_rule=rule,
             engine=engine, stage_two=True if r != 1 else "time",
             description=f"{rule} on the 2026-12-02 respiratory size sweep zoo, r = {r:g}, pilot")
    for i, r in enumerate(R_VALUES)
    for rule, engine, seed in RULES
]
