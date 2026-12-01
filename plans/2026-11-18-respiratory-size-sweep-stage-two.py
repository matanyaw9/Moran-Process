# Stage two of the respiratory size sweep, Bd and dB: the same zoo with fresh seeds, and n per (graph, r) sized
# from the 2026-11-18 run of the same rule for a 95% relative half-width of 2% on fixation_prob and
# mean_fixation_time (plan.stage_two_run). At 100k runs per cell, 16 Bd and 31 dB cells had under 1000 fixed
# runs (as few as 86), so their mean fixation time was soft.
from moran_graphs.hpc import load_report
from moran_graphs.plan import load_run, save_run, stage_two_run

PILOTS = ["2026-11-18-respiratory-size-sweep-dB", "2026-11-18-respiratory-size-sweep"]
SEED_OFFSET = 100  # stage-two seed = pilot seed + 100; pilot seeds are 4 (Bd) and 1004 (dB)

for name in PILOTS:
    pilot = load_run(name)
    run = stage_two_run(pilot, load_report(name)["results"], f"{name}-stage-two", pilot["seed"] + SEED_OFFSET)
    print("run:", save_run(run))
