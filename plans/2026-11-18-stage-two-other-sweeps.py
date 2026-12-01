# Stage two of the other five 2026-11-18 paper sweeps, Bd and dB, as for the respiratory size sweep
# (2026-11-18-respiratory-size-sweep-stage-two.py): the same zoo with fresh seeds, and n per (graph, r) sized from
# the 2026-11-18 run of the same rule for a 95% relative half-width of 2% on fixation_prob and mean_fixation_time.
# Expect about 455 CPU h, mostly avian dB (157) and fish Bd (114).
from moran_graphs.hpc import load_report
from moran_graphs.plan import load_run, save_run, stage_two_run

SWEEPS = ["classical-31N", "asymmetric-lungs", "asymmetric-lungs-size-sweep", "avian-shape-sweep", "fish-shape-sweep"]
SEED_OFFSET = 100  # stage-two seed = pilot seed + 100

for sweep in SWEEPS:
    for name in (f"2026-11-18-{sweep}-dB", f"2026-11-18-{sweep}"):
        pilot = load_run(name)
        run = stage_two_run(pilot, load_report(name)["results"], f"{name}-stage-two", pilot["seed"] + SEED_OFFSET)
        print("run:", save_run(run))
