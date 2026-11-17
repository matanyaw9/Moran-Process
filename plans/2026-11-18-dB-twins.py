# A dB twin of each 2026-11-18 Bd paper sweep: the same zoo (so the same graphs, hash for hash, built once),
# r values, n, engine and max_steps, read from the Bd run's run.json so the two cannot drift apart. Each twin
# has its own seed, so a Bd vs dB comparison is between independent samples.
# Run the six Bd plans first: they save the zoos and Bd runs this reads (saving does not launch anything).
# dB costs O(in-degree) per step where Bd costs O(1) on unweighted graphs, so the dense graphs (complete,
# the avian air sacs, the star's hub) take longer than the Bd estimates in the Bd plans.
from moran_graphs.plan import load_run, make_run, run_dir, save_run

BD_RUNS = [
    "2026-11-18-classical-31N",
    "2026-11-18-asymmetric-lungs",
    "2026-11-18-asymmetric-lungs-size-sweep",
    "2026-11-18-respiratory-size-sweep",
    "2026-11-18-avian-shape-sweep",
    "2026-11-18-fish-shape-sweep",
]
SEED_OFFSET = 1000  # twin seed = Bd seed + 1000; the Bd seeds are 1 to 6

missing = [name for name in BD_RUNS if not (run_dir(name) / "run.json").exists()]
if missing:
    raise SystemExit(f"run these Bd plans first, their runs are not saved: {', '.join(missing)}")

for name in BD_RUNS:
    bd = load_run(name)
    twin = make_run(f"{name}-dB", bd["zoo"], bd["r_values"], bd["n"], bd["seed"] + SEED_OFFSET, update_rule="dB",
                    engine=bd["engine"], max_steps=bd["max_steps"],
                    description=f"dB twin of {name}: same zoo, r values and n, its own seed")
    print("run:", save_run(twin))
