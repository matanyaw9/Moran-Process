# Stage two of 2026-10-14-respiratory-size-sweep-2: the pilot's graphs (same specs and zoo_seed) with a new batch_seed, and n
# per (graph, r) cell for a 95% relative CI half-width of 2% on fixation_prob and
# mean_fixation_time, n = (1.96 / target)^2 max(1 - p, CV^2) / p from the pilot. Only this
# batch is analysed: the pilot only sizes n, its runs are not pooled.
from pathlib import Path

from moran_graphs.hpc import batch_path, load_report
from moran_graphs.plan import describe, load_plan, save_plan, stage_two_plan

BATCH = Path(__file__).stem
PILOT = "2026-10-14-respiratory-size-sweep-2"

pilot_plan = load_plan(batch_path(PILOT) / "plan.json")
plan = stage_two_plan(pilot_plan, load_report(PILOT)["results"], batch_name=BATCH,
                      batch_seed=pilot_plan["batch_seed"] + 1, target=0.02, random_target=0.02)
describe(plan)
path = save_plan(plan, Path(__file__).with_suffix(".json"))
print(f"check with:  uv run python -m moran_graphs.hpc submit {path} --dry-run")
print(f"submit with: uv run python -m moran_graphs.hpc submit {path}")
print(f"watch with:  watch -n 10 uv run python -m moran_graphs.hpc status {BATCH}")
