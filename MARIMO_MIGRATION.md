# Plan: batch scripts and marimo notebooks

Status: agreed 2026-11-01, not started. Do this after the pipeline work.
Delete this file when the migration is done.

## Why
- `.ipynb` hides state. `batch.ipynb` cells 18-21 call `load_report(BATCH)`, so they report
  whichever batch cell ran last.
- nbstripout keeps HEAD small, but `git diff` can no longer see a corrupted notebook.
- marimo notebooks are plain `.py`: clean diffs, no hidden state (cells form a dependency
  graph), and they run headless with `python notebook.py`.

## Target workflow
1. Library (`src/moran_graphs/`): reused, trusted code. Unchanged.
2. Batch definitions: one script per batch, `plans/<batch>.py`, which writes
   `plans/<batch>.json` next to it. It runs once; submitting stays the CLI
   (`python -m moran_graphs.hpc submit`).
3. Analysis: marimo notebooks. One generic `report.py`, plus one notebook per batch family
   for that batch's figures only.
4. Paper figures: `python -m moran_graphs.plots`, never a notebook.

Rule: a figure that shows up in two notebooks moves into `plots.py`.

## Steps
1. Add `marimo` to the dev dependencies in `pyproject.toml`, then `uv sync`.
2. `save_plan` (`plan.py:118`) raises if the file exists. Rewriting a plan that already
   has results on disk should be an explicit act (delete the JSON first).
3. Extract the batch cells of `batch.ipynb` into `plans/<batch>.py`, one per batch, keeping
   the markdown rationale as comments at the top:
   - cell 3  `2026-10-22-small-test-batch`
   - cell 4  `2026-10-08-classical-old-batch-31N-2`
   - cell 6  `2026-10-06-asymmetric-lungs` (cell 7, drawing the lungs, goes to the
     asymmetric-lungs notebook)
   - cell 10 `2026-10-07-asymmetric-lungs-size-sweep`
   - cell 12 `2026-10-14-respiratory-size-sweep-2`
   - cell 14 `2026-10-25-avian-shape-sweep`
   - cell 16 `2026-10-25-fish-shape-sweep`

   Check each script by regenerating its JSON into a temporary path and diffing it against
   the committed `plans/<batch>.json`. They must be identical.
4. Write `notebooks/report.py` (marimo): a batch dropdown over `plans/*.json`, then
   `print_batch`, `print_run_report`, verification checks, the rho-per-graph plot,
   chunk timing (from `batch.ipynb` cells 18-21), and `versus_random` with the
   animal / non-animal split (from `analysis.ipynb`).
5. Convert the per-batch notebooks with `marimo convert X.ipynb -o X.py`, then fix the
   variables redefined across cells and drop whatever `report.py` already covers:
   `asymmetric_lungs`, `avian_shapes`, `fish_shapes`, `numeric_results`,
   `numeric_solution_vs_simulation`.
6. Retire `batch.ipynb` and `analysis.ipynb` (root) once steps 3-4 cover them. Leave
   `try_*`, `numeric_solution_3` and `null_step_skipping` as they are (finished
   explorations); convert one only when it gets reopened.
7. Once no `.ipynb` is being edited, drop nbstripout from `pyproject.toml` and
   `.gitattributes`.

## Open questions
- Six plan JSONs have no surviving cell in `batch.ipynb` (`2026-10-05-lsf-smoke`,
  `2026-10-06-diverse-graphs-2`, `2026-10-08-classical-old-batch-31N`,
  `2026-10-12-respiratory-size-sweep`, `2026-10-12-small-test-batch`,
  `2026-10-14-star-1023-plain`). Recover them from git history, or let the JSON be the
  only record?
- marimo on WEXAC: `marimo edit --headless --port P` on an inode plus an SSH tunnel, the
  same as Jupyter today. Check this once before converting everything.
