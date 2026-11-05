# Plan: batch scripts and marimo notebooks

Status: agreed 2026-11-01, revised 2026-11-05 (after master's two-stage batches), in progress.
Delete this file when the migration is done.

## Why
- `.ipynb` hides state. `batch.ipynb`'s read cells call `load_report(BATCH)`, so they report
  whichever batch cell ran last; its stage-two cell is edited in place for every pilot.
- nbstripout keeps HEAD small, but `git diff` can no longer see a corrupted notebook.
- marimo notebooks are plain `.py`: clean diffs, no hidden state (cells form a dependency
  graph), and they run headless with `python notebook.py`.

## Target workflow
1. Library (`src/moran_graphs/`): reused, trusted code.
2. Batch definitions: one script per batch, `plans/<batch>.py`, which writes
   `plans/<batch>.json` next to it. It runs once; submitting stays the CLI
   (`python -m moran_graphs.hpc submit`).
3. Analysis: marimo notebooks. `report.py` says how one batch went; one notebook per batch
   family holds that family's science figures.
4. Paper figures: `python -m moran_graphs.plots`, never a notebook.

Rule: a figure that shows up in two notebooks moves into `plots.py`.

## Working rules
- Work on branch `marimo` in the `moran-marimo` worktree. `batch.ipynb` and
  `analysis.ipynb` on master are frozen until the merge back; a new batch before then is
  a `plans/<batch>.py` on this branch.
- Merge back into master only while `bjobs` is empty (CLAUDE.md: never change `src/` under
  a running batch). Merge master into `marimo` first if it moved.
- One commit per step below.

## Steps
1. Add `marimo` to the dev dependencies in `pyproject.toml`, then `uv sync`.
2. `save_plan` (`plan.py`) raises `FileExistsError` if the file exists. Rewriting a plan is
   an explicit act (delete the JSON first). `submit` already checks before its own call.
3. Plan scripts. Each takes the batch name from `Path(__file__).stem`, saves to
   `Path(__file__).with_suffix(".json")`, prints the check / submit / watch commands, and
   stands alone (no imports between scripts, near-duplicates stay full copies). The
   markdown rationale from `batch.ipynb` goes at the top as comments.
   - cell 3  `2026-10-22-small-test-batch`
   - cell 4  `2026-10-08-classical-old-batch-31N-2`
   - cell 6  `2026-10-06-asymmetric-lungs` (cell 7, drawing the lungs, goes to
     `asymmetric_lungs.py`)
   - cell 10 `2026-10-07-asymmetric-lungs-size-sweep`
   - cell 12 `2026-10-14-respiratory-size-sweep-2`
   - cell 14 `2026-10-25-avian-shape-sweep`
   - cell 16 `2026-10-25-fish-shape-sweep`
   - cell 18 `2026-11-02-precision-test` (pilot)
   - cells 19, 20 (stage two): `2026-11-02-precision-test-stage2` and
     `2026-10-14-respiratory-size-sweep-2-stage2`, each loading its pilot's plan and report
     and calling `stage_two_plan`.

   Check each script by running a copy in the scratchpad (its JSON lands next to the copy)
   and diffing against the committed `plans/<batch>.json`. They must be identical.
4. `notebooks/report.py`: how one batch went. A dropdown of finalized batches in the data
   directory (not `plans/*.json`), then `print_batch`, `print_run_report`, verification
   checks, speed and chunk timing, `precision`, `pilot_agreement` (stage-two batches),
   `random_noise_share`, and the per-graph fixation_prob errorbar (small batches only).
5. Family notebooks, each starting with a `BATCHES` list whose unwanted entries are
   commented out:
   - `size_sweep.py` (new): respiratory size sweeps; the science sections of
     `analysis.ipynb` (`time_violins`, `versus_random` animal / non-animal, property grids,
     hover scatter, ad hoc).
   - `asymmetric_lungs.py`, `avian_shapes.py`, `fish_shapes.py`: from their `.ipynb`
     (`marimo convert`, then fix variables redefined across cells and drop what
     `report.py` covers).
6. Delete `batch.ipynb`, `analysis.ipynb` and the three converted `.ipynb`. Update
   CLAUDE.md and the README where they name them.

## Decided
- The six plan JSONs with no surviving cell (`2026-10-05-lsf-smoke`,
  `2026-10-06-diverse-graphs-2`, `2026-10-08-classical-old-batch-31N`,
  `2026-10-12-respiratory-size-sweep`, `2026-10-12-small-test-batch`,
  `2026-10-14-star-1023-plain`) stay JSON-only: tests or superseded, and the JSON is a full
  recipe. Every batch from now on has a script.
- Stage-two plans are per-batch scripts for now (maybe a CLI later).

## Out of scope
- `numeric_results` and `numeric_solution_vs_simulation`: the exact-solver session writes
  its own marimo notebook.
- `try_*`, `numeric_solution_3`, `null_step_skipping`: finished explorations; convert one
  only when it gets reopened.
- Dropping nbstripout: after the exact-solver session, once no `.ipynb` is edited.

## Open
- Viewing marimo on WEXAC (login node for now; inode plus tunnel or VS Code later).
