
# A Newer Moran Process Project

This project is a rewrite of my Moran Process repo. It's a library where one can create population graphs, run moran simulaiton on them and get statistics about it.

In particular I am interested in population graphs that are shaped like Respiratory organs. Could it be that Respiratory Organs have evolved to supress / slow down the fixation of mutations in a population that lives inside them?

## History

This repo started as the Moran-Process project. In October 2026 the code was rewritten from scratch in a separate repo (`moran-graphs`) and merged back here with its full history.

- The old code is at tag `v1-archive`. To get a runnable copy next to this one: `git worktree add ../moran-v1 v1-archive`.
- Its results (raw simulations, ML models, GA runs, graph zoos) are in `/home/labs/pilpel/matanyaw/moran-v1-data`, outside the repo.
- `rust/exact/` is Hila Friedman's exact solver (moved from `src/moran_process/numeric/`; `git log --follow rust/exact` shows its history).

## Setup

```
uv sync          # on a compute node (`inode`): compiles the Rust engine in rust/engine/
source .venv/bin/activate
```

`from moran_graphs import PopulationGraph, simulate` gives the graph factories and the engine.
`notebooks/try_simulation.py` shows single runs and `notebooks/try_pop_graphs.py` draws every factory. Plan scripts
are in `plans/`. Commands below use the activated
`.venv` (or `.venv/bin/python`), not `uv run`: `uv run` may rebuild the Rust engine, and the login node kills that.

Finished runs are read in marimo notebooks (`notebooks/*.py`):
```
marimo edit notebooks --headless --host 0.0.0.0 --port 2718 --token-password '<choose one>'
```
then tunnel the port (`ssh -L 2718:<host>:2718 ...`) and open `http://localhost:2718`. `report.py` shows how one
run went (verification, speed, Monte Carlo precision); `size_sweep.py`, `asymmetric_lungs.py`, `avian_shapes.py`
and `fish_shapes.py` hold each family's science figures, with the runs to read listed in a `RUNS` cell. Batches from before
2026-11-16 are archived in `<data>/archive/` and read as runs named `archive/<batch>` until their reruns are checked.

## Running a batch on WEXAC (LSF)

The design (zoos, runs, dispatcher, seeds, files) is in [PIPELINE.md](PIPELINE.md). Data goes to
`$MORAN_GRAPHS_DATA` (default `/home/labs/pilpel/matanyaw/moran-graphs-data`), never into the repo.

1. **Write a plan script** in `plans/` that defines `zoo` (graph recipes and a seed) and `runs` on it (r values, n,
   seed, update rule, engine, and `stage_two=True` for a pilot): `recipe`, `make_zoo` and `make_run` from
   `moran_graphs.plan`. Copy one, e.g. `plans/2026-11-24-fish-factorial-sweep.py`. The script saves nothing itself.
2. **Run it, in one command:**
   ```
   python -m moran_graphs.hpc run plans/<plan>.py --workers K           # dispatcher job + array of K worker jobs
   python -m moran_graphs.hpc run plans/<plan>.py --workers K --local   # on an inode or your own computer, K processes
   ```
   This saves the zoo and the runs (frozen: a changed run needs a new name), builds the zoo if needed (graphs, then
   their properties), then simulates the runs one after another with the same workers, writing each run's report.
   A pilot is followed by its stage two (`<pilot>-stage-two`, n per cell from the pilot's report); once that is done,
   the pilot's `results.jsonl` is deleted and its report kept. Optional `--queue` (default `gsla-cpu`) and
   `--memory-mb` (per worker). The number of workers does not change any result.
3. **Optional, a zoo alone:** `python -m moran_graphs.hpc zoo plans/<plan>.py --workers K` builds the zoo without
   simulating anything, to look at its graphs first.
4. **Watch:** `python -m moran_graphs.hpc status <plan>`. **Recover:** if the dispatcher stopped, `run` the plan again:
   finished runs are skipped and the others go on from `results.jsonl`. `finalize <run>` rewrites a run's report (in a
   job or on an inode: a big run's finalize takes minutes and GBs).
5. **Read:** `<data>/runs/<run>/report/` holds `verification.txt` (read it first), `results.parquet` (one row per graph
   and r), `nodes.parquet` (per start node), `histograms.parquet` (fixation time histograms) and `blocks.parquet`
   (timing). `hpc.load_report("<run>")` loads them with `speed.json`; graph properties are in
   `<data>/zoos/<zoo>/properties.parquet`, by hash, and merged into `results.parquet`.

## Tests

```
pytest tests                   # on a compute node. Python: engine, zoos and runs, seeding, hashing
cd rust/engine && cargo test   # Rust engine: Moran formula, directed graphs, plain vs null-step skipping
```
