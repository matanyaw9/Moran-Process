# Simulation pipeline

The design of the batch pipeline on branch `pipeline`, agreed 2026-11-15. It replaces batch plans,
`make_chunks`, chunk claims and journals. Why: in the old pipeline chunk sizes came from an N^2 cost
model that was off by up to 196x, so a few chunks ran for hours on one core (fish sweep: 5.3 h for
19 min of work per worker), and chunk seeds depended on the worker count.

## Words

- **zoo**: a named, frozen population of graphs, built once from recipes.
- **run**: simulation settings applied to one zoo: r values, n, update rule, engine, seed.
- **cell**: one (graph, r) pair of a run. Its runs are numbered 0 .. n_runs - 1.
- **block**: a range of run numbers [start, stop) of one cell, about a minute of work.
- **task**: what the dispatcher hands out: a graph attempt or a graph's properties (while the zoo is
  being built), or a block.
- **dispatcher**: one process that hands out tasks and records results.
- **worker**: a process that asks the dispatcher for a task, does it, and sends back the result.

## Files

```
<data>/zoos/<zoo>/zoo.json            recipes + seed. Written once: any change is a new zoo
                  graphs.parquet      graph_idx, hash, name, category, factory, recipe_idx, kwargs, n_nodes, n_edges
                  graphs/*.npy        CSR arrays and node positions of all graphs, memory-mapped
                  properties.parquet  structural metrics by hash. Written last: the zoo is complete
                  building.json       while a dispatcher builds the zoo: which run (or `zoo` command)
                  candidates/         graph attempts while the zoo is being built, removed after
<data>/runs/<run>/run.json            zoo, r_values, n, update_rule, engine, seed, max_steps. Written once
                  dispatcher.json     ip, port, token of the live dispatcher
                  submissions.json    each launch: LSF job ids, the code's commit, uncommitted changes, engine build time
                  results.jsonl       one line per finished block, append-only: the record of the run
                  report/             results.parquet, nodes.parquet, histograms.parquet, blocks.parquet,
                                      verification.txt/.json, speed.json, written by finalize
                  logs/
```
`<data>` is `$MORAN_GRAPHS_DATA` (default `/home/labs/pilpel/matanyaw/moran-graphs-data`). A run
uses one zoo. Worker count, queue and memory are command-line options, not part of a run: they cannot
change any number.

## Seeds

- Cell seed: `SeedSequence([run seed, graph hash as 32-bit words, r as two 32-bit words])`, first
  uint64 of `generate_state`.
- Run i of a cell is seeded with `cell_seed + i` (mod 2^64). The engine expands every seed through
  splitmix64, so neighbouring integers give unrelated streams.
- Run i starts with one mutant at `order[i % N]`, where `order = default_rng(cell_seed).permutation(N)`.
  n is rounded up to a multiple of N, so every node starts the same number of runs (stratified over
  start nodes: same expectation as uniform random starts, never more variance).

So a run's result depends only on (run seed, graph, r, i) and the engine. Any split into blocks, any
worker count and any order give identical runs, and redoing a block gives the same sums.

## Engine contract

```python
simulate(W, initial, r, seeds, update_rule="Bd", max_steps=10**10)
#   W: scipy CSR, W[i, j] = weight of edge i -> j.   initial: bool[N], True = mutant (fitness r).
#   seeds: uint64[n]; run k uses seeds[k] alone.
# -> {"outcome": int8[n], "steps": uint64[n], "n_changes": uint64[n]}
#    outcome: FIXED = 1, EXTINCT = 0, CENSORED = -1 (max_steps reached; never counted as extinct)
```
Engines are entries of `engine.ENGINES`: `"rust"`, `"rust-skip"` (null-step skipping, Bd only: same
distribution, different use of random numbers, so different numbers from the same seeds) and
`"python"` (slow reference for tests). A run names one engine. Bd: reproducer by fitness, then a
neighbour by the W row. dB: dying node i uniform, then a parent j among in-neighbours with probability
f_j W[j, i] / sum_k f_k W[k, i] (raw weights, as in Allen et al. 2017); `"rust"` only. Out-degree 0:
a wasted step, not an error.

## Block results (exact)

A worker sums its block with `engine.summarize_block`, as JSON-ready lists:
`rows` = `[start node, outcome, count, steps_sum, steps_sq_sum, changes_sum, changes_sq_sum]`,
`hist` = `[outcome, steps_bin, count]` for non-empty bins of the 257-bin log histogram, and
`extremes` = `[outcome, steps_min, steps_max]`. All are integers (Python ints in JSON;
`steps_sq_sum` can exceed int64). Totals are sums, so they are identical whatever order blocks finish
in. Finalize computes means and SDs once from the totals. Mean fixation time is conditional on
fixation.

## Dispatcher

HTTP + JSON over TCP, standard library only. On WEXAC it is a 1-core gsla-cpu job; with `--local K`
it runs in the calling process with K worker subprocesses on 127.0.0.1. It writes
`dispatcher.json` (IP, port, random token) when it starts; workers connect by IP.

`POST /work` with `{"token", "worker", "result"}` (result is null on the first call) answers one of
`{"task": {...}}`, `{"wait": seconds}`, `{"stop": true}`. `GET /status?token=...` returns progress.
A task has a `kind`. A block carries graph_idx, n_nodes, r, start, stop, cell seed, update_rule,
engine, max_steps.

A run whose zoo is not complete builds it first, with the same workers:
1. Graph attempts, one task each, largest graphs first. Attempt k of recipe i always uses the k-th
   draw of recipe i's seed stream, whether earlier attempts are kept or not, so attempts can be built
   in any order. The worker leaves the graph in `candidates/` and sends back its hash.
2. Once every attempt is in, the dispatcher replays the dedup in recipe order (`plan.select_graphs`):
   a hash already kept is skipped, and a seedable recipe takes its next attempt. A recipe short of
   attempts gets more, and the replay runs again. The result is exactly `plan.build_zoo`'s, the
   serial build. Then it writes the zoo's files from the kept candidates.
3. Each graph's properties, one task each, handed out before any block (blocks may start while the
   last properties are still out): then properties.parquet. The report waits for it.

Workers wait while the graphs are being built. `building.json` stops a second dispatcher from
building the same zoo: a run whose zoo another run is building is refused until it is built.

Choosing the next block for a worker:
1. The worker's current cell, if it has runs not yet handed out (the graph is already loaded).
2. Else the unstarted cell with the largest N.
3. Else the started cell with the most measured work left (runs left x seconds per run).

Block size: a cell's first block is 1 run. Later blocks aim at 60 s from the cell's measured seconds
per run, and are at most 4x the cell's largest block so far. N only orders unstarted cells, so a wrong
estimate cannot create a tail.

Failures:
- A block not answered by its deadline (max(600 s, 10 x expected time)) goes back to the queue with
  the same [start, stop). A late duplicate answer is ignored: it would be identical anyway. A zoo
  task's length is not known in advance: its deadline is 600 s, doubled each time it goes out again.
- An error stops the dispatcher with that error: in the dispatcher (e.g. a recipe that cannot find
  `count` distinct graphs), or in a worker's task, whose worker sends the traceback back.
- `run` and `resume` refuse while the run's dispatcher job is pending, running or suspended.
- When nothing is left to hand out but blocks are in flight, up to 4 asking workers are told to wait
  (for re-issued blocks); the rest are told to stop.
- If the dispatcher dies, workers retry for 5 minutes and exit. `resume` starts a new dispatcher:
  it reads `results.jsonl` (dropping a half-written last line) and hands out every run not in it.
- With work left, no block out and no worker asking for 3 hours (or, with `--local`, once every
  worker has exited), the dispatcher gives up and leaves the rest to `resume`.
- When every cell is complete, the dispatcher kills the run's worker array (pending elements would
  find no one to ask), runs finalize and exits.

## Commands

```
python -m moran_graphs.hpc run <run> --workers K [--local] [--queue gsla-cpu] [--memory-mb M]
python -m moran_graphs.hpc zoo <zoo> --workers K [--local]     optional: build a zoo without a run
python -m moran_graphs.hpc status <run or zoo>
python -m moran_graphs.hpc resume <run> --workers K [--local]
python -m moran_graphs.hpc finalize <run>
```
`run` builds the zoo first when it is not complete. `zoo` is for looking at a zoo before running it.
Zoos and runs are defined in scripts under `plans/`:
```python
avian = [recipe(PopulationGraph.avian_graph, n_parabronchi=n, l_parabronchi=l) for n, l in shapes]
save_zoo(make_zoo("avian-shapes", avian, seed=5))
save_run(make_run("avian-shapes-pilot", zoo="avian-shapes", r_values=[1.1], n=10_000, seed=5))
```

## Later

Node roles (trachea, alveolus) from the factories.
