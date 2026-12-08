# Simulation pipeline

The design of the batch pipeline on branch `pipeline`, agreed 2026-11-15. It replaces batch plans,
`make_chunks`, chunk claims and journals. Why: in the old pipeline chunk sizes came from an N^2 cost
model that was off by up to 196x, so a few chunks ran for hours on one core (fish sweep: 5.3 h for
19 min of work per worker), and chunk seeds depended on the worker count.

## Words

- **zoo**: a named, frozen population of graphs, built once from recipes.
- **run**: simulation settings applied to one zoo: r values, n, update rule, engine, seed.
- **plan**: a script in `plans/` that defines one zoo and the runs on it, launched with one command.
- **pilot**, **stage two**: a run made with `stage_two=True` is a pilot. Once it is done, the plan's
  dispatcher saves and serves `<pilot>-stage-two`: the same zoo, seed = pilot seed + 100, and n per
  cell for a 95% relative CI half-width of 2% (`plan.stage_two_run`). The two are not pooled.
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
                  building.json       while a dispatcher builds the zoo: which plan
                  candidates/         graph attempts while the zoo is being built, removed after
<data>/runs/<run>/run.json            zoo, r_values, n, update_rule, engine, seed, max_steps, stage_two
                                      (a stage two also names its pilot). Written once
                  submissions.json    each time a dispatcher started on the run: its plan's launch (LSF job ids,
                                      the code's commit, uncommitted changes, engine build time), time = that start
                  results.jsonl       one line per finished block, append-only: the record of the run. A pilot's
                                      is deleted once its stage two is done; its report stays
                  report/             results.parquet, nodes.parquet, histograms.parquet, blocks.parquet,
                                      speed.json, verification.txt/.json (last), written by finalize
<data>/plans/<plan>/plan.json         the zoo, the runs in order, the script's path. Rewritten at each launch
                    dispatcher.json   ip, port, token of the live dispatcher
                    submissions.json  each launch
                    logs/
```
`<data>` is `$MORAN_GRAPHS_DATA` (default `/home/labs/pilpel/matanyaw/moran-graphs-data`). A run
uses one zoo. Worker count, queue and memory are command-line options, not part of a plan: they cannot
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
Engines are entries of `engine.ENGINES`: `"rust"`, `"rust-skip"` (null-step skipping, Bd and link: same
distribution, different use of random numbers, so different numbers from the same seeds) and
`"python"` (slow reference for tests, Bd only). A run names one engine. Bd: reproducer by fitness, then a
neighbour by the W row. dB: dying node i uniform, then a parent j among in-neighbours with probability
f_j W[j, i] / sum_k f_k W[k, i] (raw weights, as in Allen et al. 2017); `"rust"` only. link: edge j -> i
(j replaces i) with probability f_j W[j, i] over all edges (Lieberman et al. 2005), which gives the Moran
fixation probability on every undirected graph; `"rust-skip"` only. mixed:q: each step Bd with
probability q, else dB (Tkadlec et al. 2020's delta-dB, delta = 1 - q); `"rust"` only, and `make_run`
writes q as `float(q)` so each q has one spelling. Out-degree 0: a wasted step under Bd, not an error.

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

A plan's dispatcher serves its runs one after another, in the plan's order, each pilot followed by its
stage two (saved once the pilot's report exists). It finalizes each run before the next; the workers
wait meanwhile (2 min for a 900 MB results.jsonl) and carry on with the next run. Runs already done
(verification not FAIL) are skipped, so launching a plan again goes on where it stopped.

A plan whose zoo is not complete builds it first, with the same workers:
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
building the same zoo: a plan whose zoo another plan is building is refused until it is built.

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
- `run` refuses while the plan's dispatcher job is pending, running or suspended.
- Task ids are random, so a late answer to a task of an earlier run of the plan matches nothing.
- When nothing is left to hand out but blocks are in flight, all asking workers are told to wait if
  another run follows; in the plan's last run up to 4 wait (for re-issued blocks) and the rest stop.
- If the dispatcher dies, workers retry for 10 minutes and exit. `run` on the plan starts a new
  dispatcher: it reads each unfinished run's `results.jsonl` (dropping a half-written last line) and
  hands out every run not in it.
- With work left, no block out and no worker asking for 3 hours (or, with `--local`, once every
  worker has exited), the dispatcher gives up and leaves the rest to the next `run` of the plan.
- A run whose report FAILs verification stops the plan. When every run is done, the dispatcher
  kills the plan's worker array (pending elements would find no one to ask) and exits.

## Commands

```
python -m moran_graphs.hpc run plans/<plan>.py --workers K [--local] [--queue gsla-cpu] [--memory-mb M]
python -m moran_graphs.hpc zoo plans/<plan>.py --workers K [--local]    optional: build the zoo alone
python -m moran_graphs.hpc status <plan>
python -m moran_graphs.hpc finalize <run>
```
`run` saves the plan's zoo and runs (an unchanged one saved again is no change; a changed one is
refused: it needs a new name), builds the zoo if it is not complete, then serves the runs. On a plan
that stopped, it goes on. `zoo` is for looking at a zoo before running it. A plan script defines `zoo`
and `runs` and saves nothing itself:
```python
avian = [recipe(PopulationGraph.avian_graph, n_parabronchi=n, l_parabronchi=l) for n, l in shapes]
zoo = make_zoo("avian-shapes", avian, seed=5)
runs = [make_run("avian-shapes", zoo="avian-shapes", r_values=[1.1], n=10_000, seed=5, stage_two=True)]
```
Two runs of a plan may not share a seed (stage twos included).

## Later

Node roles (trachea, alveolus) from the factories.
