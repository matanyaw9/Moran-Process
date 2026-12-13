"""Running plans: a dispatcher hands out tasks to workers, here or on WEXAC LSF. The tasks are a
zoo's graph attempts and graph properties (when the zoo is not built yet), then blocks of runs, one
run of the plan after another.

    python -m moran_graphs.hpc run plans/<plan>.py --workers K [--local]   build the zoo if needed, then
                                        simulate each run (and its stage two), with a report for each
    python -m moran_graphs.hpc zoo plans/<plan>.py --workers K [--local]   only build the zoo, to look at it first
    python -m moran_graphs.hpc status <plan>
    python -m moran_graphs.hpc finalize <run>                              rewrite a run's report from results.jsonl

`run` on a plan that stopped goes on from where it stopped. On WEXAC the dispatcher is a 1-core job
and the workers an array that starts after it. With --local the dispatcher runs in this process and
the workers are subprocesses. See PIPELINE.md.
"""

import argparse
import bisect
import json
import math
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import scipy.sparse as sp

from moran_graphs.PopulationGraph import graph_size
from moran_graphs import _engine
from moran_graphs.engine import CENSORED, ENGINES, EXTINCT, FIXED, HIST_BINS, summarize_block
from moran_graphs.plan import (STAGE_TWO_SEED_OFFSET, attempt_seeds, block_inputs, build_candidate, cells,
                               graph_properties, load_plan, load_run, load_zoo, plan_dir, read_graph, run_dir,
                               save_plan, save_run, select_graphs, stage_two_name, stage_two_run, write_atomic,
                               write_zoo_graphs, write_zoo_properties, zoo_dir)

BLOCK_SECONDS = 60  # target block length: bounds the run's tail and the work lost when a worker dies
MIN_DEADLINE = 600  # an unanswered block goes out again after this, or after 10x its expected time
RESERVE_WORKERS = 4  # idle workers kept waiting while tasks are out, in case one goes out again
WAIT_SECONDS = 10  # how long a waiting worker sleeps before asking again
IDLE_LIMIT = 3 * 3600  # no block out and no worker asking for this long: the dispatcher gives up
WORKER_MEMORY_MB = 1000
BLOCK_COLUMNS = ("cell_idx", "start", "stop", "worker", "host", "seconds", "received")  # blocks.parquet
JOB_MEMORY_MB = 16000  # the dispatcher: the zoo's files and the report (finalize: 6.3 GB on a 0.7 GB results.jsonl)


def _write_json(path, value):
    write_atomic(path, lambda tmp: tmp.write_text(json.dumps(value, indent=2) + "\n"))


def _write_parquet(df, path):
    write_atomic(path, lambda tmp: df.to_parquet(tmp, index=False))


def _log(message):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def _bsub(directory, job_name, args, queue, memory_mb, array=None, wait=None):
    """Submits `python -m moran_graphs.hpc <args>` with its script piped on stdin (a command string
    would be re-evaluated by the shell), logging to directory/logs. Returns the job id."""
    name = f"{job_name}[1-{array}]" if array else job_name
    lines = ["#!/bin/bash", f"#BSUB -J {name}", f"#BSUB -q {queue}", f'#BSUB -R "rusage[mem={memory_mb}]"',
             f"#BSUB -o {directory}/logs/{job_name}_%J_%I.out", f"#BSUB -e {directory}/logs/{job_name}_%J_%I.err"]
    if wait:
        # -ti kills the job as soon as `wait` can never hold, instead of leaving it pending forever
        lines += [f'#BSUB -w "{wait}"', "#BSUB -ti"]
    # the venv's python directly, not `uv run`: a thousand jobs must not each sync the environment
    lines.append(f"exec {sys.executable} -u -m moran_graphs.hpc {args}")
    (directory / "logs").mkdir(parents=True, exist_ok=True)
    out = subprocess.run(["bsub"], input="\n".join(lines) + "\n", text=True, capture_output=True)
    match = re.search(r"Job <(\d+)>", out.stdout)
    if out.returncode or not match:
        raise RuntimeError(f"bsub failed for {name}: {out.stdout} {out.stderr}")
    _log(f"submitted {name}: job {match.group(1)}")
    return match.group(1)


def _submissions(directory):
    path = directory / "submissions.json"
    return json.loads(path.read_text()) if path.exists() else []


def _record_submission(directory, submission):
    _write_json(directory / "submissions.json", _submissions(directory) + [submission])


def _code_version():
    """The commit of the checkout whose src/ the jobs import, and whether the files they run (src/,
    rust/engine/) had uncommitted changes at launch: a seed reproduces a number only with the same code."""
    git = ["git", "-C", os.path.dirname(os.path.abspath(__file__))]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    changes = subprocess.run([*git, "status", "--porcelain", "--", ":/src", ":/rust/engine"],  # ":/" = repo root
                             capture_output=True, text=True, check=True).stdout
    # the compiled engine is what runs, and a Rust commit without `uv sync` leaves it stale
    engine_built = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(_engine.__file__)))
    return {"commit": commit, "dirty": bool(changes), "engine_built": engine_built}


def _kill_workers(directory):
    """Kills the worker arrays submitted from a plan's folder: once its dispatcher is gone, workers
    still pending would only start to find no one to ask."""
    for submission in _submissions(directory):
        if "workers" in submission:  # not a --local launch
            subprocess.run(["bkill", submission["workers"]], capture_output=True)


def _zoo_complete(zoo):
    return (zoo_dir(zoo) / "properties.parquet").exists()  # written after graphs.parquet


def _claim_zoo(zoo, owner):
    """Claims the building of an incomplete zoo for `owner` (a plan), so that two dispatchers never
    build the same zoo. The owner may claim it again (launched again); anyone else is
    refused until it is built. building.json goes once the zoo's properties are written."""
    path = zoo_dir(zoo) / "building.json"
    try:
        with path.open("x") as file:
            json.dump({"owner": owner}, file)
    except FileExistsError:
        holder = json.loads(path.read_text())["owner"]
        if holder != owner:
            raise RuntimeError(f"zoo {zoo} is being built by {holder}: start this once it is built "
                               f"(or delete {path} if that build is dead)") from None


def submit(path, workers, local=False, queue="gsla-cpu", memory_mb=WORKER_MEMORY_MB, zoo_only=False):
    """Saves a plan script's zoo and runs (unchanged ones saved again are no change) and starts the
    plan's dispatcher and workers, which go on from wherever an earlier launch stopped. zoo_only builds
    the zoo and simulates nothing, to look at it first."""
    name = Path(path).stem
    _refuse_second_dispatcher(plan_dir(name))
    plan = save_plan(path)
    if zoo_only and _zoo_complete(plan["zoo"]):
        print(f"zoo {plan['zoo']} is built already")
        return
    if not zoo_only and all(_run_done(run) for run, _ in _plan_runs(name)):
        print(f"every run of {name} is done already")
        return
    if not _zoo_complete(plan["zoo"]):
        _claim_zoo(plan["zoo"], name)
    _launch(name, workers, local, queue, memory_mb, zoo_only)


def _dispatcher_alive(directory):
    """A plan's dispatcher answers, or LSF has it pending, running or suspended (it may be busy, e.g.
    writing a report, or not started yet)."""
    return _live_status(directory) is not None or _dispatcher_state(directory) not in (None, "DONE", "EXIT")


def _refuse_second_dispatcher(directory):
    """Two dispatchers of one plan would hand out the same work into the same files."""
    if _dispatcher_alive(directory):
        raise RuntimeError(f"{directory.name} has a dispatcher already: wait for it, or bkill it first")


def _launch(plan, workers, local, queue, memory_mb, zoo_only):
    directory = plan_dir(plan)
    (directory / "logs").mkdir(parents=True, exist_ok=True)
    (directory / "dispatcher.json").unlink(missing_ok=True)  # a stale address would mislead the workers
    version = _code_version()  # before any job exists: if git fails, nothing runs unrecorded
    if not local:
        zoo_flag = " --zoo" if zoo_only else ""
        dispatcher_job = _bsub(directory, f"{plan}_dispatcher", f"dispatcher {plan}{zoo_flag}", queue, JOB_MEMORY_MB)
        workers_job = _bsub(directory, f"{plan}_worker", f"worker {plan}", queue, memory_mb, array=workers,
                            wait=f"started({dispatcher_job})")
        _record_submission(directory, {"time": time.time(), "dispatcher": dispatcher_job, "workers": workers_job,
                                       "n_workers": workers, **version})
        print(f"follow it with: python -m moran_graphs.hpc status {plan}")
        return
    _record_submission(directory, {"time": time.time(), "local": True, "n_workers": workers, **version})
    command = [sys.executable, "-u", "-m", "moran_graphs.hpc", "worker", plan]
    processes = [subprocess.Popen(command, env={**os.environ, "LSB_JOBINDEX": str(index)})
                 for index in range(1, workers + 1)]
    try:
        finished = dispatcher(plan, local=True, workers_alive=lambda: any(p.poll() is None for p in processes),
                              zoo_only=zoo_only)
    finally:
        for process in processes:
            process.terminate()  # those still waiting for work that will not come
            process.wait()
    if not finished:
        raise RuntimeError(f"{plan} is incomplete: every worker exited (see their errors above)")


def _live_status(directory):
    """The progress the dispatcher of a plan's folder reports, or None if none is answering."""
    try:
        url, token = _address(directory)
        with urlopen(f"{url}/status?token={token}", timeout=10) as response:
            return json.loads(response.read())
    except OSError:  # no address file, connection refused or timed out
        return None


def _dispatcher_state(directory):
    """LSF state (PEND, RUN, DONE, EXIT, ...) of the latest dispatcher job launched from a plan's
    folder; None after a --local launch, before any launch, or on a computer without LSF."""
    launches = _submissions(directory)
    if not launches or "dispatcher" not in launches[-1]:
        return None
    try:
        out = subprocess.run(["bjobs", "-noheader", "-o", "stat", launches[-1]["dispatcher"]],
                             capture_output=True, text=True)
    except FileNotFoundError:  # no bjobs here
        return None
    return out.stdout.strip() or None


def _bar(done, total, width=30):
    """A progress bar drawn in eighths of a character, then the percentage."""
    fraction = done / total if total else 0
    eighths = int(width * 8 * fraction)
    bar = "█" * (eighths // 8) + ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")[eighths % 8]
    return f"{bar:░<{width}} {fraction:6.1%}"


def _count(n):
    """12,345,678 as 12.3M, so a step fits on one line."""
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return f"{n:,}"


def _duration(seconds):
    minutes = int(seconds) // 60
    if minutes < 60:
        return f"{minutes} min" if minutes else f"{int(seconds)} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min" if hours < 48 else f"{hours // 24} d {hours % 24} h"


def _plan_runs(plan):
    """A plan's runs in the order its dispatcher serves them, as (run, pilot) pairs: each run of the
    plan (pilot None), followed by its stage two if it asks for one."""
    pairs = []
    for name in load_plan(plan)["runs"]:
        pairs.append((name, None))
        if load_run(name)["stage_two"]:
            pairs.append((stage_two_name(name), name))
    return pairs


def _run_done(name):
    """Finalized with all its runs: finalize writes verification.json last, and FAILs a run that misses some."""
    path = run_dir(name) / "report" / "verification.json"
    return path.exists() and json.loads(path.read_text())["overall"] != "FAIL"


def status(plan):
    """A plan's road map, made to be watched (`watch python -m moran_graphs.hpc status <plan>`): what its
    dispatcher is doing, then one step per two lines, the zoo and each run in the order they are served,
    marked ✓ done, ▶ in progress, · to come, ■ stopped or ✗ failed."""
    directory = plan_dir(plan)
    live, state = _live_status(directory), _dispatcher_state(directory)
    alive = live is not None or state not in (None, "DONE", "EXIT")
    zoo = load_plan(plan)["zoo"]
    steps = [("zoo", zoo, *_zoo_step(zoo, live))]
    for name, pilot in _plan_runs(plan):
        role = "stage two" if pilot else "pilot" if load_run(name)["stage_two"] else "run"
        steps.append((f"{load_run(pilot or name)['update_rule']} {role}", name, *_run_step(name, live, alive)))
    n_done = sum(step[2] == "✓" for step in steps)
    print(f"{plan}   {_dispatcher_line(directory, live, state, n_done == len(steps))}\n")
    for number, (title, name, mark, detail) in enumerate(steps, 1):
        print(f" {mark} {number}/{len(steps)}  {title:<13} {name}")
        print(f"        {detail}")
    print(f"\n {n_done} of {len(steps)} steps done")
    if not alive and n_done < len(steps):
        print(f" to go on: python -m moran_graphs.hpc run {load_plan(plan)['script']} --workers K")


def _dispatcher_line(directory, live, state, all_done):
    launches = _submissions(directory)
    if not launches:
        return "not launched"
    launched = f"launched {_duration(time.time() - launches[-1]['time'])} ago"
    if live is not None:  # every busy worker has one task out
        return f"running · {live['tasks_out']} of {launches[-1]['n_workers']} workers busy · {launched}"
    if state == "PEND":
        return f"waiting in the LSF queue · {launched}"
    if state in ("SSUSP", "USUSP", "PSUSP"):
        return f"suspended by LSF ({state}), goes on when LSF resumes it · {launched}"
    if state not in (None, "DONE", "EXIT"):
        return f"busy, starting a run or writing a report · {launched}"
    return f"{'done' if all_done else 'stopped'} · {launched}"


def _zoo_step(zoo, live):
    """(mark, detail) of the zoo: built, or how far its building is (graph attempts, then each graph's properties)."""
    if _zoo_complete(zoo):
        n_graphs = len(pd.read_parquet(zoo_dir(zoo) / "graphs.parquet", columns=["graph_idx"]))
        return "✓", f"{_bar(1, 1)}   {n_graphs:,} graphs with their properties"
    if live is None:
        return "·", "not built yet"
    if live["properties_left"]:
        done, total = live["properties_done"], live["properties_done"] + live["properties_left"]
        return "▶", f"{_bar(done, total)}   properties of {done:,} of {total:,} graphs"
    done, total = live["graph_attempts"] - live["graphs_left"], live["graph_attempts"]
    return "▶", f"{_bar(done, total)}   {done:,} of {total:,} graph attempts built"


def _run_step(name, live, alive):
    """(mark, detail) of one run. alive: the plan's dispatcher will get to it."""
    if live is not None and live["run"] == name and "runs_total" in live:
        done, total = live["runs_done"], live["runs_total"]
        return "▶", (f"{_bar(done, total)}   {_count(done)} of {_count(total)} runs · {live['cells_done']:,} of "
                     f"{live['cells_total']:,} cells · {_duration(live['elapsed_seconds'])} so far")
    if not (run_dir(name) / "run.json").exists():  # a stage two is saved once its pilot is done
        return "·", "after its pilot"
    report = run_dir(name) / "report"
    if (report / "verification.json").exists():
        overall = json.loads((report / "verification.json").read_text())["overall"]
        if overall == "FAIL":
            return "✗", f"verification FAIL, see {report / 'verification.txt'}"
        speed = json.loads((report / "speed.json").read_text())
        n_runs = int(pd.read_parquet(report / "results.parquet", columns=["n"])["n"].sum())
        return "✓", (f"{_bar(1, 1)}   {_count(n_runs)} runs · verification {overall} · took "
                     f"{_duration(speed['wall_hours'] * 3600)}, {speed['cpu_hours']:,.1f} CPU h")
    run = load_run(name)
    graphs = zoo_dir(run["zoo"]) / "graphs.parquet"
    total = int(cells(run, pd.read_parquet(graphs))["n_runs"].sum()) if graphs.exists() else None
    done = _runs_done(run_dir(name) / "results.jsonl")
    if not done:
        return "·", ("to come" if alive else "not started") + (f" · {_count(total)} runs" if total else "")
    if done == total:
        return ("▶", "all runs in, writing the report") if alive else (
            "■", f"all runs in but no report: python -m moran_graphs.hpc finalize {name}")
    return ("·" if alive else "■"), (f"{_bar(done, total)}   {_count(done)} of {_count(total)} runs · "
                                     f"{'goes on in its turn' if alive else 'stopped'}")


def dispatcher(plan, local=False, workers_alive=None, zoo_only=False):
    """Serves a plan: builds its zoo if needed, then (unless zoo_only) its runs in order, each finalized
    before the next. A pilot's stage two is saved once the pilot's report exists, and once the stage
    two is done the pilot's results.jsonl goes: its report, which sized the stage two, stays. Returns
    True when all is done, False once no worker is left (`workers_alive()` turns False, or nothing is
    out and no worker asked for IDLE_LIMIT seconds), leaving the rest to the next `run` of the plan.
    An error, in the dispatcher or in a worker's task, stops it with that error."""
    directory = plan_dir(plan)
    server = HTTPServer(("127.0.0.1" if local else "0.0.0.0", 0), _Handler)
    server.token = secrets.token_hex(16)
    server.timeout = 1  # handle_request returns at least every second, so the loop in _serve keeps checking
    ip = "127.0.0.1" if local else socket.gethostbyname(socket.gethostname())
    _write_json(directory / "dispatcher.json", {"ip": ip, "port": server.server_address[1], "token": server.token,
                                                "host": socket.gethostname(), "pid": os.getpid()})
    _log(f"dispatcher of {plan} at {ip}:{server.server_address[1]}")
    try:
        if zoo_only:
            return _serve(server, _Dispatcher(plan), workers_alive)
        runs = _plan_runs(plan)
        todo = [name for name, _ in runs if not _run_done(name)]
        for name, pilot in runs:
            if name in todo:
                if pilot:  # n from the pilot's report; saved already if the plan was launched before
                    pilot_run = load_run(pilot)
                    save_run(stage_two_run(pilot_run, load_report(pilot, ["results"])["results"], name,
                                           pilot_run["seed"] + STAGE_TWO_SEED_OFFSET))
                # the run's own record of who served it and with which code (print_run, print_run_report)
                _record_submission(run_dir(name), {**_submissions(directory)[-1], "time": time.time(), "plan": plan})
                if not _serve(server, _Dispatcher(plan, name, last=name == todo[-1]), workers_alive):
                    return False
                if finalize(name):
                    raise RuntimeError(f"{name} FAILed its verification: see {run_dir(name) / 'report'}")
            if pilot:
                (run_dir(pilot) / "results.jsonl").unlink(missing_ok=True)
        return True
    finally:
        server.server_close()
        (directory / "dispatcher.json").unlink(missing_ok=True)
        if not local:
            _kill_workers(directory)


def _serve(server, state, workers_alive=None):
    """Answers workers with `state`'s tasks until it is complete (True) or no worker is left (False)."""
    server.state = state
    title = state.run["name"] if state.run else f"zoo {state.zoo['name']}"
    _log(f"{title}: {json.dumps(state.status())}")
    last_log = time.time()
    while not state.complete():
        server.handle_request()
        state.expire()
        state.advance()
        if state.error:
            raise RuntimeError(state.error)
        if state.complete():
            break
        idle = not state.in_flight and time.time() - state.last_request > IDLE_LIMIT
        if idle or (workers_alive is not None and not workers_alive()):
            _log(f"no workers left, {title} is incomplete: {json.dumps(state.status())}; run the plan again to go on")
            return False
        if time.time() - last_log > 60:
            _log(json.dumps(state.status()))
            last_log = time.time()
    _log(f"{title} complete: {json.dumps(state.status())}")
    return True


class _Handler(BaseHTTPRequestHandler):
    """POST /work: a worker hands in its last task and gets the next. GET /status: progress."""

    timeout = 10  # the server answers one request at a time: a stalled client must not block it

    def do_POST(self):
        try:
            message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        except (TypeError, ValueError):
            return self._reply(400, {"error": "bad request"})
        if message.get("token") != self.server.token:
            return self._reply(403, {"error": "wrong token"})
        self._reply(200, self.server.state.answer(message))

    def do_GET(self):
        if parse_qs(urlparse(self.path).query).get("token") != [self.server.token]:
            return self._reply(403, {"error": "wrong token"})
        self._reply(200, self.server.state.status())

    def _reply(self, code, value):
        body = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # a line per request would bury the progress log


class _Dispatcher:
    """What the dispatcher knows while it serves one run of a plan (or only builds the plan's zoo).
    While the zoo is incomplete: the zoo tasks to hand out (graph attempts, then each graph's
    properties), the candidates and property rows received so far. For the run, once the graphs exist,
    per cell: the run ranges not yet handed out (todo), and the runs done with the seconds they took
    (for block sizes). Plus every task out (in_flight)."""

    def __init__(self, plan, run=None, last=True):
        self.run = load_run(run) if run else None
        self.zoo = load_zoo(load_plan(plan)["zoo"])
        self.zoo_path = zoo_dir(self.zoo["name"])
        self.last = last  # no run of the plan comes after: idle workers may stop
        # every task
        self.in_flight = {}  # task id -> {"task", "worker", "deadline"}, and "cell" for a block
        self.worker_cell = {}
        self.waiting = set()
        self.last_seen = {}
        self.started = self.last_request = time.time()
        self.error = None  # a task's traceback, sent back by its worker: it stops the dispatcher
        # building the zoo: graph attempts, then properties
        self.zoo_complete = _zoo_complete(self.zoo["name"])
        self.building_graphs = not (self.zoo_path / "graphs.parquet").exists()
        self.zoo_tasks = []  # handed out from the end: the largest graphs first
        self.graphs_left = self.properties_left = 0  # zoo tasks not answered yet
        recipes = range(len(self.zoo["recipes"]))
        self.seeds = [attempt_seeds(self.zoo, recipe_idx) for recipe_idx in recipes] if self.building_graphs else []
        self.asked = [0 for _ in recipes]
        self.candidates = [{} for _ in recipes]  # recipe -> {attempt: what the zoo's table needs}
        self.property_rows = {}  # graph_idx -> {"hash", <property>: value}
        # the run, once the graphs exist
        self.cells = self.cell_rows = self.block_settings = self.results = None
        self.todo = {}
        self.runs_done = self.seconds = self.last_size = None
        self.unstarted = []
        if not self.zoo_complete:
            _claim_zoo(self.zoo["name"], plan)
        if self.building_graphs:
            for recipe_idx in recipes:
                self._add_attempts(recipe_idx)
        else:
            self._graphs_ready()

    def _add_attempts(self, recipe_idx):
        """Graph tasks for the attempts of a recipe that have none yet."""
        line = self.zoo["recipes"][recipe_idx]
        n_nodes = graph_size(line["factory"], **line["kwargs"])[0]
        new = [{"kind": "graph", "zoo": self.zoo["name"], "recipe_idx": recipe_idx, "attempt": attempt,
                "seed": seed, "n_nodes": n_nodes}
               for attempt, seed in enumerate(self.seeds[recipe_idx]) if attempt >= self.asked[recipe_idx]]
        self.asked[recipe_idx] = len(self.seeds[recipe_idx])
        self.graphs_left += len(new)
        self.zoo_tasks = sorted(self.zoo_tasks + new, key=lambda task: task["n_nodes"])

    def advance(self):
        """The dispatcher's own work between requests. Once every graph attempt asked for is in: the
        dedup, then more attempts for a recipe that needs them, or the zoo's files. Once every graph's
        properties are in: properties.parquet, which completes the zoo."""
        if self.building_graphs and not self.graphs_left:
            kept, more = select_graphs(self.zoo, [[(c[attempt]["hash"], c[attempt]["name"]) for attempt in range(len(c))]
                                                  for c in self.candidates])
            if more:
                recipe_idx, n_attempts = more
                self.seeds[recipe_idx] = attempt_seeds(self.zoo, recipe_idx, n_attempts)
                self._add_attempts(recipe_idx)
            else:
                self._write_graphs(kept)
                self._graphs_ready()
        if not self.zoo_complete and not self.building_graphs and not self.properties_left:
            write_zoo_properties(self.zoo["name"], [self.property_rows[g] for g in sorted(self.property_rows)])
            (self.zoo_path / "building.json").unlink()
            self.zoo_complete = True
            _log(f"zoo {self.zoo['name']} complete: {len(self.property_rows)} graphs with their properties")

    def _write_graphs(self, kept):
        """Writes the zoo from its kept candidates, whose arrays the workers left in candidates/."""
        records = []
        for recipe_idx, attempt, name in kept:
            with np.load(_candidate_path(self.zoo["name"], recipe_idx, attempt)) as arrays:
                n_nodes = len(arrays["indptr"]) - 1
                W = sp.csr_array((arrays["data"], arrays["indices"], arrays["indptr"]), shape=(n_nodes, n_nodes))
                positions = arrays["positions"]
            records.append({**self.candidates[recipe_idx][attempt], "W": W, "positions": positions,
                            "recipe_idx": recipe_idx, "name": name})
        write_zoo_graphs(self.zoo["name"], records)
        shutil.rmtree(self.zoo_path / "candidates")
        self.building_graphs = False
        self.waiting.clear()  # all waited during the build; from now on only RESERVE_WORKERS do
        _log(f"zoo {self.zoo['name']}: {len(records)} graphs kept of {sum(map(len, self.candidates))} built")

    def _graphs_ready(self):
        """The zoo's graphs exist: hand out their properties if the zoo has none yet, and set up the
        run's cells."""
        graphs = pd.read_parquet(self.zoo_path / "graphs.parquet")
        if not self.zoo_complete:
            self.zoo_tasks = [{"kind": "properties", "zoo": self.zoo["name"], "graph_idx": int(row.graph_idx),
                               "hash": row.hash} for row in graphs.sort_values("n_nodes", kind="stable").itertuples()]
            self.properties_left = len(graphs)
        if self.run is None:
            return
        self.cells = cells(self.run, graphs)
        self.cell_rows = self.cells.to_dict("records")
        self.block_settings = {key: self.run[key] for key in ("update_rule", "engine", "max_steps")}
        self.results = run_dir(self.run["name"]) / "results.jsonl"
        self.todo = {cell: [[0, int(row["n_runs"])]] for cell, row in enumerate(self.cell_rows)}
        self.runs_done = np.zeros(len(self.cells), dtype=np.int64)
        self.seconds = np.zeros(len(self.cells))
        self.last_size = np.ones(len(self.cells), dtype=np.int64)
        self._replay()
        # cells() lists the largest N first, and pop() takes from the end
        self.unstarted = [cell for cell in reversed(range(len(self.cells))) if self.runs_done[cell] == 0]

    def _replay(self):
        """Resume: the runs in results.jsonl are done; every other run of each cell is still to do."""
        if _partial_last_line(self.results):  # so the next appended line starts on a line of its own
            _drop_partial_last_line(self.results)
        done = defaultdict(list)
        for block in _blocks(self.results):
            done[block["cell_idx"]].append((block["start"], block["stop"]))
            self._count(block["cell_idx"], block["stop"] - block["start"], block["seconds"])
        for cell, ranges in done.items():
            todo, cursor, n_runs = [], 0, int(self.cell_rows[cell]["n_runs"])
            for start, stop in sorted(ranges):
                if start > cursor:
                    todo.append([cursor, start])
                cursor = max(cursor, stop)
            if cursor < n_runs:
                todo.append([cursor, n_runs])
            if todo:
                self.todo[cell] = todo
            else:
                del self.todo[cell]

    def _count(self, cell, runs, seconds):
        self.runs_done[cell] += runs
        self.seconds[cell] += seconds

    def complete(self):
        return self.zoo_complete and (self.run is None or (not self.todo and not self.in_flight))

    def answer(self, message):
        """A worker's request: record its finished task, then give it the next one (zoo tasks first,
        then blocks), or tell it to wait or to stop. While the graphs are being built every worker
        waits, since blocks come after them, and so does every worker when another run comes after this
        one; otherwise only a few do, in case a task goes out again."""
        worker = message["worker"]
        self.last_request = self.last_seen[worker] = time.time()
        if message.get("result"):
            self._accept(message["result"], worker, message.get("host", ""))
        self.expire()
        # so the worker that brings the last graph attempt gets the next round at once. socketserver
        # swallows errors raised here, but the main loop calls advance() too and raises them there.
        self.advance()
        if self.error:
            return {"stop": True}
        task = self._next_task(worker)
        if task is not None:
            self.waiting.discard(worker)
            return {"task": task}
        if (self.building_graphs or not self.last
                or (self.in_flight and (worker in self.waiting or len(self.waiting) < RESERVE_WORKERS))):
            self.waiting.add(worker)
            return {"wait": WAIT_SECONDS}
        self.waiting.discard(worker)
        return {"stop": True}

    def _accept(self, result, worker, host):
        """Records a finished task: a block goes to results.jsonl. A task no longer out (it went out
        again after its deadline) is ignored: the other copy gives the same answer."""
        out = self.in_flight.pop(result["task_id"], None)
        if out is None:
            return
        task = out["task"]
        if "error" in result:
            self.error = f"{task['kind']} task {task['id']} failed on worker {worker} ({host}):\n{result['error']}"
        elif task["kind"] == "graph":
            self.candidates[task["recipe_idx"]][task["attempt"]] = result["candidate"]
            self.graphs_left -= 1
        elif task["kind"] == "properties":
            self.property_rows[task["graph_idx"]] = {"hash": task["hash"], **result["properties"]}
            self.properties_left -= 1
        else:
            line = {"cell_idx": out["cell"], "start": task["start"], "stop": task["stop"], "worker": worker,
                    "host": host, "seconds": result["seconds"], "received": time.time(),
                    "rows": result["rows"], "hist": result["hist"], "extremes": result["extremes"]}
            with self.results.open("a") as file:
                file.write(json.dumps(line) + "\n")
            self._count(out["cell"], task["stop"] - task["start"], result["seconds"])

    def expire(self):
        """Puts tasks past their deadline back, for another worker: a block's runs into its cell's todo,
        a zoo task at the end of the queue (out next). A zoo task's length is not known in advance, so
        each time it goes out again its deadline doubles."""
        now = time.time()
        for task_id in [i for i, out in self.in_flight.items() if out["deadline"] < now]:
            out = self.in_flight.pop(task_id)
            task = out["task"]
            if task["kind"] == "block":
                bisect.insort(self.todo.setdefault(out["cell"], []), [task["start"], task["stop"]])
            else:
                self.zoo_tasks.append({**task, "expired": task.get("expired", 0) + 1})
            _log(f"task {task_id} ({task['kind']}, worker {out['worker']}) passed its deadline: out again")

    def _next_task(self, worker):
        if self.zoo_tasks:
            task = {**self.zoo_tasks.pop(), "id": _task_id()}
            deadline = time.time() + MIN_DEADLINE * 2 ** task.get("expired", 0)
            self.in_flight[task["id"]] = {"task": task, "worker": worker, "deadline": deadline}
            return task
        cell = self._choose(worker) if self.cells is not None else None
        return None if cell is None else self._issue(cell, worker)

    def _choose(self, worker):
        """The cell of a worker's next block: its current one (the graph is loaded), else the unstarted
        cell with the largest N, else the cell with the most work left."""
        current = self.worker_cell.get(worker)
        if current in self.todo:
            return current
        while self.unstarted:
            cell = self.unstarted.pop()
            if cell in self.todo:
                return cell
        return max(self.todo, key=self._work_left, default=None)

    def _work_left(self, cell):
        """Seconds of runs still to hand out. A cell without a finished block ranks first: its first
        run has not even finished yet."""
        if not self.runs_done[cell]:
            return math.inf
        return sum(stop - start for start, stop in self.todo[cell]) * self.seconds[cell] / self.runs_done[cell]

    def _issue(self, cell, worker):
        """Hands out a cell's first runs still to do: one run while its speed is unknown, then about
        BLOCK_SECONDS of runs, at most 4x the cell's largest block so far, so a few lucky fast runs
        cannot make one block huge."""
        if self.runs_done[cell]:
            per_run = self.seconds[cell] / self.runs_done[cell]
            size = int(min(4 * self.last_size[cell], max(1, BLOCK_SECONDS / max(per_run, 1e-9))))
            expected = size * per_run
        else:
            size, expected = 1, 0
        todo = self.todo[cell]
        start, stop = todo[0][0], min(todo[0][1], todo[0][0] + size)
        todo[0][0] = stop
        if todo[0][0] == todo[0][1]:
            todo.pop(0)
        if not todo:
            del self.todo[cell]
        self.last_size[cell] = max(self.last_size[cell], stop - start)
        row = self.cell_rows[cell]
        block = {"id": _task_id(), "kind": "block", "zoo": self.zoo["name"], "graph_idx": int(row["graph_idx"]),
                 "n_nodes": int(row["n_nodes"]), "r": float(row["r"]), "cell_seed": int(row["seed"]),
                 "start": start, "stop": stop, **self.block_settings}
        self.in_flight[block["id"]] = {"task": block, "cell": cell, "worker": worker,
                                       "deadline": time.time() + max(MIN_DEADLINE, 10 * expected)}
        self.worker_cell[worker] = cell
        return block

    def status(self):
        now = time.time()
        status = {"run": self.run and self.run["name"], "graphs_left": self.graphs_left if self.building_graphs else 0,
                  "graph_attempts": sum(self.asked), "properties_left": self.properties_left,
                  "properties_done": len(self.property_rows), "tasks_out": len(self.in_flight),
                  "workers_last_minute": sum(now - seen < 60 for seen in self.last_seen.values()),
                  "elapsed_seconds": round(now - self.started)}
        if self.cells is not None:
            status.update(runs_done=int(self.runs_done.sum()), runs_total=int(self.cells["n_runs"].sum()),
                          cells_done=int((self.runs_done == self.cells["n_runs"].to_numpy()).sum()),
                          cells_total=len(self.cells))
        return status


def _task_id():
    """Random, so unique across the runs of a plan: a late answer to a task of an earlier run must
    not match a task of this one."""
    return secrets.token_hex(8)


def _blocks(path):
    """The blocks of results.jsonl, one line at a time: the file of a large run does not fit in
    memory once parsed. A half-written last line (a crash during the write) is left out; any other
    bad line raises."""
    if not path.exists():
        return
    with path.open() as file:
        for line in file:
            if line.endswith("\n"):
                yield json.loads(line)


def _partial_last_line(path):
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as file:
        file.seek(-1, os.SEEK_END)
        return file.read(1) != b"\n"


def _drop_partial_last_line(path):
    """Truncates results.jsonl after its last newline, reading backwards in chunks."""
    with path.open("rb+") as file:
        position = file.seek(0, os.SEEK_END)
        while position > 0:
            step = min(1 << 16, position)
            position -= step
            file.seek(position)
            newline = file.read(step).rfind(b"\n")
            if newline >= 0:
                file.truncate(position + newline + 1)
                return
        file.truncate(0)


def _runs_done(path):
    """Runs in results.jsonl, read from the start of each line only: _accept writes cell_idx, start and
    stop first, and parsing every per-node row would take minutes on the login node."""
    done = 0
    if path.exists():
        with path.open() as file:
            for line in file:
                if line.endswith("\n"):
                    match = re.match(r'\{"cell_idx": \d+, "start": (\d+), "stop": (\d+)', line)
                    done += int(match.group(2)) - int(match.group(1))
    return done


def _address(directory, wait=0):
    """The URL and token of the dispatcher of a plan's folder, waiting up to `wait` seconds for it to
    start."""
    path = directory / "dispatcher.json"
    give_up = time.time() + wait
    while not path.exists() and time.time() < give_up:
        time.sleep(1)
    info = json.loads(path.read_text())
    return f"http://{info['ip']}:{info['port']}", info["token"]


def _ask(url, message):
    """POSTs a message to the dispatcher and returns its answer. Retries for 10 minutes (a busy or
    restarting dispatcher, or one writing a run's report before the plan's next run: 2 min for a
    900 MB results.jsonl), then returns None."""
    body = json.dumps(message).encode()
    give_up = time.time() + 600
    while True:
        try:
            request = Request(f"{url}/work", data=body, headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except OSError:  # refused, timed out, or an HTTP error
            if time.time() > give_up:
                return None
            time.sleep(5)


def worker(plan):
    """Asks the plan's dispatcher for tasks and does them until it says stop: a graph attempt, a graph's
    properties, or a block of runs. Returns 1 if the dispatcher stopped answering."""
    url, token = _address(plan_dir(plan), wait=600)
    me = f"{os.environ.get('LSB_JOBID', 'local')}.{os.environ.get('LSB_JOBINDEX', os.getpid())}"
    host = socket.gethostname()
    graph_idx = W = result = None
    while True:
        answer = _ask(url, {"token": token, "worker": me, "host": host, "result": result})
        if answer is None:
            return 1
        if "stop" in answer:
            return 0
        result = None
        if "wait" in answer:
            time.sleep(answer["wait"])
            continue
        task = answer["task"]
        try:
            if task["kind"] == "graph":
                result = {"candidate": _build_candidate(task)}
            elif task["kind"] == "properties":
                result = {"properties": graph_properties(task["zoo"], task["graph_idx"])}
            else:
                if task["graph_idx"] != graph_idx:  # a worker gets its cell's blocks in a row: keep the graph
                    graph_idx, W = task["graph_idx"], read_graph(task["zoo"], task["graph_idx"])
                result = run_block(W, task)
        except Exception:  # send it back: the dispatcher stops with it, instead of the task killing worker after worker
            result = {"error": traceback.format_exc()}
        result["task_id"] = task["id"]


def _candidate_path(zoo, recipe_idx, attempt):
    return zoo_dir(zoo) / "candidates" / f"{recipe_idx}_{attempt}.npz"


def _build_candidate(task):
    """Builds one graph attempt and leaves its arrays in the zoo's candidates/ folder: the dispatcher
    keeps or drops it once every attempt is in. Returns what the zoo's table needs to know about it."""
    candidate = build_candidate(load_zoo(task["zoo"]), task["recipe_idx"], task["seed"])
    W = candidate.pop("W")
    path = _candidate_path(task["zoo"], task["recipe_idx"], task["attempt"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{secrets.token_hex(4)}.{path.name}")  # a late copy of the task may write it too
    np.savez(tmp, indptr=W.indptr, indices=W.indices, data=W.data, positions=candidate.pop("positions"))
    os.replace(tmp, path)
    return candidate


def run_block(W, block):
    """Simulates one block: one engine call per start node (runs sorted by start node), then the
    block's exact totals (engine.summarize_block) and the seconds all that took."""
    seeds, start_nodes = block_inputs(block["cell_seed"], block["n_nodes"], block["start"], block["stop"])
    order = np.argsort(start_nodes, kind="stable")
    nodes, first = np.unique(start_nodes[order], return_index=True)
    engine = ENGINES[block["engine"]]
    started = time.time()
    parts = []
    for node, node_seeds in zip(nodes, np.split(seeds[order], first[1:])):
        initial = np.zeros(block["n_nodes"], dtype=bool)
        initial[node] = True
        parts.append(engine(W, initial, block["r"], node_seeds, block["update_rule"], block["max_steps"]))
    runs = {key: np.concatenate([part[key] for part in parts]) for key in ("outcome", "steps", "n_changes")}
    summary = summarize_block(start_nodes[order], runs["outcome"], runs["steps"], runs["n_changes"])
    return {**summary, "seconds": time.time() - started}


def _mean_sd(count, total, squares):
    """Mean and SD (n - 1 denominator) from exact integer sums. The subtraction is done in integers,
    so it cannot cancel catastrophically. NaN where undefined."""
    mean = total / count if count else math.nan
    sd = math.sqrt((count * squares - total * total) / (count * (count - 1))) if count > 1 else math.nan
    return mean, sd


def _wilson(k, n, z=1.96):
    """Wilson 95% interval of a proportion k / n."""
    if not n:
        return math.nan, math.nan
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return centre - half, centre + half


def _check(ok, name, good, bad, level="FAIL"):
    return {"status": "OK" if ok else level, "check": name, "message": good if ok else bad}


def _sum_blocks(blocks):
    """The exact totals of a run's blocks: per (cell, start node, outcome) the counts and sums, per
    (cell, outcome) the steps histogram and the extremes, per cell the ranges of its blocks, and per
    block only what blocks.parquet keeps: the blocks stream past, so memory follows the totals."""
    totals = defaultdict(lambda: [0] * 5)  # (cell, node, outcome): count, steps, steps^2, changes, changes^2
    hists = defaultdict(lambda: [0] * HIST_BINS)  # (cell, outcome)
    extremes = {}  # (cell, outcome): [min steps, max steps]
    ranges = defaultdict(list)  # cell: (start, stop) of its blocks
    kept = []
    for block in blocks:
        kept.append({key: block[key] for key in BLOCK_COLUMNS})
        cell = block["cell_idx"]
        ranges[cell].append((block["start"], block["stop"]))
        for node, outcome, *values in block["rows"]:
            total = totals[cell, node, outcome]
            for i, value in enumerate(values):
                total[i] += value
        for outcome, steps_bin, count in block["hist"]:
            hists[cell, outcome][steps_bin] += count
        for outcome, low, high in block["extremes"]:
            known = extremes.get((cell, outcome), [low, high])
            extremes[cell, outcome] = [min(known[0], low), max(known[1], high)]
    return totals, hists, extremes, ranges, kept


def finalize(name):
    """Writes a run's report from results.jsonl alone: totals summed exactly per (cell, start node,
    outcome), then means, SDs and checks. Properties join if the zoo has them by now. Returns 1 if a
    check FAILed."""
    run = load_run(name)
    graphs = pd.read_parquet(zoo_dir(run["zoo"]) / "graphs.parquet")
    table = cells(run, graphs)
    graph_idx, r_value = table["graph_idx"].to_numpy(), table["r"].to_numpy()
    path = run_dir(name) / "results.jsonl"
    if not path.exists():  # a pilot's goes once its stage two is done: its report stays as it was
        raise FileNotFoundError(f"{path} does not exist: nothing to finalize")
    partial = _partial_last_line(path)
    totals, hists, extremes, ranges, blocks = _sum_blocks(_blocks(path))
    by_cell = defaultdict(lambda: [0] * 5)  # (cell, outcome), summed over start nodes
    by_node = defaultdict(dict)  # (cell, node): {outcome: totals}
    for (cell, node, outcome), total in totals.items():
        by_cell[cell, outcome] = [a + b for a, b in zip(by_cell[cell, outcome], total)]
        by_node[cell, node][outcome] = total

    rows = []
    for cell in range(len(table)):
        fixed, extinct, censored = (by_cell[cell, code] for code in (FIXED, EXTINCT, CENSORED))
        n = fixed[0] + extinct[0] + censored[0]
        fixation_time, fixation_time_sd = _mean_sd(*fixed[:3])
        extinction_time, extinction_time_sd = _mean_sd(*extinct[:3])
        changes_fixed, changes_fixed_sd = _mean_sd(fixed[0], fixed[3], fixed[4])
        changes_extinct, changes_extinct_sd = _mean_sd(extinct[0], extinct[3], extinct[4])
        lo, hi = _wilson(fixed[0], n)
        rows.append({
            "graph_idx": graph_idx[cell], "r": r_value[cell], "n": n,
            "n_fixed": fixed[0], "n_extinct": extinct[0], "n_censored": censored[0],
            # over all runs: censored runs count as not fixed (see n_censored)
            "fixation_prob": fixed[0] / n if n else math.nan, "fixation_prob_lo": lo, "fixation_prob_hi": hi,
            # times are means over the runs with that outcome: mean_fixation_time is conditional on fixation
            "mean_fixation_time": fixation_time, "fixation_time_sd": fixation_time_sd,
            "mean_fixation_time_se": fixation_time_sd / math.sqrt(fixed[0]) if fixed[0] else math.nan,
            "mean_extinction_time": extinction_time, "extinction_time_sd": extinction_time_sd,
            "changes_mean_given_fixed": changes_fixed, "changes_sd_given_fixed": changes_fixed_sd,
            "changes_mean_given_extinct": changes_extinct, "changes_sd_given_extinct": changes_extinct_sd,
        })
    node_rows = []
    for (cell, node), outcomes in sorted(by_node.items()):
        fixed = outcomes.get(FIXED, [0] * 5)
        n = sum(total[0] for total in outcomes.values())
        fixation_time, fixation_time_sd = _mean_sd(*fixed[:3])
        node_rows.append({
            "graph_idx": graph_idx[cell], "r": r_value[cell], "start_node": node, "n": n, "n_fixed": fixed[0],
            "n_extinct": outcomes.get(EXTINCT, [0])[0], "n_censored": outcomes.get(CENSORED, [0])[0],
            "fixation_prob": fixed[0] / n, "mean_fixation_time": fixation_time, "fixation_time_sd": fixation_time_sd,
            "mean_fixation_time_se": fixation_time_sd / math.sqrt(fixed[0]) if fixed[0] else math.nan,
        })

    report = run_dir(name) / "report"
    graph_columns = graphs.drop(columns=["node_start", "indptr_start", "entry_start"])
    results = pd.DataFrame(rows).merge(graph_columns, on="graph_idx")
    properties = zoo_dir(run["zoo"]) / "properties.parquet"
    if properties.exists():  # graphs.parquet already has n_nodes and n_edges
        results = results.merge(pd.read_parquet(properties).drop(columns=["n_nodes", "n_edges"]), on="hash", how="left")
    _write_parquet(results, report / "results.parquet")
    node_columns = ["graph_idx", "r", "start_node", "n", "n_fixed", "n_extinct", "n_censored", "fixation_prob",
                    "mean_fixation_time", "fixation_time_sd", "mean_fixation_time_se"]
    _write_parquet(pd.DataFrame(node_rows, columns=node_columns).merge(graphs[["graph_idx", "hash"]], on="graph_idx"),
                   report / "nodes.parquet")
    _write_parquet(pd.DataFrame([
        {"graph_idx": graph_idx[cell], "r": r_value[cell], "outcome": outcome, "steps_min": extremes[cell, outcome][0],
         "steps_max": extremes[cell, outcome][1], "steps_hist": counts}
        for (cell, outcome), counts in sorted(hists.items())
    ], columns=["graph_idx", "r", "outcome", "steps_min", "steps_max", "steps_hist"]).merge(
        graphs[["graph_idx", "hash"]], on="graph_idx"), report / "histograms.parquet")
    _write_parquet(pd.DataFrame(blocks, columns=list(BLOCK_COLUMNS)), report / "blocks.parquet")

    n_runs = table["n_runs"].to_numpy()
    bad = []
    for cell in range(len(table)):
        spans = sorted(ranges[cell])
        tiled = bool(spans) and [start for start, _ in spans] == [0] + [e for _, e in spans[:-1]] and spans[-1][1] == n_runs[cell]
        if not tiled or sum(by_cell[cell, code][0] for code in (FIXED, EXTINCT, CENSORED)) != n_runs[cell]:
            bad.append(cell)
    n_censored = sum(by_cell[cell, CENSORED][0] for cell in range(len(table)))
    checks = [
        _check(not bad, "runs", f"every cell has exactly its runs, each once ({n_runs.sum():,} runs)",
               f"{len(bad)} of {len(table)} cells miss runs or have some twice (first: {bad[:5]}): run its plan again"),
        _check(not n_censored, "censored", "no run hit max_steps",
               f"{n_censored:,} runs hit max_steps={run['max_steps']:,} (censored, not extinct): those cells' "
               "mean times are biased low", level="WARN"),
        _check(not partial, "results", "results.jsonl ends with a whole line",
               "results.jsonl ends with half a line (a crash during a write); it was left out", level="WARN"),
    ]
    overall = next((level for level in ("FAIL", "WARN") if any(c["status"] == level for c in checks)), "OK")
    _write_json(report / "speed.json", _speed(blocks))
    _write_json(report / "verification.json", {"overall": overall, "checks": checks})  # last: the report is whole
    text = [f"VERIFICATION {name}: {overall}"] + [f"[{c['status']:<4}] {c['check']:<9} {c['message']}" for c in checks]
    (report / "verification.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    return int(overall == "FAIL")


def _speed(blocks):
    """How the run went: workers, CPU hours, wall hours from the first block's start to the last
    block's arrival, and the spread of block lengths."""
    if not blocks:
        return {}
    seconds = np.array([block["seconds"] for block in blocks])
    received = np.array([block["received"] for block in blocks])
    return {"workers": len({block["worker"] for block in blocks}), "blocks": len(blocks),
            "cpu_hours": seconds.sum() / 3600, "wall_hours": (received.max() - (received - seconds).min()) / 3600,
            "block_seconds_p10_p50_p90_max": np.percentile(seconds, [10, 50, 90, 100]).round(2).tolist()}


def load_report(name, tables=("results", "nodes", "histograms", "blocks")):
    """A finished run's report, with only the tables asked for: nodes alone is ~200 MB in RAM for a size sweep
    run. Raises if finalize has not written it."""
    report = run_dir(name) / "report"
    if not (report / "verification.json").exists():
        raise FileNotFoundError(f"no report in {report}: python -m moran_graphs.hpc finalize {name}")
    return {"verification": json.loads((report / "verification.json").read_text()),
            "speed": json.loads((report / "speed.json").read_text()),
            **{table: pd.read_parquet(report / f"{table}.parquet") for table in tables}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "zoo"):
        p = commands.add_parser(command)
        p.add_argument("plan", help="the plan script, e.g. plans/2026-11-24-fish-factorial-sweep.py")
        p.add_argument("--workers", type=int, required=True)
        p.add_argument("--local", action="store_true", help="run here instead of submitting LSF jobs")
        p.add_argument("--queue", default="gsla-cpu")
        p.add_argument("--memory-mb", type=int, default=WORKER_MEMORY_MB, help="per worker")
    commands.add_parser("status").add_argument("plan", help="the plan's name, or its script")
    commands.add_parser("finalize").add_argument("run")
    p = commands.add_parser("dispatcher")  # what the LSF jobs run
    p.add_argument("plan")
    p.add_argument("--zoo", action="store_true", help="only build the plan's zoo")
    commands.add_parser("worker").add_argument("plan")
    args = parser.parse_args()
    if args.command in ("run", "zoo"):
        submit(args.plan, args.workers, args.local, args.queue, args.memory_mb, zoo_only=args.command == "zoo")
    elif args.command == "status":
        status(Path(args.plan).stem)
    elif args.command == "finalize":
        sys.exit(finalize(args.run))
    elif args.command == "dispatcher":
        sys.exit(0 if dispatcher(args.plan, zoo_only=args.zoo) else 1)
    elif args.command == "worker":
        try:
            sys.exit(worker(args.plan))
        except KeyboardInterrupt:  # the bkill of the array once the dispatcher is done: no traceback
            sys.exit(130)


if __name__ == "__main__":
    main()
