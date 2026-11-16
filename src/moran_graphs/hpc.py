"""Running zoos and runs: a dispatcher hands out blocks of runs to workers, here or on WEXAC LSF.

    python -m moran_graphs.hpc zoo <zoo> [--local]                 build a zoo's graphs, then properties
    python -m moran_graphs.hpc run <run> --workers K [--local]      simulate a run on a built zoo
    python -m moran_graphs.hpc status <run>
    python -m moran_graphs.hpc resume <run> --workers K [--local]   continue from results.jsonl
    python -m moran_graphs.hpc finalize <run>                       rewrite the report from results.jsonl

On WEXAC the dispatcher is a 1-core job and the workers an array that starts after it. With --local
the dispatcher runs in this process and the workers are subprocesses. See PIPELINE.md.
"""

import argparse
import bisect
import json
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from moran_graphs.engine import CENSORED, ENGINES, EXTINCT, FIXED, HIST_BINS, summarize_block
from moran_graphs.plan import (block_inputs, cells, compute_zoo_properties, load_run, read_graph, run_dir,
                               write_zoo_graphs, zoo_dir)

BLOCK_SECONDS = 60  # target block length: bounds the run's tail and the work lost when a worker dies
MIN_DEADLINE = 600  # an unanswered block goes out again after this, or after 10x its expected time
RESERVE_WORKERS = 4  # idle workers kept waiting while blocks are out, in case one goes out again
IDLE_LIMIT = 3 * 3600  # no block out and no worker asking for this long: the dispatcher gives up
WORKER_MEMORY_MB = 1000
JOB_MEMORY_MB = 8000  # the dispatcher (it runs finalize) and the zoo jobs


def _write_json(path, value):
    """Write then rename, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def _write_parquet(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _log(message):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


# --- LSF ---------------------------------------------------------------------------------------------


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


def _record_submission(directory, **job_ids):
    path = directory / "submissions.json"
    submissions = json.loads(path.read_text()) if path.exists() else []
    _write_json(path, submissions + [{"time": time.time(), **job_ids}])


def _kill_workers(name):
    """Kills a run's worker arrays: once its dispatcher is gone, workers still pending would only
    start to find no one to ask."""
    path = run_dir(name) / "submissions.json"
    for submission in json.loads(path.read_text()) if path.exists() else []:
        if "workers" in submission:  # not a --local launch
            subprocess.run(["bkill", submission["workers"]], capture_output=True)


# --- commands ----------------------------------------------------------------------------------------


def submit_zoo(name, local=False, queue="gsla-cpu"):
    """Builds a zoo's graphs, then its properties: here, or as two LSF jobs (properties after build)."""
    if local:
        write_zoo_graphs(name)
        compute_zoo_properties(name)
        return
    directory = zoo_dir(name)
    build = _bsub(directory, f"{name}_build", f"build-zoo {name}", queue, JOB_MEMORY_MB)
    properties = _bsub(directory, f"{name}_properties", f"properties-zoo {name}", queue, JOB_MEMORY_MB,
                       wait=f"done({build})")
    _record_submission(directory, build=build, properties=properties)


def submit_run(name, workers, local=False, queue="gsla-cpu", memory_mb=WORKER_MEMORY_MB):
    """Starts a run on a built zoo: its dispatcher and `workers` workers. Local runs return the report."""
    zoo = zoo_dir(load_run(name)["zoo"])
    if not (zoo / "graphs.parquet").exists():
        raise FileNotFoundError(f"zoo {zoo.name} is not built: `python -m moran_graphs.hpc zoo {zoo.name}`")
    if (run_dir(name) / "results.jsonl").exists():
        raise FileExistsError(f"{name} has results already: use resume")
    return _launch(name, workers, local, queue, memory_mb)


def resume(name, workers, local=False, queue="gsla-cpu", memory_mb=WORKER_MEMORY_MB):
    """Continues a run whose dispatcher stopped: a new one hands out every run results.jsonl lacks."""
    if _live_status(name) is not None:
        raise RuntimeError(f"the dispatcher of {name} is still answering")
    return _launch(name, workers, local, queue, memory_mb)


def _launch(name, workers, local, queue, memory_mb):
    directory = run_dir(name)
    (directory / "logs").mkdir(parents=True, exist_ok=True)
    (directory / "dispatcher.json").unlink(missing_ok=True)  # a stale address would mislead the workers
    if not local:
        dispatcher_job = _bsub(directory, f"{name}_dispatcher", f"dispatcher {name}", queue, JOB_MEMORY_MB)
        workers_job = _bsub(directory, f"{name}_worker", f"worker {name}", queue, memory_mb, array=workers,
                            wait=f"started({dispatcher_job})")
        _record_submission(directory, dispatcher=dispatcher_job, workers=workers_job, n_workers=workers)
        return None
    _record_submission(directory, local=True, n_workers=workers)
    command = [sys.executable, "-u", "-m", "moran_graphs.hpc", "worker", name]
    processes = [subprocess.Popen(command, env={**os.environ, "LSB_JOBINDEX": str(index)})
                 for index in range(1, workers + 1)]
    try:
        finished = dispatcher(name, local=True, workers_alive=lambda: any(p.poll() is None for p in processes))
    finally:
        for process in processes:
            process.terminate()  # those still waiting for a block that will not come
            process.wait()
    if not finished:
        raise RuntimeError(f"{name} is incomplete: every worker exited (see their errors above)")
    return load_report(name)


def _live_status(name):
    """The dispatcher's progress, or None if no dispatcher is answering."""
    try:
        url, token = _address(name)
        with urlopen(f"{url}/status?token={token}", timeout=10) as response:
            return json.loads(response.read())
    except OSError:  # no address file, connection refused or timed out
        return None


def _dispatcher_state(name):
    """LSF state (PEND, RUN, DONE, EXIT) of the run's latest dispatcher job; None after a --local
    launch, before any launch, or on a computer without LSF."""
    path = run_dir(name) / "submissions.json"
    launches = json.loads(path.read_text()) if path.exists() else []
    if not launches or "dispatcher" not in launches[-1]:
        return None
    try:
        out = subprocess.run(["bjobs", "-noheader", "-o", "stat", launches[-1]["dispatcher"]],
                             capture_output=True, text=True)
    except FileNotFoundError:  # no bjobs here
        return None
    return out.stdout.strip() or None


def status(name):
    """One line: waiting in the LSF queue, running (with progress), done, or stopped."""
    live = _live_status(name)
    if live is not None:
        print(f"{name}: running, {live['runs_done']:,} of {live['runs_total']:,} runs "
              f"({live['runs_done'] / live['runs_total']:.1%}), {live['cells_done']:,} of {live['cells_total']:,} "
              f"cells done, {live['blocks_out']} blocks out, {live['workers_last_minute']} workers in the last "
              f"minute, {live['elapsed_seconds'] / 60:.0f} min elapsed")
        return
    run = load_run(name)
    total = cells(run, pd.read_parquet(zoo_dir(run["zoo"]) / "graphs.parquet"))["n_runs"].sum()
    done = sum(block["stop"] - block["start"] for block in _read_results(run_dir(name) / "results.jsonl")[0])
    verification = run_dir(name) / "report" / "verification.json"
    state = _dispatcher_state(name)
    if done == total and verification.exists():
        overall = json.loads(verification.read_text())["overall"]
        print(f"{name}: done, all {total:,} runs, verification {overall}; report in {verification.parent}")
    elif state == "PEND":
        print(f"{name}: waiting in the LSF queue for the dispatcher to start; {done:,} of {total:,} runs so far")
    elif state == "RUN":
        doing = "writing the report" if done == total else "the dispatcher is starting"
        print(f"{name}: {doing}; {done:,} of {total:,} runs")
    elif done == total:
        print(f"{name}: all {total:,} runs are in but there is no report: python -m moran_graphs.hpc finalize {name}")
    else:
        print(f"{name}: stopped with {done:,} of {total:,} runs: python -m moran_graphs.hpc resume {name} --workers K")


# --- dispatcher --------------------------------------------------------------------------------------


def dispatcher(name, local=False, workers_alive=None):
    """Serves a run until every cell is complete, then writes its report and returns True. Returns
    False, leaving the rest to `resume`, once no worker is left: `workers_alive()` turns False (local),
    or no block is out and no worker asked for IDLE_LIMIT seconds."""
    state = _Dispatcher(name)
    server = HTTPServer(("127.0.0.1" if local else "0.0.0.0", 0), _Handler)
    server.state, server.token = state, secrets.token_hex(16)
    server.timeout = 1  # handle_request returns at least every second, so the loop below keeps checking
    ip = "127.0.0.1" if local else socket.gethostbyname(socket.gethostname())
    _write_json(run_dir(name) / "dispatcher.json", {"ip": ip, "port": server.server_address[1], "token": server.token,
                                                   "host": socket.gethostname(), "pid": os.getpid()})
    _log(f"dispatcher of {name} at {ip}:{server.server_address[1]}: {json.dumps(state.status())}")
    last_log = time.time()
    try:
        while not state.complete():
            server.handle_request()
            state.expire()
            idle = not state.in_flight and time.time() - state.last_request > IDLE_LIMIT
            if idle or (workers_alive is not None and not workers_alive()):
                _log(f"no workers left, {name} is incomplete: {json.dumps(state.status())}; continue with resume")
                return False
            if time.time() - last_log > 60:
                _log(json.dumps(state.status()))
                last_log = time.time()
    finally:
        server.server_close()
        (run_dir(name) / "dispatcher.json").unlink(missing_ok=True)
        if not local:
            _kill_workers(name)
    _log(f"{name} complete: {json.dumps(state.status())}")
    finalize(name)
    return True


class _Handler(BaseHTTPRequestHandler):
    """POST /work: a worker hands in its last block and gets the next. GET /status: progress."""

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
    """What the dispatcher knows about a run. Per cell: the run ranges not yet handed out (todo), and
    the runs done with the seconds they took (for block sizes). Plus the blocks out (in_flight)."""

    def __init__(self, name):
        run = load_run(name)
        self.cells = cells(run, pd.read_parquet(zoo_dir(run["zoo"]) / "graphs.parquet"))
        self.cell_rows = self.cells.to_dict("records")
        self.engine = {key: run[key] for key in ("update_rule", "engine", "max_steps")}
        self.results = run_dir(name) / "results.jsonl"
        self.todo = {cell: [[0, int(row["n_runs"])]] for cell, row in enumerate(self.cell_rows)}
        self.runs_done = np.zeros(len(self.cells), dtype=np.int64)
        self.seconds = np.zeros(len(self.cells))
        self.last_size = np.ones(len(self.cells), dtype=np.int64)
        self.in_flight = {}  # block id -> {"cell", "block", "worker", "deadline"}
        self.next_id = 0
        self.worker_cell = {}
        self.waiting = set()
        self.last_seen = {}
        self.started = self.last_request = time.time()
        self._replay()
        # cells() lists the largest N first, and pop() takes from the end
        self.unstarted = [cell for cell in reversed(range(len(self.cells))) if self.runs_done[cell] == 0]

    def _replay(self):
        """Resume: the runs in results.jsonl are done; every other run of each cell is still to do."""
        blocks, partial = _read_results(self.results)
        if partial:  # drop the half-written line, so the next appended line starts on a line of its own
            text = self.results.read_text()
            self.results.write_text(text[:text.rfind("\n") + 1])
        done = defaultdict(list)
        for block in blocks:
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
        return not self.todo and not self.in_flight

    def answer(self, message):
        """A worker's request: record its finished block, then give it the next one, or tell it to
        wait (blocks are out that may need handing out again) or to stop."""
        worker = message["worker"]
        self.last_request = self.last_seen[worker] = time.time()
        if message.get("result"):
            self._accept(message["result"], worker, message.get("host", ""))
        self.expire()
        cell = self._choose(worker)
        if cell is not None:
            self.waiting.discard(worker)
            return {"block": self._issue(cell, worker)}
        if self.in_flight and (worker in self.waiting or len(self.waiting) < RESERVE_WORKERS):
            self.waiting.add(worker)
            return {"wait": 30}
        self.waiting.discard(worker)
        return {"stop": True}

    def _accept(self, result, worker, host):
        """Appends a finished block to results.jsonl. A block no longer out (it went out again after
        its deadline) is ignored: the other copy gives the same totals."""
        out = self.in_flight.pop(result["block_id"], None)
        if out is None:
            return
        block = out["block"]
        line = {"cell_idx": out["cell"], "start": block["start"], "stop": block["stop"], "worker": worker,
                "host": host, "seconds": result["seconds"], "received": time.time(),
                "rows": result["rows"], "hist": result["hist"], "extremes": result["extremes"]}
        with self.results.open("a") as file:
            file.write(json.dumps(line) + "\n")
        self._count(out["cell"], block["stop"] - block["start"], result["seconds"])

    def expire(self):
        """Puts the runs of blocks past their deadline back into their cell's todo, for another worker."""
        now = time.time()
        for block_id in [i for i, out in self.in_flight.items() if out["deadline"] < now]:
            out = self.in_flight.pop(block_id)
            block = out["block"]
            bisect.insort(self.todo.setdefault(out["cell"], []), [block["start"], block["stop"]])
            _log(f"block {block_id} (cell {out['cell']}, runs {block['start']} to {block['stop']}, worker "
                 f"{out['worker']}) passed its deadline: out again")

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
        block = {"id": self.next_id, "graph_idx": int(row["graph_idx"]), "n_nodes": int(row["n_nodes"]),
                 "r": float(row["r"]), "cell_seed": int(row["seed"]), "start": start, "stop": stop, **self.engine}
        self.in_flight[self.next_id] = {"cell": cell, "block": block, "worker": worker,
                                        "deadline": time.time() + max(MIN_DEADLINE, 10 * expected)}
        self.next_id += 1
        self.worker_cell[worker] = cell
        return block

    def status(self):
        now = time.time()
        return {"runs_done": int(self.runs_done.sum()), "runs_total": int(self.cells["n_runs"].sum()),
                "cells_done": int((self.runs_done == self.cells["n_runs"].to_numpy()).sum()),
                "cells_total": len(self.cells), "blocks_out": len(self.in_flight),
                "workers_last_minute": sum(now - seen < 60 for seen in self.last_seen.values()),
                "elapsed_seconds": round(now - self.started)}


def _read_results(path):
    """The blocks in results.jsonl, and whether its last line was half-written (a crash during the
    write): that line is left out. Any other bad line raises."""
    text = path.read_text() if path.exists() else ""
    complete = text[:text.rfind("\n") + 1]
    return [json.loads(line) for line in complete.splitlines()], len(complete) < len(text)


# --- worker ------------------------------------------------------------------------------------------


def _address(name, wait=0):
    """The live dispatcher's URL and token, waiting up to `wait` seconds for it to start."""
    path = run_dir(name) / "dispatcher.json"
    give_up = time.time() + wait
    while not path.exists() and time.time() < give_up:
        time.sleep(1)
    info = json.loads(path.read_text())
    return f"http://{info['ip']}:{info['port']}", info["token"]


def _ask(url, message):
    """POSTs a message to the dispatcher and returns its answer. Retries for 5 minutes (a busy or
    restarting dispatcher), then returns None."""
    body = json.dumps(message).encode()
    give_up = time.time() + 300
    while True:
        try:
            request = Request(f"{url}/work", data=body, headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except OSError:  # refused, timed out, or an HTTP error
            if time.time() > give_up:
                return None
            time.sleep(5)


def worker(name):
    """Asks the dispatcher for blocks and simulates them until it says stop. Returns 1 if the
    dispatcher stopped answering."""
    url, token = _address(name, wait=600)
    me = f"{os.environ.get('LSB_JOBID', 'local')}.{os.environ.get('LSB_JOBINDEX', os.getpid())}"
    host, zoo = socket.gethostname(), load_run(name)["zoo"]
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
        block = answer["block"]
        if block["graph_idx"] != graph_idx:  # a worker gets its cell's blocks in a row: keep the graph
            graph_idx, W = block["graph_idx"], read_graph(zoo, block["graph_idx"])
        result = {"block_id": block["id"], **run_block(W, block)}


def run_block(W, block):
    """Simulates one block: one engine call per start node (runs sorted by start node), then the
    block's exact totals (engine.summarize_block) and the seconds the engine took."""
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
    seconds = time.time() - started
    runs = {key: np.concatenate([part[key] for part in parts]) for key in ("outcome", "steps", "n_changes")}
    return {**summarize_block(start_nodes[order], runs["outcome"], runs["steps"], runs["n_changes"]),
            "seconds": seconds}


# --- report ------------------------------------------------------------------------------------------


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


def finalize(name):
    """Writes a run's report from results.jsonl alone: totals summed exactly per (cell, start node,
    outcome), then means, SDs and checks. Properties join if the zoo has them by now. Returns 1 if a
    check FAILed."""
    run = load_run(name)
    graphs = pd.read_parquet(zoo_dir(run["zoo"]) / "graphs.parquet")
    table = cells(run, graphs)
    graph_idx, r_value = table["graph_idx"].to_numpy(), table["r"].to_numpy()
    blocks, partial = _read_results(run_dir(name) / "results.jsonl")

    totals = defaultdict(lambda: [0] * 5)  # (cell, node, outcome): count, steps, steps^2, changes, changes^2
    hists = defaultdict(lambda: [0] * HIST_BINS)  # (cell, outcome)
    extremes = {}  # (cell, outcome): [min steps, max steps]
    ranges = defaultdict(list)  # cell: (start, stop) of its blocks
    for block in blocks:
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
    keys = ("cell_idx", "start", "stop", "worker", "host", "seconds", "received")
    _write_parquet(pd.DataFrame([{key: block[key] for key in keys} for block in blocks], columns=list(keys)),
                   report / "blocks.parquet")

    n_runs = table["n_runs"].to_numpy()
    bad = []
    for cell in range(len(table)):
        spans = sorted(ranges[cell])
        tiled = bool(spans) and [s for s, _ in spans] == [0] + [e for _, e in spans[:-1]] and spans[-1][1] == n_runs[cell]
        if not tiled or sum(by_cell[cell, code][0] for code in (FIXED, EXTINCT, CENSORED)) != n_runs[cell]:
            bad.append(cell)
    n_censored = sum(by_cell[cell, CENSORED][0] for cell in range(len(table)))
    checks = [
        _check(not bad, "runs", f"every cell has exactly its runs, each once ({n_runs.sum():,} runs)",
               f"{len(bad)} of {len(table)} cells miss runs or have some twice (first: {bad[:5]}): resume the run"),
        _check(not n_censored, "censored", "no run hit max_steps",
               f"{n_censored:,} runs hit max_steps={run['max_steps']:,} (censored, not extinct): those cells' "
               "mean times are biased low", level="WARN"),
        _check(not partial, "results", "results.jsonl ends with a whole line",
               "results.jsonl ends with half a line (a crash during a write); it was left out", level="WARN"),
    ]
    overall = next((level for level in ("FAIL", "WARN") if any(c["status"] == level for c in checks)), "OK")
    _write_json(report / "verification.json", {"overall": overall, "checks": checks})
    text = [f"VERIFICATION {name}: {overall}"] + [f"[{c['status']:<4}] {c['check']:<9} {c['message']}" for c in checks]
    (report / "verification.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    _write_json(report / "speed.json", _speed(blocks))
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


def load_report(name):
    """A finished run's report. Raises if finalize has not written it."""
    report = run_dir(name) / "report"
    if not (report / "verification.json").exists():
        raise FileNotFoundError(f"no report in {report}: python -m moran_graphs.hpc finalize {name}")
    return {"verification": json.loads((report / "verification.json").read_text()),
            "speed": json.loads((report / "speed.json").read_text()),
            **{table: pd.read_parquet(report / f"{table}.parquet") for table in ("results", "nodes", "histograms", "blocks")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("zoo", "run", "resume"):
        p = commands.add_parser(command)
        p.add_argument("name")
        p.add_argument("--local", action="store_true", help="run here instead of submitting LSF jobs")
        p.add_argument("--queue", default="gsla-cpu")
        if command != "zoo":
            p.add_argument("--workers", type=int, required=True)
            p.add_argument("--memory-mb", type=int, default=WORKER_MEMORY_MB, help="per worker")
    for command in ("status", "finalize", "build-zoo", "properties-zoo", "dispatcher", "worker"):
        commands.add_parser(command).add_argument("name")
    a = parser.parse_args()
    if a.command == "zoo":
        submit_zoo(a.name, a.local, a.queue)
    elif a.command == "run":
        submit_run(a.name, a.workers, a.local, a.queue, a.memory_mb)
    elif a.command == "resume":
        resume(a.name, a.workers, a.local, a.queue, a.memory_mb)
    elif a.command == "status":
        status(a.name)
    elif a.command == "finalize":
        sys.exit(finalize(a.name))
    elif a.command == "build-zoo":
        write_zoo_graphs(a.name)
    elif a.command == "properties-zoo":
        compute_zoo_properties(a.name)
    elif a.command == "dispatcher":
        sys.exit(0 if dispatcher(a.name) else 1)
    elif a.command == "worker":
        sys.exit(worker(a.name))


if __name__ == "__main__":
    main()
