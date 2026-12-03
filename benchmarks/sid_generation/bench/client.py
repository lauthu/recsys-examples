# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark one server process inside the container; standard library only.

    python3 -m bench.client --config /work/run_config.json --run round_1

Starts the server and, for each concurrency in turn (level_order), sends warmup
and then measured requests from a closed loop of that many clients (a new
loopback connection per request); checks every returned beam, splits each
request's latency into phases from the server's handler and step times
(timeline) and writes /work/<run>/result.json, with the server's full settings
and environment read once after the last concurrency's measured requests. In
the runs "profile" and "load_profile" the server runs under Nsight Systems, the
capture covers only the measured requests and the report is exported to SQLite
after the server exits: "profile" sends requests one at a time and the server
marks each request; "load_profile" keeps runs.profile_concurrency's requests in
flight (by default the largest concurrency's) and the server marks each
engine step.
"""

import argparse
import contextlib
import gc
import http.client
import math
import os
import signal
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench import catalog, engines
from bench.common import PHASES, PROFILES, Step, call, read_json, write_json
from bench.config import RunConfig, block_layout, load_concurrency

FIRST_ROUND = "round_1"  # the run whose beams the summary compares


def nsys(name):
    """Capture only between cudaProfilerStart/Stop; trace CUDA graph replays per node."""
    return (
        "nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none "
        "--capture-range=cudaProfilerApi --capture-range-end=stop "
        f"--cuda-graph-trace=node --force-overwrite=true --output /work/{name}/trace"
    ).split()


def export(name):
    return (
        "nsys export --type=sqlite --force-overwrite=true "
        f"--output /work/{name}/trace.sqlite /work/{name}/trace.nsys-rep"
    ).split()


def launch(adapter, config, port, profile, name="profile"):
    """Return (argv, env) for the server, pinned to the server CPUs. The image's
    engine settings (AMBIENT) are dropped: the server sees only the RunConfig's.
    profile is what the server marks ("requests" or "steps"), or empty."""
    argv, env = adapter.server(config, port, profile)
    inherited = {
        k: v for k, v in os.environ.items() if not k.startswith(adapter.ambient)
    }
    cpus = ",".join(map(str, config.resources.server_cpus))
    argv = ["taskset", "--cpu-list", cpus, *argv]
    return (nsys(name) + argv if profile else argv), {**inherited, **env}


def wait_ready(process, port, path, timeout=1800):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"server exited with {process.returncode}; see server.log"
            )
        try:
            if call(port, "GET", path, timeout=5).get("ready") is True:
                return
        except (OSError, RuntimeError, ValueError, http.client.HTTPException):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server not ready after {timeout} s; see server.log")


def send(port, path, body, timeout=120):
    """POST the inference request; (response, sent, replied) in perf_counter_ns, the clock the
    server records with: from JSON encoding through the parsed response."""
    start = time.perf_counter_ns()
    response = call(port, "POST", path, body, timeout)
    return response, start, time.perf_counter_ns()


def send_all(port, adapter, rows, workload, concurrency):
    """[(response, sent, replied)] in row order; each client sends its next row on
    a reply."""
    with ThreadPoolExecutor(concurrency) as clients:
        return list(
            clients.map(
                lambda row: send(
                    port, adapter.endpoint, adapter.payload(row, workload)
                ),
                rows,
            )
        )


def timeline(measured, timed, runtime, output_tokens):
    """Where each measured request's time went, and the level's engine steps.

    The client's send and reply times and the server's handler and step times
    share one clock, so a request's latency splits exactly into: outside the
    server's handler (client and HTTP), queue (handler start to the start of its
    first prefill step), prefill, decode (prefill end to its last step's end) and
    return (last step's end to the handler's return). A step that is still doing
    its bookkeeping after the handler returned ends the request at the return.
    Returns ({phase: [ms per request]}, [Step]).
    """
    handled, steps = runtime["requests"], runtime["steps"]
    by_request = {}
    for step in steps:
        for rid in step["requests"]:
            by_request.setdefault(rid, []).append(step)
    phases = {name: [] for name in PHASES}
    for row, (_, sent, replied) in zip(measured, timed):
        rid = row["request_id"]
        mine = by_request.get(rid, [])
        prefill = [step for step in mine if step["kind"] == "prefill"]
        decode = len(mine) - len(prefill)
        if rid not in handled or not prefill or decode != output_tokens - 1:
            raise RuntimeError(
                f"{rid}: the server recorded {len(prefill)} prefill and {decode} "
                f"decode steps (expected at least 1 and {output_tokens - 1}) and "
                f"{'a' if rid in handled else 'no'} handler time"
            )
        started, returned = handled[rid]
        first = min(step["scheduled_ns"] for step in prefill)
        # A step can send its results before its own bookkeeping ends; the
        # request's phases end no later than its handler's return.
        prefilled = min(max(step["finished_ns"] for step in prefill), returned)
        finished = min(max(step["finished_ns"] for step in mine), returned)
        spans = {
            "outside": (replied - sent) - (returned - started),
            "queue": first - started,
            "prefill": prefilled - first,
            "decode": finished - prefilled,
            "return": returned - finished,
        }
        if min(spans.values()) < 0:
            raise RuntimeError(f"{rid}: the client and server times disagree: {spans}")
        for name, ns in spans.items():
            phases[name].append(ns / 1e6)
    level_steps = [
        Step(
            kind=step["kind"],
            requests=len(step["requests"]),
            rows=step["rows"],
            tokens=step["tokens"],
            schedule_ms=(step["launched_ns"] - step["scheduled_ns"]) / 1e6,
            ms=(step["finished_ns"] - step["scheduled_ns"]) / 1e6,
        )
        for step in steps
    ]
    return phases, level_steps


def check(result, workload, vocab_size, width=None):
    """Beam count, tokens and scores, in descending score order."""
    width = workload.beam_width if width is None else width
    if len(result) != width:
        raise ValueError(f"{len(result)} beams, expected {width}")
    for tokens, score in result:
        if len(tokens) != workload.output_tokens or any(
            type(t) is not int or not 0 <= t < vocab_size for t in tokens
        ):
            raise ValueError(f"invalid beam tokens {tokens}")
        if not math.isfinite(score):
            raise ValueError("non-finite beam score")
    if len({tuple(tokens) for tokens, _ in result}) != len(result):
        raise ValueError("duplicate beams")
    if any(b[1] > a[1] for a, b in zip(result, result[1:])):
        raise ValueError("beams are not sorted by descending score")


def stop(process, pid, profile):
    """Stop the server; under Nsight, stop only the app so nsys can write its report."""
    if process.poll() is None and profile and pid:
        try:
            os.kill(pid, signal.SIGTERM)
            process.wait(timeout=300)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def machine():
    query = "nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader"
    gpu = subprocess.run(query.split(), capture_output=True, text=True, check=True)
    name, uuid, driver = (
        part.strip() for part in gpu.stdout.splitlines()[0].split(",")
    )
    with open("/proc/cpuinfo") as stream:
        cpus = [line.split(":")[1].strip() for line in stream if "model name" in line]
    cpu = cpus[0] if cpus else "unknown"
    return {"gpu": name, "gpu_uuid": uuid, "driver": driver, "cpu": cpu}


def validate(adapter, config, row, response, paths, runtime):
    """Check one response; with a catalog, every beam must be a catalog item.
    `runtime` is the server's /pilot/runtime snapshot taken after the reply."""
    result = adapter.beams(response, row["request_id"], runtime)
    check(
        result,
        config.workload,
        config.vocab_size,
        width=config.workload.width_of(row["request_id"]),
    )
    if (
        paths is not None
        and not adapter.is_ordinary(config.workload, row["request_id"])
        and catalog.outside(result, paths)
    ):
        raise ValueError(f"{row['request_id']}: returned beams outside the catalog")
    return result


def check_server(adapter, config, port, runtime):
    """The server must hold its weights in the scenario's dtype and hold the
    managed catalog."""
    dtype = config.scenario.model.dtype
    if runtime["dtype"] != dtype:
        raise RuntimeError(
            f"the server holds {runtime['dtype']} weights, not the scenario's {dtype}"
        )
    if config.catalog_items is not None:
        status = adapter.catalog_status(port, runtime)
        catalog.check_status(
            status, source=adapter.catalog_source, items=config.catalog_items
        )


def level_blocks(rows, config):
    """{concurrency: its requests}: workload.json holds one block per
    concurrency, in order (bench.config.make_workload)."""
    size, levels = block_layout(config.scenario)[1], config.workload.levels
    return {k: rows[i * size : (i + 1) * size] for i, k in enumerate(levels)}


def level_order(levels, name, load=None):
    """The concurrency values in the order run `name` measures them. round_i
    rotates them by i - 1, so none always runs first. The run "profile" sends one
    request at a time, because its trace attributes GPU time per request;
    "load_profile" measures concurrency `load` (by default the largest),
    attributing GPU time per step."""
    if name == "profile":
        return [1]
    if name == "load_profile":
        return [load or max(levels)]
    shift = (int(name.rsplit("_", 1)[1]) - 1) % len(levels)
    return levels[shift:] + levels[:shift]


def warm_up(adapter, config, port, rows, concurrency, paths):
    """Send one concurrency's unmeasured requests and check their replies and
    the server; returns the server's runtime before the measured requests."""
    warm = send_all(port, adapter, rows, config.workload, concurrency)
    # Also takes the warmups' request and step times, which are dropped.
    before = call(port, "GET", "/pilot/runtime")
    for row, (response, *_) in zip(rows, warm):
        validate(adapter, config, row, response, paths, before)
    check_server(adapter, config, port, before)
    return before


def measure(adapter, config, port, rows, concurrency, profile, paths, before):
    """Send one concurrency's measured requests and check every reply.

    Returns (the level's record, the server's runtime after it, its counters
    over the measured requests, the beams of each request). The replies exist
    only inside this function, so freeing them never falls into a timed
    interval.
    """
    workload = config.workload
    # A collection in this process pauses every request in flight, so none
    # runs while they are timed: wide-beam replies hold many objects.
    gc.collect()
    if profile:
        adapter.profile(config, port, start=True)
    gc.disable()
    try:
        timed = send_all(port, adapter, rows, workload, concurrency)
    except BaseException:
        if profile:  # close the capture; the request's error is the one to report
            with contextlib.suppress(Exception):
                adapter.profile(config, port, start=False)
        raise
    finally:
        gc.enable()
    if profile:
        adapter.profile(config, port, start=False)
    after = call(port, "GET", "/pilot/runtime")
    # Counters cover only measured requests: warmups fall between snapshots.
    counters = {
        key: value - before["counters"].get(key, 0)
        for key, value in after["counters"].items()
        if value is not None
    }
    # Output checks run after timing so they never delay the next request.
    beams = {
        row["request_id"]: validate(adapter, config, row, response, paths, after)
        for row, (response, *_) in zip(rows, timed)
    }
    phases, steps = timeline(rows, timed, after, workload.output_tokens)
    del after["requests"], after["steps"]  # kept per level, not in runtime
    sent, replied = zip(*((sent, replied) for _, sent, replied in timed))
    level = {
        "concurrency": concurrency,
        "latency_ms": [(end - start) / 1e6 for start, end in zip(sent, replied)],
        "duration_s": (max(replied) - min(sent)) / 1e9,  # first send to last reply
        "phases_ms": phases,
        "steps": steps,
    }
    return level, after, counters, beams


def run(config, name, work=Path("/work")):
    directory = work / name
    directory.mkdir(parents=True, exist_ok=True)
    adapter, workload = engines.get(config.solution.engine), config.workload
    runs = config.scenario.runs
    profile = name in PROFILES  # under Nsight Systems
    start_row = block_layout(config.scenario)[0]  # each block's first measured row
    blocks = level_blocks(read_json(work / "workload.json"), config)
    mode = PROFILES.get(name, "")
    count = runs.profile_requests if profile else runs.requests
    load = load_concurrency(config.scenario)
    if mode == "steps":  # each client sends profile_requests, as far as the block goes
        count = min(load * count, max(runs.requests, runs.profile_requests))
    paths = None
    if config.catalog_items is not None:
        data = (work / "catalog.jsonl").read_bytes()
        shape = dict(
            output_tokens=workload.output_tokens, beam_width=workload.beam_width
        )
        paths, _ = catalog.parse(
            data,
            **shape,
            vocab_size=config.vocab_size,
            frontier=adapter.catalog_frontier,
        )
    order = level_order(workload.levels, name, load)
    result = {"run": name, "profile": profile, "order": order, "levels": []}
    result.update(machine())
    if profile:
        result["nsys"] = subprocess.run(
            ["nsys", "--version"], capture_output=True, text=True
        ).stdout.strip()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    argv, env = launch(adapter, config, port, mode, name)
    pid = None
    # The summary compares engines by the first round's beams, so only that run
    # keeps them; every run checks and counts them.
    keep_beams = name == FIRST_ROUND
    with (directory / "server.log").open("w") as log:
        options = {"stdout": log, "stderr": subprocess.STDOUT, "env": env}
        process = subprocess.Popen(argv, start_new_session=True, **options)
    try:
        wait_ready(process, port, adapter.ready)
        result["server_gc_frozen"] = adapter.freeze_gc(config, port)
        os.sched_setaffinity(0, config.resources.client_cpus)  # threads inherit it
        counters, outputs = {}, {}
        beam_requests = catalog_beams = 0
        for concurrency in order:
            # Each concurrency sends its own requests; the run "profile", the first's.
            first_block = blocks[workload.levels[0]]
            rows = first_block if mode == "requests" else blocks[concurrency]
            warmups = runs.warmups_at(concurrency)
            before = warm_up(adapter, config, port, rows[:warmups], concurrency, paths)
            pid = before["pid"]
            measured = rows[start_row : start_row + count]
            level, after, delta, beams = measure(
                adapter, config, port, measured, concurrency, profile, paths, before
            )
            result["levels"].append({**level, "warmups": warmups})
            for key, value in delta.items():
                counters[key] = counters.get(key, 0) + value
            for rid in beams:
                if not adapter.is_ordinary(workload, rid):
                    beam_requests += 1
                    catalog_beams += workload.width_of(rid)
            if keep_beams:
                outputs[str(concurrency)] = beams
        # Once, after timing: the server's full settings and its environment.
        server_config = call(port, "GET", "/pilot/config")
        adapter.check_counters(config, counters, beam_requests)
        result.update(runtime=after, counters=counters)
        result["catalog_beams"] = catalog_beams if paths is not None else None
        result.update(config=server_config, server_command=argv)
    finally:
        stop(process, pid, profile)
    if profile:
        subprocess.run(export(name), check=True)
    write_json(directory / "result.json", result)
    if keep_beams:  # compact because they are large
        write_json(directory / "outputs.json", outputs, indent=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run(RunConfig.read(args.config), args.run)


if __name__ == "__main__":
    main()
