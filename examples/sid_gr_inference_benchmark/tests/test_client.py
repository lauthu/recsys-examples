# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import dataclasses
import gc
import json
import os
import socket
import subprocess
import sys
import types

import pytest
from bench import client, engines
from bench.common import read_json, write_json
from bench.config import RunConfig, make_workload
from tests.fixtures import RUNS, WORKLOAD, run_config

PATHS = [[1000 + a, 2000, 3000] for a in range(4)]
# Answers like a SID-GR server with the benchmark wrapper; SGLang's native
# profile endpoints answer with plain text.
FAKE_SERVER = """
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port, mode, paths = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
served, in_flight, lock = [0], [0, 0], threading.Lock()  # in flight: [now, max]
seen = set()  # a request ID sent twice fails, as a server could answer it from memory
records = {"requests": {}, "steps": []}  # handler and step times until /pilot/runtime


def step(kind, rid, rows):
    now = time.perf_counter_ns()
    if mode == "slow" and kind == "decode":
        time.sleep(0.01)
    return {"kind": kind, "requests": [rid], "rows": rows, "tokens": 4,
            "scheduled_ns": now, "launched_ns": now, "finished_ns": time.perf_counter_ns()}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value):
        body = value.encode() if isinstance(value, str) else json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        counters = {"prefill.graph_replays": served[0], "decode.graph_replays": 2 * served[0],
                    "decode.eager_fallbacks": None,
                    "prefill.graph_captures": served[0] if mode == "captures" else 0}
        catalog = {"source": "/work/catalog.jsonl", "item_count": len(paths)}
        source = "/source/examples/sid-gr-inference/src/gr_inference"
        if mode == "installed":  # an engine copy in the image, not the mounted one
            source = "/usr/local/lib/python3.12/dist-packages/gr_inference"
        runtime = {"pid": os.getpid(), "counters": counters, "max_in_flight": in_flight[1],
                   "dtype": "bfloat16", "gr_inference": source, "beam_selection": None}
        if self.path == "/pilot/runtime":
            with lock:
                runtime.update(requests=dict(records["requests"]), steps=list(records["steps"]))
                records["requests"].clear()
                records["steps"].clear()
        config = {"source": "build_info", "settings": {"beam_width": 4},
                  "environment": {"GR_X": "1"}}
        self.reply({"/ready": {"ready": True}, "/catalog/status": {"catalog": catalog},
                    "/pilot/runtime": runtime, "/pilot/config": config}[self.path])

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"null")
        if self.path in ("/start_profile", "/stop_profile"):
            if mode == "admin" and (
                self.headers.get("Authorization") != "Bearer local-test-only"
                or (self.path == "/start_profile" and (
                    self.headers.get("Content-Type") != "application/json"
                    or request != {"activities": ["CUDA_PROFILER"]}
                ))
            ):
                self.send_response(403)
                self.end_headers()
                return
            return self.reply("Start profiling.\\n")
        if self.path == "/freeze_gc":
            return self.reply("Garbage collection frozen.\\n")
        if self.path.startswith("/pilot/profile/"):
            return self.reply({"capturing": self.path.endswith("start")})
        started = time.perf_counter_ns()
        if request["rid"] in seen:
            self.send_response(409)
            self.end_headers()
            return
        seen.add(request["rid"])
        with lock:
            served[0] += 1
            in_flight[0] += 1
            in_flight[1] = max(in_flight)
        if mode == "slow":
            time.sleep(0.2)
        decode = request["sampling_params"]["max_new_tokens"] - 1
        steps = [step("prefill", request["rid"], 1)]
        steps += [step("decode", request["rid"], 4) for _ in range(decode)]
        with lock:
            in_flight[0] -= 1
            if mode != "no_steps":
                records["steps"].extend(steps)
            records["requests"][request["rid"]] = [started, time.perf_counter_ns()]
        beams = [{"output_ids": p, "meta_info": {"sequence_score": -float(i)}}
                 for i, p in enumerate(paths[: request["sampling_params"]["n"]])]
        if mode == "duplicate":
            beams[1] = beams[0]
        self.reply({"meta_info": {"request_id": request["rid"], "beam_results": beams}})


ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def fake_server(tmp_path, port, mode="valid"):
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER)
    return [sys.executable, str(script), str(port), mode, json.dumps(PATHS)]


def run_fake(
    tmp_path,
    monkeypatch,
    mode="valid",
    concurrency=1,
    dtype="bfloat16",
    name="round_1",
    profile=False,
    profile_concurrency=None,
):
    rows = [{"item_id": i, "token_ids": p} for i, p in enumerate(PATHS)]
    (tmp_path / "catalog.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    cpus = sorted(os.sched_getaffinity(0))  # CPUs this job has
    config = run_config(
        workload=dataclasses.replace(WORKLOAD, concurrency=concurrency),
        dtype=dtype,
        server_cpus=cpus[:1],
        client_cpus=cpus[1:],
        catalog_items=len(PATHS),
        runs=dataclasses.replace(RUNS, profile_concurrency=profile_concurrency),
    )
    # One block per concurrency: 2 warmups per client of the largest, then 3
    # measured requests.
    rows = make_workload(config.scenario, {"vocab_size": 5000})
    write_json(tmp_path / "workload.json", rows)
    monkeypatch.setattr(
        engines.get("sid-gr"),
        "server",
        lambda config, port, profile: (
            fake_server(tmp_path, port, mode),
            dict(os.environ),
        ),
    )
    monkeypatch.setattr(
        client, "machine", lambda: {"gpu": "G", "driver": "D", "cpu": "C"}
    )
    try:
        client.run(config, name, profile, work=tmp_path)
    finally:
        os.sched_setaffinity(0, cpus)  # the client pinned this process
    return read_json(tmp_path / name / "result.json")


def test_the_client_gc_does_not_run_while_requests_are_timed(tmp_path, monkeypatch):
    real, enabled = client.send_all, []

    def send_all(*args, **kwargs):
        enabled.append(gc.isenabled())
        return real(*args, **kwargs)

    monkeypatch.setattr(client, "send_all", send_all)
    result = run_fake(tmp_path, monkeypatch)
    # The warmups, then the measured requests; the GC runs again after timing.
    assert enabled == [True, False] and gc.isenabled()
    assert result["server_gc_frozen"] is False  # SID-GR has no GC to freeze


def test_a_round_measures_checks_and_counts(tmp_path, monkeypatch):
    result = run_fake(tmp_path, monkeypatch)
    (level,) = result["levels"]
    assert level["concurrency"] == 1 and result["order"] == [1]
    assert len(level["latency_ms"]) == 3 and all(ms > 0 for ms in level["latency_ms"])
    # Counters cover only the measured requests; a disabled runner (None) has no delta.
    assert result["counters"] == {
        "prefill.graph_replays": 3,
        "decode.graph_replays": 6,
        "prefill.graph_captures": 0,
    }
    assert result["catalog_beams"] == 12 and result["gpu"] == "G"
    # The server's own settings and environment, and how it was started.
    assert result["config"]["settings"] == {"beam_width": 4}
    assert result["config"]["environment"] == {"GR_X": "1"}
    assert result["server_command"][:2] == ["taskset", "--cpu-list"]
    # Every measured request's validated beams are kept for the summary.
    outputs = read_json(tmp_path / "round_1/outputs.json")["1"]
    assert sorted(outputs) == ["request-2", "request-3", "request-4"]
    assert outputs["request-2"][1] == [PATHS[1], -1.0]
    assert "outputs" not in result


def test_the_adapter_checks_the_counters_against_the_run_config(tmp_path, monkeypatch):
    # The server's own configuration, read after the measured requests, must not
    # take the RunConfig's place.
    seen = []
    adapter = engines.get("sid-gr")
    monkeypatch.setattr(adapter, "check_counters", lambda *args: seen.append(args))
    result = run_fake(tmp_path, monkeypatch)
    ((config, counters, requests, runtime),) = seen
    assert isinstance(config, RunConfig) and config.catalog_items == len(PATHS)
    assert requests == 3 and counters == result["counters"]
    assert result["config"]["settings"] == {"beam_width": 4}


def test_clients_keep_concurrency_requests_in_flight(tmp_path, monkeypatch):
    result = run_fake(tmp_path, monkeypatch, mode="slow", concurrency=3)
    assert result["order"] == [3] and result["runtime"]["max_in_flight"] == 3
    assert len(result["levels"][0]["latency_ms"]) == 3
    # Responses stay with their requests whatever order they finish in.
    outputs = read_json(tmp_path / "round_1/outputs.json")["3"]
    assert sorted(outputs) == ["request-6", "request-7", "request-8"]


def test_each_level_is_measured_in_turn_without_warmups(tmp_path, monkeypatch):
    levels = [1, 2, 3]
    result = run_fake(tmp_path, monkeypatch, concurrency=levels, name="round_2")
    # round_2 starts at the second concurrency, so none always runs first.
    assert result["order"] == [2, 3, 1]
    assert [level["concurrency"] for level in result["levels"]] == [2, 3, 1]
    assert all(len(level["latency_ms"]) == 3 for level in result["levels"])
    # Every client sends 2 warmups first, so concurrency k runs full before measuring.
    assert [level["warmups"] for level in result["levels"]] == [4, 6, 2]
    # Each level's warmups fall between snapshots: 3 levels x 3 measured requests.
    assert result["counters"]["prefill.graph_replays"] == 9
    assert result["catalog_beams"] == 3 * 3 * 4
    # Each level sends its own block of requests; the fake server rejects repeats.
    outputs = read_json(tmp_path / "round_2/outputs.json")
    # Blocks of 9: 6 warmup rows (enough for concurrency 3), then 3 measured.
    assert sorted(outputs["1"]) == ["request-6", "request-7", "request-8"]
    assert sorted(outputs["2"]) == ["request-15", "request-16", "request-17"]
    assert sorted(outputs["3"]) == ["request-24", "request-25", "request-26"]


def test_each_latency_splits_into_phases_from_the_server_times(tmp_path, monkeypatch):
    result = run_fake(tmp_path, monkeypatch, mode="slow")
    (level,) = result["levels"]
    phases = level["phases_ms"]
    assert list(phases) == ["outside", "queue", "prefill", "decode", "return"]
    for i, latency in enumerate(level["latency_ms"]):
        assert sum(phases[name][i] for name in phases) == pytest.approx(latency)
        assert phases["decode"][i] >= 20  # two decode steps of 10 ms each
    # The measured requests' steps only: 3 requests x (1 prefill + 2 decode).
    kinds = [step[0] for step in level["steps"]]
    assert kinds == ["prefill", "decode", "decode"] * 3
    assert level["steps"][1][:4] == ["decode", 1, 4, 4]  # kind, requests, rows, tokens
    assert all(ms >= 10 for *_, ms in level["steps"][1:3])
    # The records stay out of the runtime snapshot.
    assert "steps" not in result["runtime"] and "requests" not in result["runtime"]


def test_missing_step_times_fail_the_run(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="recorded 0 prefill and 0 decode steps"):
        run_fake(tmp_path, monkeypatch, mode="no_steps")


def test_client_and_server_times_must_agree():
    step = {"requests": ["r"], "rows": 1, "tokens": 4}
    runtime = {
        "requests": {"r": [100, 900]},
        "steps": [
            {
                **step,
                "kind": "prefill",
                "scheduled_ns": 200,
                "launched_ns": 250,
                "finished_ns": 400,
            },
            {
                **step,
                "kind": "decode",
                "scheduled_ns": 450,
                "launched_ns": 460,
                "finished_ns": 800,
            },
        ],
    }
    measured = [{"request_id": "r"}]
    phases, steps = client.timeline(measured, [(None, 50, 1000)], runtime, 2)
    expected = {
        "outside": 1.5e-4,
        "queue": 1e-4,
        "prefill": 2e-4,
        "decode": 4e-4,
        "return": 1e-4,
    }
    assert phases == {name: [pytest.approx(ms)] for name, ms in expected.items()}
    assert steps[0] == ["prefill", 1, 1, 4, 5e-5, 2e-4]
    # A reply before the handler returned cannot happen on one clock.
    with pytest.raises(RuntimeError, match="times disagree"):
        client.timeline(measured, [(None, 50, 800)], runtime, 2)


def test_level_order_rotates_between_rounds():
    levels = [1, 2, 4]
    assert client.level_order(levels, "round_1") == [1, 2, 4]
    assert client.level_order(levels, "round_2") == [2, 4, 1]
    assert client.level_order(levels, "round_3") == [4, 1, 2]
    assert client.level_order(levels, "round_4") == [1, 2, 4]
    assert client.level_order(levels, "profile") == [1]
    assert client.level_order(levels, "load_profile") == [4]
    assert client.level_order(levels, "load_profile", 2) == [2]


def test_sid_gr_fails_when_it_captures_prefill_graphs_while_measured(
    tmp_path, monkeypatch
):
    with pytest.raises(RuntimeError, match="captured 3 prefill CUDA graphs"):
        run_fake(tmp_path, monkeypatch, mode="captures")


def test_invalid_beams_fail_the_run(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="duplicate beams"):
        run_fake(tmp_path, monkeypatch, mode="duplicate")


def test_near_tied_beams_may_be_out_of_order_by_the_engines_tolerance():
    """gr-inference-internal orders beams within 2e-5 of each other by token path."""
    workload = types.SimpleNamespace(beam_width=2, output_tokens=1)
    tolerance = engines.get("gr-inference-internal").score_order_tolerance
    near = [([1], -1.00001), ([2], -1.000001)]
    client.check(near, workload, 10, tolerance)
    with pytest.raises(ValueError, match="not sorted by descending score"):
        client.check(near, workload, 10, engines.get("sid-gr").score_order_tolerance)
    with pytest.raises(ValueError, match="not sorted by descending score"):
        client.check([([1], -1.0001), ([2], -1.0)], workload, 10, tolerance)


def test_a_server_importing_another_copy_of_the_engine_fails_the_run(
    tmp_path, monkeypatch
):
    with pytest.raises(RuntimeError, match="not the mounted SID-GR"):
        run_fake(tmp_path, monkeypatch, mode="installed")


def test_gr_inference_internal_fails_without_its_beam_selection_extension():
    adapter = engines.get("gr-inference-internal")
    built = {"loaded": True, "failed": False, "error": None, "build": "jit"}
    adapter.check_counters(None, {}, 4, {"beam_selection": built})
    failed = {**built, "loaded": False, "failed": True, "error": "OSError: no nvcc"}
    with pytest.raises(RuntimeError, match="did not build: OSError: no nvcc"):
        adapter.check_counters(None, {}, 4, {"beam_selection": failed})
    with pytest.raises(RuntimeError, match="has no beam-selection CUDA extension"):
        adapter.check_counters(None, {}, 4, {"beam_selection": None})
    with pytest.raises(RuntimeError, match="captured 2 decode CUDA graphs"):
        adapter.check_counters(
            None, {"decode.graph_captures": 2}, 4, {"beam_selection": built}
        )


def test_weights_in_another_dtype_than_the_scenario_fail_the_run(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="holds bfloat16 weights"):
        run_fake(tmp_path, monkeypatch, dtype="float16")


def test_the_server_sees_the_run_config_settings_not_the_image_ones(monkeypatch):
    monkeypatch.setenv("SGLANG_FROM_IMAGE", "1")
    monkeypatch.setenv("BENCH_KEPT", "1")
    config = run_config("sglang", env={"SGLANG_X": "2"})
    argv, env = client.launch(engines.get("sglang"), config, 8000, profile=False)
    assert argv[:3] == ["taskset", "--cpu-list", "4,5"]
    assert "SGLANG_FROM_IMAGE" not in env and env["BENCH_KEPT"] == "1"
    assert env["SGLANG_X"] == "2" and env["OMP_NUM_THREADS"] == "2"


def test_profile_control_accepts_sglang_plain_text(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen(fake_server(tmp_path, port))
    try:
        client.wait_ready(server, port, "/ready", timeout=30)
        for engine in ("sid-gr", "vedantjh2-sglang"):
            for start in (True, False):
                engines.get(engine).profile(run_config(engine), port, start)
    finally:
        server.kill()
        server.wait()


@pytest.mark.parametrize(
    "setting,environment,allowed",
    [
        ("local-test-only", None, True),
        (None, "local-test-only", True),
        ("local-test-only", "wrong-key", True),
        ("wrong-key", "local-test-only", False),
        (None, None, False),
    ],
)
def test_sglang_profile_uses_run_config_admin_key(
    tmp_path, monkeypatch, setting, environment, allowed
):
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "local-test-only")
    config = run_config(
        "vedantjh2-sglang",
        env={"SGLANG_ADMIN_API_KEY": environment} if environment else {},
    )
    if setting:
        config.solution.server_settings["admin_api_key"] = setting
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen(fake_server(tmp_path, port, "admin"))
    try:
        client.wait_ready(server, port, "/ready", timeout=30)
        for start in (True, False):
            if allowed:
                engines.get("vedantjh2-sglang").profile(config, port, start)
            else:
                with pytest.raises(RuntimeError, match="HTTP 403"):
                    engines.get("vedantjh2-sglang").profile(config, port, start)
    finally:
        server.kill()
        server.wait()


@pytest.mark.parametrize(
    "answer, frozen",
    [(None, True), ("HTTP 404 b'Not Found'", False), ("HTTP 500 b'boom'", None)],
)
def test_sglang_server_gc_is_frozen_once_ready(monkeypatch, answer, frozen):
    """SGLang's own startup freeze fails under skip_server_warmup, so the client
    posts /freeze_gc, with the run config's admin key; only a server without the
    endpoint may skip it."""
    sent = []

    def call(port, method, path, body=None, timeout=60, text=False, headers=None):
        sent.append((method, path, headers))
        if answer is not None:
            raise RuntimeError(f"{method} {path}: {answer}")
        return b"Garbage collection frozen.\n"

    monkeypatch.setattr("bench.engines.sglang.call", call)
    adapter = engines.get("vedantjh2-sglang")
    config = types.SimpleNamespace(
        solution=types.SimpleNamespace(
            server_settings={"admin_api_key": "local"}, env={}
        )
    )
    if frozen is None:
        with pytest.raises(RuntimeError, match="HTTP 500"):
            adapter.freeze_gc(config, 8000)
    else:
        assert adapter.freeze_gc(config, 8000) is frozen
    assert sent == [("POST", "/freeze_gc", {"Authorization": "Bearer local"})]
    assert engines.get("sid-gr").freeze_gc(config, 8000) is False


def test_sglang_scores_are_converted_to_cumulative_logprob():
    beam = {"output_ids": [1, 2, 3], "meta_info": {"sequence_score": -0.5}}
    response = {"meta_info": {"id": "r", "beam_results": [beam]}}
    adapter = engines.get("vedantjh2-sglang")
    assert adapter.beams(response, "r") == [([1, 2, 3], -1.5)]
    with pytest.raises(ValueError, match="does not belong"):
        adapter.beams(response, "other")


VEDANTJH2_CASES = [
    ("false", {}, None),
    (
        "true",
        {
            "forward.decode.graph": 0,
            "forward.decode.eager": 8,
            "vedantjh2.shared_attention": 224,
        },
        None,
    ),
    # Unset, the engine's default width can still capture graphs.
    ("true", {"vedantjh2.shared_attention": 224}, "replayed CUDA graphs although"),
    (
        "true",
        {
            "forward.decode.graph": 0,
            "forward.decode.eager": 8,
            "vedantjh2.shared_attention": 7,
        },
        "every eager decode forward",
    ),
    ("false", {"vedantjh2.shared_attention": 1}, "disabled"),
    ("false", {"vedantjh2.exact_normalizer": 7}, "normalizer"),
    ("false", {"vedantjh2.device_history": 3}, "device history"),
]


@pytest.mark.parametrize("shared, changes, message", VEDANTJH2_CASES)
def test_vedantjh2_checks(shared, changes, message):
    counters = {
        "forward.decode.graph": 8,
        "forward.decode.eager": 0,
        "vedantjh2.compact_decode": 8,
        "vedantjh2.exact_normalizer": 8,
        "vedantjh2.device_history": 4,
        "vedantjh2.shared_attention": 0,
        **changes,
    }
    env = {"SGLANG_BEAM_SHARED_CONTEXT_ATTENTION": shared}
    config = run_config("vedantjh2-sglang", env=env, catalog_items=256)
    adapter = engines.get("vedantjh2-sglang")
    if message is None:
        adapter.check_counters(config, counters, 4, {"length_penalty": 1.0})
    else:
        with pytest.raises(RuntimeError, match=message):
            adapter.check_counters(config, counters, 4, {"length_penalty": 1.0})
    with pytest.raises(RuntimeError, match="length penalty"):
        adapter.check_counters(config, counters, 4, {"length_penalty": 0.5})


@pytest.mark.parametrize("normalizer, message", [(0, None), (8, "ran although")])
def test_vedantjh2_codebook_normalization_skips_the_full_normalizer(
    normalizer, message
):
    counters = {
        "forward.decode.graph": 8,
        "forward.decode.eager": 0,
        "vedantjh2.compact_decode": 8,
        "vedantjh2.exact_normalizer": normalizer,
        "vedantjh2.device_history": 4,
        "vedantjh2.shared_attention": 0,
    }
    env = {"SGLANG_BEAM_TRIE_TOPK_LOGPROB": "true"}
    config = run_config("vedantjh2-sglang", env=env, catalog_items=256)
    check = engines.get("vedantjh2-sglang").check_counters
    if message is None:
        check(config, counters, 4, {"length_penalty": 1.0})
    else:
        with pytest.raises(RuntimeError, match=message):
            check(config, counters, 4, {"length_penalty": 1.0})


DENSE_HEAD = {"SGLANG_BEAM_TRIE_DENSE_HEAD": "true"}
SHARED_GRAPHS = {
    "SGLANG_BEAM_SHARED_CONTEXT_ATTENTION": "true",
    "SGLANG_BEAM_SHARED_CONTEXT_WIDTH": "4",
}
NO_TRIE_HEAD = {"vedantjh2.compact_decode": 0, "vedantjh2.exact_normalizer": 0}
VEDANTJH2_ABLATION_CASES = [
    (DENSE_HEAD, NO_TRIE_HEAD, None),
    (DENSE_HEAD, {"vedantjh2.exact_normalizer": 0}, "compact trie output head ran"),
    (DENSE_HEAD, {**NO_TRIE_HEAD, "vedantjh2.device_history": 3}, "device history"),
    (SHARED_GRAPHS, {}, None),
    (
        SHARED_GRAPHS,
        {
            "forward.decode.graph": 6,
            "forward.decode.eager": 2,
            "vedantjh2.shared_attention": 56,
        },
        None,
    ),
    (
        SHARED_GRAPHS,
        {"forward.decode.graph": 6, "forward.decode.eager": 2},
        "every eager decode forward",
    ),
    (SHARED_GRAPHS, {"forward.decode.graph": 0, "forward.decode.eager": 8}, "replayed"),
]


@pytest.mark.parametrize("replays", [0, 1])
def test_vedantjh2_mixed_widths_may_skip_fixed_width_graphs(replays):
    """With mixed widths, fixed-width graphs serve only steps whose requests all
    have that width; eager steps must still run shared-context attention."""
    counters = {
        "forward.decode.graph": replays,
        "forward.decode.eager": 8 - replays,
        "vedantjh2.compact_decode": 8,
        "vedantjh2.exact_normalizer": 8,
        "vedantjh2.device_history": 4,
        "vedantjh2.shared_attention": 28 * (8 - replays),
    }
    workload = dataclasses.replace(WORKLOAD, beam_widths=[2, 4])
    env = SHARED_GRAPHS
    config = run_config(
        "vedantjh2-sglang", env=env, workload=workload, catalog_items=256
    )
    check = engines.get("vedantjh2-sglang").check_counters
    check(config, counters, 4, {"length_penalty": 1.0})
    no_shared = {**counters, "vedantjh2.shared_attention": 0}
    with pytest.raises(RuntimeError, match="every eager decode forward"):
        check(config, no_shared, 4, {"length_penalty": 1.0})
    fixed = run_config("vedantjh2-sglang", env=env, catalog_items=256)
    if not replays:
        with pytest.raises(RuntimeError, match="no decode forward replayed"):
            check(fixed, counters, 4, {"length_penalty": 1.0})


@pytest.mark.parametrize("env, changes, message", VEDANTJH2_ABLATION_CASES)
def test_vedantjh2_dense_head_and_shared_context_graph_checks(env, changes, message):
    counters = {
        "forward.decode.graph": 8,
        "forward.decode.eager": 0,
        "vedantjh2.compact_decode": 8,
        "vedantjh2.exact_normalizer": 8,
        "vedantjh2.device_history": 4,
        "vedantjh2.shared_attention": 0,
        **changes,
    }
    config = run_config("vedantjh2-sglang", env=env, catalog_items=256)
    check = engines.get("vedantjh2-sglang").check_counters
    if message is None:
        check(config, counters, 4, {"length_penalty": 1.0})
    else:
        with pytest.raises(RuntimeError, match=message):
            check(config, counters, 4, {"length_penalty": 1.0})


@pytest.mark.parametrize(
    "name", ["vedantjh2.compact_decode", "vedantjh2.exact_normalizer", None]
)
def test_vedantjh2_without_a_catalog_must_not_run_the_trie_head(name):
    counters = {
        "forward.decode.graph": 8,
        "forward.decode.eager": 0,
        "vedantjh2.compact_decode": 0,
        "vedantjh2.exact_normalizer": 0,
        "vedantjh2.device_history": 0,
        "vedantjh2.shared_attention": 0,
    }
    env = {"SGLANG_BEAM_SHARED_CONTEXT_ATTENTION": "false"}
    config = run_config("vedantjh2-sglang", env=env)
    adapter = engines.get("vedantjh2-sglang")
    if name is None:
        adapter.check_counters(config, counters, 4, {"length_penalty": 1.0})
        return
    with pytest.raises(RuntimeError, match="trie output head ran without a catalog"):
        adapter.check_counters(
            config, {**counters, name: 8}, 4, {"length_penalty": 1.0}
        )


def test_public_sglang_uses_native_beam_width_and_checks_the_length_penalty():
    adapter = engines.get("sglang")
    row = {"request_id": "r", "input_ids": [1]}
    params = adapter.payload(row, WORKLOAD)["sampling_params"]
    assert params["beam_width"] == 4 and params["n"] == 4
    assert "use_beam_search" not in params
    adapter.check_counters({"env": {}}, {}, 1, {"length_penalty": 1.0})
    with pytest.raises(RuntimeError, match="length penalty"):
        adapter.check_counters({"env": {}}, {}, 1, {"length_penalty": 0.5})


@pytest.mark.parametrize(
    "concurrency, chosen, k", [([1, 3], None, 3), ([1, 2, 3], 2, 2)]
)
def test_the_load_profile_keeps_its_concurrency_in_flight(
    tmp_path, monkeypatch, concurrency, chosen, k
):
    monkeypatch.setattr(client, "nsys", lambda name: [])  # no Nsight here
    monkeypatch.setattr(client, "export", lambda name: ["true"])
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "nsys").write_text("#!/bin/sh\necho NVIDIA Nsight Systems version 0\n")
    (fake / "nsys").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    result = run_fake(
        tmp_path,
        monkeypatch,
        mode="slow",
        concurrency=concurrency,
        name="load_profile",
        profile=True,
        profile_concurrency=chosen,
    )
    # runs.profile_concurrency (by default the largest) with its own requests:
    # each of k clients sends profile_requests (1).
    assert result["order"] == [k] and result["runtime"]["max_in_flight"] == k
    (level,) = result["levels"]
    assert len(level["latency_ms"]) == k and len(level["steps"]) == 3 * k
    outputs = read_json(tmp_path / "load_profile/result.json")
    assert outputs["profile"] is True


def test_profiled_runs_tell_the_server_what_to_mark(monkeypatch):
    config = run_config("sglang")
    for name, marks in (("profile", "requests"), ("load_profile", "steps")):
        argv, env = client.launch(engines.get("sglang"), config, 8000, marks, name)
        assert argv[0] == "nsys" and f"/work/{name}/trace" in argv
        assert env["BENCH_PROFILE"] == marks
    argv, env = client.launch(engines.get("sglang"), config, 8000, "")
    assert argv[0] == "taskset" and env["BENCH_PROFILE"] == "0"
    assert client.level_order([1, 2, 4], "load_profile") == [4]


def test_a_step_may_end_after_the_handler_returned():
    """A step can send its results and then do bookkeeping; the request's decode
    ends at its handler's return, not at the step's end."""
    step = {"requests": ["r"], "rows": 1, "tokens": 4}
    runtime = {
        "requests": {"r": [100, 900]},
        "steps": [
            {
                **step,
                "kind": "prefill",
                "scheduled_ns": 200,
                "launched_ns": 250,
                "finished_ns": 400,
            },
            {
                **step,
                "kind": "decode",
                "scheduled_ns": 450,
                "launched_ns": 460,
                "finished_ns": 950,
            },
        ],
    }
    phases, steps = client.timeline(
        [{"request_id": "r"}], [(None, 50, 1000)], runtime, 2
    )
    assert phases["decode"] == [pytest.approx(5e-4)] and phases["return"] == [0.0]
    assert sum(ms for (ms,) in phases.values()) == pytest.approx(9.5e-4)
    assert steps[1][5] == pytest.approx(5e-4)  # the step keeps its own full time


def test_vedantjh2_takes_width_one_as_an_ordinary_request():
    """A width-1 request is no beam request in SGLang's native API: it decodes
    greedily, its reply carries no beam results, and its tokens need not be a
    catalog item, while a beam request's still must be."""
    adapter = engines.get("vedantjh2-sglang")
    workload = dataclasses.replace(WORKLOAD, beam_widths=[1, 4])
    ordinary = {"request_id": "request-0", "input_ids": [1]}
    beam = {"request_id": "request-1", "input_ids": [1]}
    params = adapter.payload(ordinary, workload)["sampling_params"]
    assert params["temperature"] == 0.0 and "beam_width" not in params
    assert adapter.payload(beam, workload)["sampling_params"]["beam_width"] == 4

    config = run_config("vedantjh2-sglang", workload=workload, catalog_items=1)
    paths = {(7, 8, 9): "item"}
    reply = {"output_ids": [1, 2, 3], "meta_info": {"id": "request-0"}}
    result = client.validate(adapter, config, ordinary, reply, paths)
    assert result == [([1, 2, 3], 0.0)]
    beams = [
        {"output_ids": [i, 2, 3], "meta_info": {"sequence_score": -float(i)}}
        for i in range(4)
    ]
    reply = {"meta_info": {"id": "request-1", "beam_results": beams}}
    with pytest.raises(ValueError, match="outside the catalog"):
        client.validate(adapter, config, beam, reply, paths)


MIXED_LEVEL_CASES = [
    ("3", {}, None),
    ("3", {"vedantjh2.mixed_compact": 2}, "at SGLANG_BEAM_DECODE_GRAPH_LEVEL 3"),
    ("3", {"vedantjh2.compact_decode": 7}, "beam requests alone"),
    ("2", {"vedantjh2.mixed_compact": 0, "vedantjh2.compact_decode": 5}, None),
    ("2", {}, "below SGLANG_BEAM_DECODE_GRAPH_LEVEL 3"),
    ("0", {"vedantjh2.mixed_compact": 0, "vedantjh2.compact_decode": 5}, "replayed CUDA"),
    (
        "2",
        {
            "vedantjh2.beam_decode": 3,
            "vedantjh2.beam_graph": 0,
            "vedantjh2.mixed_compact": 0,
            "vedantjh2.compact_decode": 0,
        },
        None,
    ),
    (
        "3",
        {"vedantjh2.beam_decode": 3, "vedantjh2.beam_graph": 0},
        "no decode forward replayed",
    ),
    (
        "0",
        {
            "vedantjh2.mixed_compact": 0,
            "vedantjh2.compact_decode": 5,
            "vedantjh2.beam_graph": 0,
            "vedantjh2.shared_attention": 28,
        },
        None,
    ),
]


@pytest.mark.parametrize("level, changes, message", MIXED_LEVEL_CASES)
def test_vedantjh2_steps_with_ordinary_requests_follow_the_graph_level(
    level, changes, message
):
    """With ordinary requests in the workload, every decode forward of beam requests
    alone must use the compact trie output head; one with beam and ordinary requests
    must too at level 3, and must not below it, where it takes the ordinary path.
    Without width-free graphs only beam steps count against graph replays: steps of
    ordinary requests alone replay the ordinary graph at every level."""
    counters = {
        "forward.decode.graph": 10,
        "forward.decode.eager": 0,
        "vedantjh2.beam_decode": 8,
        "vedantjh2.beam_graph": 8,
        "vedantjh2.mixed_decode": 3,
        "vedantjh2.mixed_compact": 3,
        "vedantjh2.mixed_graph": 3,
        "vedantjh2.compact_decode": 8,
        "vedantjh2.device_history": 2,
        "vedantjh2.shared_attention": 0,
        **changes,
    }
    counters["vedantjh2.exact_normalizer"] = counters["vedantjh2.compact_decode"]
    workload = dataclasses.replace(WORKLOAD, beam_widths=[1, 4])
    env = {
        "SGLANG_BEAM_SHARED_CONTEXT_ATTENTION": "true",
        "SGLANG_BEAM_DECODE_GRAPH_LEVEL": level,
    }
    config = run_config(
        "vedantjh2-sglang", env=env, workload=workload, catalog_items=256
    )
    check = engines.get("vedantjh2-sglang").check_counters
    if message is None:
        check(config, counters, 2, {"length_penalty": 1.0})
    else:
        with pytest.raises(RuntimeError, match=message):
            check(config, counters, 2, {"length_penalty": 1.0})
