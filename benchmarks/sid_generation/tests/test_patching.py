# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextlib
import enum
import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest
from bench.engines import sglang as sglang_server
from bench.engines import sid_gr_server
from bench.engines.patching import (
    Patch,
    apply,
    configuration,
    has_module,
    plain,
    redacted,
    selected,
)


def counted_forwards(monkeypatch, batches):
    """The launcher's counters after count_forward saw `batches`, each (whose
    requests it holds, whether the trie output head decodes it)."""
    ns = types.SimpleNamespace
    counts = dict.fromkeys(sglang_server.COUNTERS.split(), 0)
    monkeypatch.setattr(sglang_server, "_capturing", False)
    monkeypatch.setattr(sglang_server, "_running", None)
    monkeypatch.setattr(sglang_server, "_counts", counts)
    result = ns(can_run_graph=False)
    for holds, trie in batches:
        batch = ns(forward_mode=ns(is_decode=lambda: True), batch_size=256)
        batch.beam = ns(trie_levels=object()) if trie else None
        seen = []

        def original(runner, seen_batch, seen=seen):
            seen.append((runner, seen_batch))
            return result

        monkeypatch.setattr(sglang_server, "_running_beams", holds)
        runner = object()
        assert sglang_server.count_forward(original)(runner, batch) is result
        assert seen == [(runner, batch)]  # the forward itself is unchanged
    return counts


@pytest.mark.parametrize("trie", [True, False])
def test_the_forward_counter_tells_the_trie_output_head_from_the_dense_one(
    monkeypatch, trie
):
    """A decode batch's beam inputs carry trie levels when the trie output head
    decodes it; the observer reads them without changing the forward."""
    counters = counted_forwards(monkeypatch, [("beam", trie)])
    assert counters["forward.decode.eager"] == 1
    assert counters["forward.decode.rows"] == 256
    assert counters["beam.decode"] == 1
    assert counters["beam.decode.trie_head"] == trie


def test_the_forward_counter_counts_each_batch_once_and_mixed_batches_apart(
    monkeypatch,
):
    """Two batches of beam requests, of which only the second ran the trie
    output head, and one batch that also holds ordinary requests: no batch can
    cover for another."""
    batches = [("beam", False), ("beam", True), ("mixed", True)]
    counters = counted_forwards(monkeypatch, batches)
    assert counters["beam.decode"] == 2 and counters["beam.mixed_decode"] == 1
    assert counters["beam.decode.trie_head"] == 1
    assert counters["beam.mixed_decode.trie_head"] == 1


@pytest.fixture
def fake_engine(monkeypatch):
    """A module `fake_engine` with one class whose method we patch."""
    module = types.ModuleType("fake_engine")

    class Server:
        def handle(self, x, *, scale=1):
            return x * scale

    module.Server = Server
    monkeypatch.setitem(sys.modules, "fake_engine", module)
    return module


def counting(calls):
    def hook(original):
        def wrapped(*args, **kwargs):
            calls.append(args[1:])
            return original(*args, **kwargs)

        return wrapped

    return hook


def test_apply_keeps_arguments_and_results_and_logs(fake_engine, capsys):
    calls = []
    patch = Patch("fake_engine:Server.handle", counting(calls), "counts calls")
    assert apply([patch], profile=False) == [patch]
    assert fake_engine.Server().handle(3, scale=2) == 6  # the original's result
    assert calls == [(3,)] and fake_engine.Server.handle.__name__ == "handle"
    out = capsys.readouterr().out
    assert "[bench] patched fake_engine:Server.handle (always): counts calls" in out


def test_selection_by_run_kind():
    always = Patch("m:f", None, "")
    profiling = Patch("m:g", None, "", profile_only=True)
    table = [always, profiling]
    assert selected(table, profile=False) == [always]
    assert selected(table, profile=True) == table


def test_a_missing_target_stops_the_server(fake_engine):
    with pytest.raises(RuntimeError, match="fake_engine:Server.gone is missing"):
        apply([Patch("fake_engine:Server.gone", lambda f: f, "")], profile=False)


def test_an_optional_patch_is_skipped_only_where_its_module_is_missing(
    tmp_path, monkeypatch, capsys
):
    """Code that only some commits of an engine have: no module, no patch. A
    module that exists without the target is a renamed method, which must not
    pass unnoticed."""
    package = tmp_path / "engine_at_a_commit"  # a package with one module
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "kernel.py").write_text("def run(x):\n    return x + 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    calls = []

    def optional(target):
        return Patch(target, counting(calls), "", optional=True)

    absent = optional("engine_at_a_commit.other_kernel:run")
    present = optional("engine_at_a_commit.kernel:run")
    assert has_module(present.target) and not has_module(absent.target)
    assert not has_module("no_such_package.module:function")
    assert apply([absent, present], profile=False) == [present]
    import engine_at_a_commit.kernel as kernel

    assert kernel.run(3) == 4 and len(calls) == 1
    out = capsys.readouterr().out
    assert "[bench] skipped engine_at_a_commit.other_kernel:run (always)" in out
    with pytest.raises(RuntimeError, match="kernel:gone is missing"):
        apply([optional("engine_at_a_commit.kernel:gone")], profile=False)


def test_the_sglang_sections_of_optional_code_are_marked_optional():
    """Shared-context attention, the trie output head and GR paged attention
    exist only at some commits of SGLang; every other patch is required."""
    optional = [p.target for p in sglang_server.patches() if p.optional]
    assert [target.rsplit(".", 1)[1] for target in optional] == [
        "shared_context_attention:forward",
        "project_mixed",
        "_decode_attention",
    ]
    assert all(p.profile_only for p in sglang_server.patches() if p.optional)
    assert not any(p.optional for p in sid_gr_server.patches())


TABLES = [
    sglang_server.patches(),
    sid_gr_server.patches(),
]


@pytest.mark.parametrize("table", TABLES)
def test_launcher_tables_are_well_formed(table):
    for patch in table:
        module, _, attribute = patch.target.partition(":")
        assert module and attribute and callable(patch.hook) and patch.adds


def test_latency_runs_patch_only_counters_step_times_and_routes():
    def always(table):
        return [p.target.rsplit(":", 1)[1] for p in selected(table, profile=False)]

    steps = [
        "Scheduler.get_internal_state",
        "ModelRunner.forward",
        "Scheduler.get_next_batch_to_run",
        "Scheduler.run_batch",
        "Scheduler.process_batch_result",
        "ScheduleBatch.copy",
    ]
    # The last one: finalized beam groups.
    assert always(sglang_server.patches()) == [*steps, "BeamGroup.finalize"]
    sid_gr = [
        "GRHTTPServingAdapter._dispatch",
        "GRHTTPServingAdapter._handle_sglang_generate",
        "GRContinuousServingExecutor._run_prefill",
        "GRContinuousServingExecutor._run_decode_batch",
    ]
    assert always(sid_gr_server.patches()) == sid_gr


def test_the_sid_gr_handler_hook_records_its_start_and_return(monkeypatch):
    def handle(self, payload):
        return {"rid": payload["rid"]}

    monkeypatch.setattr(sid_gr_server, "_requests", {})
    hooked = sid_gr_server.request_range(handle)
    assert hooked(None, {"rid": "a"}) == {"rid": "a"}
    ((rid, (started, returned)),) = sid_gr_server.taken_records()["requests"].items()
    assert rid == "a" and 0 < started <= returned


def test_the_sid_gr_launcher_loads_nothing_else_from_bench():
    code = "import sys, bench.engines.sid_gr_server; print(sorted(m for m in sys.modules if m.startswith('bench')))"
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.split() == [
        "['bench',",
        "'bench.engines',",
        "'bench.engines.patching',",
        "'bench.engines.sid_gr_server']",
    ]


class Mode(enum.Enum):
    FAST = "fast"


class Record:
    def __init__(self):
        self.name, self.sizes, self._hidden = "x", (1, 2), 3
        self.ratio, self.mode, self.tags = float("inf"), Mode.FAST, {"b", "a"}
        self.nested = {"inner": {"deep": {"deeper": {"deepest": [1]}}}}


def test_configuration_values_become_json_safe():
    found = plain({"record": Record(), 1: None})
    assert found == {
        "record": {
            "name": "x",
            "sizes": [1, 2],
            "ratio": "inf",
            "mode": "fast",
            "tags": ["a", "b"],
            "nested": {"inner": {"deep": "{'deeper': {'deepest': [1]}}"}},  # depth 4
        },
        "1": None,
    }
    json.dumps(found, allow_nan=False)


def test_only_secret_words_are_redacted():
    found = redacted(
        {
            "HF_TOKEN": "t",
            "api_key": "k",
            "ssl_keyfile_password": "p",
            "UNSET_SECRET": "",
            "bos_token_id": 1,
            "num_key_value_heads": 8,
            "max_prefill_tokens": 8,
            "skip_tokenizer_init": True,
            "ssl_keyfile": "/k.pem",
            "SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY": "3",
            "nested": {"admin_api_key": "a"},
            "listed": [{"api_key": "k", "port": 1}, "text"],
        }
    )
    assert found == {
        "HF_TOKEN": "redacted",
        "api_key": "redacted",
        "ssl_keyfile_password": "redacted",
        "UNSET_SECRET": "",
        "bos_token_id": 1,
        "num_key_value_heads": 8,
        "max_prefill_tokens": 8,
        "skip_tokenizer_init": True,
        "ssl_keyfile": "/k.pem",
        "SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY": "3",  # a capacity, no token
        "nested": {"admin_api_key": "redacted"},
        "listed": [{"api_key": "redacted", "port": 1}, "text"],
    }


def test_config_snapshot_names_its_source_and_sorts_the_environment():
    found = configuration({"page_size": 1}, "build_info", {"B": "1", "GH_TOKEN": "x"})
    assert found == {
        "source": "build_info",
        "settings": {"page_size": 1},
        "environment": {"B": "1", "GH_TOKEN": "redacted"},
    }
    assert list(configuration({}, "s", {"B": "1", "A": "2"})["environment"]) == [
        "A",
        "B",
    ]


def test_overlap_scheduler_copies_keep_their_batch_phase(monkeypatch):
    """Overlap launches the next batch, then processes a copy of the previous one."""
    pushed = []

    def nvtx(kind, rid, label=None):
        pushed.append((kind, label))
        return contextlib.nullcontext()

    monkeypatch.setattr(sglang_server, "nvtx", nvtx)
    monkeypatch.setattr(sglang_server, "MARKS", "requests")
    monkeypatch.setattr(sglang_server, "_capturing", True)
    monkeypatch.setattr(sglang_server, "_batch_phase", {})
    monkeypatch.setattr(sglang_server, "_decode_steps", {})

    class Batch:
        def __init__(self, decode):
            self.reqs = [types.SimpleNamespace(rid="r1")]
            self.forward_mode = types.SimpleNamespace(is_decode=lambda: decode)

        copy = sglang_server.keep_step(
            lambda self: Batch(self.forward_mode.is_decode())
        )

    class Scheduler:
        run_batch = sglang_server.batch_scope("run", "scheduler_forward")(
            lambda self, batch: None
        )
        process_batch_result = sglang_server.batch_scope("result", "result")(
            lambda self, batch, result: None
        )

    scheduler, prefill, running = Scheduler(), Batch(False), Batch(True)
    queue = []
    for batch in (prefill, running, running):  # the running batch is reused
        scheduler.run_batch(batch)
        queue.append(batch.copy())
        if len(queue) > 1:
            scheduler.process_batch_result(queue.pop(0), None)
    scheduler.process_batch_result(queue.pop(0), None)
    assert not sglang_server._batch_phase
    phases = [label for kind, label in pushed if kind == "phase"]
    assert phases == [
        "prefill",
        "decode_1",
        "prefill",
        "decode_2",
        "decode_1",
        "decode_2",
    ]


def test_phase_bookkeeping_is_scoped_to_a_scheduler_capture(monkeypatch):
    server = sglang_server
    monkeypatch.setattr(server, "_capturing", False)
    monkeypatch.setattr(server, "_batch_phase", {})
    monkeypatch.setattr(server, "_decode_steps", {})
    monkeypatch.setattr(server, "MARKS", "requests")
    run = server.batch_scope("run", "scheduler_forward")(lambda scheduler, batch: batch)
    # Warmup bypasses all phase bookkeeping, even reading the batch's requests.
    assert run(None, None) is None
    manager = types.SimpleNamespace(profile_in_progress=True)
    start = server.capture_started(lambda manager: True)
    stop = server.capture_stopped(lambda manager: None)
    batch = types.SimpleNamespace(
        reqs=[types.SimpleNamespace(rid="r")],
        forward_mode=types.SimpleNamespace(is_decode=lambda: True),
    )
    for _ in range(2):
        assert start(manager)
        assert server.batch_phase(batch, advance=True) == ("r", "decode_1")
        stop(manager)
        assert (
            not server._capturing
            and not server._batch_phase
            and not server._decode_steps
        )


def test_http_capture_tracks_successful_starts_and_clears_on_stop_errors(monkeypatch):
    monkeypatch.setattr(sglang_server, "_capturing", False)

    async def fail():
        raise RuntimeError("profile control failed")

    async def respond(response):
        return response

    start = sglang_server.capture_route(True)
    with pytest.raises(RuntimeError):
        asyncio.run(start(fail)())
    assert not sglang_server._capturing
    for code, active in [(403, False), (200, True)]:
        response = types.SimpleNamespace(status_code=code)
        assert asyncio.run(start(respond)(response)) is response
        assert sglang_server._capturing is active
    with pytest.raises(RuntimeError):
        asyncio.run(sglang_server.capture_route(False)(fail)())
    assert not sglang_server._capturing


def test_overlap_scheduler_copies_keep_their_step_times(monkeypatch):
    """Each step is recorded once, with its kind, requests and rows, whether its
    results are processed right away or, with overlap, from a copy one step late."""
    for name, value in (("_steps", []), ("_open_steps", {}), ("_running", None)):
        monkeypatch.setattr(sglang_server, name, value)

    class Batch:
        def __init__(self, decode, rids):
            self.reqs = [types.SimpleNamespace(rid=rid) for rid in rids]
            self.forward_mode = types.SimpleNamespace(is_decode=lambda: decode)
            self.extend_num_tokens = 8

        copy = sglang_server.keep_step(
            lambda self: Batch(
                self.forward_mode.is_decode(), [r.rid for r in self.reqs]
            )
        )

    def forward(self, batch):  # the forward notes its rows on the running step
        sglang_server._running["rows"] = 4 * len(batch.reqs)

    class Scheduler:
        get_next_batch_to_run = sglang_server.note_schedule(lambda self: None)
        run_batch = sglang_server.open_step(forward)
        process_batch_result = sglang_server.close_step(lambda self, b, r: None)

    scheduler = Scheduler()
    prefill, running = Batch(False, ["r1", "r1"]), Batch(True, ["r1", "r2"])
    queue = []
    for batch in (prefill, running, running):  # overlap: process the previous copy
        scheduler.get_next_batch_to_run()
        scheduler.run_batch(batch)
        queue.append(batch.copy())
        if len(queue) > 1:
            scheduler.process_batch_result(queue.pop(0), None)
    scheduler.process_batch_result(queue.pop(0), None)
    scheduler.get_next_batch_to_run()
    scheduler.run_batch(prefill)  # without overlap: the batch itself
    scheduler.process_batch_result(prefill, None)
    steps = sglang_server.taken(sglang_server._steps)
    assert [(s["kind"], s["requests"], s["rows"], s["tokens"]) for s in steps] == [
        ("prefill", ["r1"], 8, 8),
        ("decode", ["r1", "r2"], 8, None),
        ("decode", ["r1", "r2"], 8, None),
        ("prefill", ["r1"], 8, 8),
    ]
    for s in steps:
        assert s["scheduled_ns"] <= s["launched_ns"] <= s["finished_ns"]
    assert sglang_server._steps == []  # taken records are forgotten


def test_marking_steps_wraps_each_step_in_one_window(monkeypatch):
    """Under load the window opens when the scheduler starts choosing a batch, holds
    the batch's phase and section ranges, and ends after its results; it ends at
    once when no batch was chosen. It is a start/end range, so an engine's own
    push/pop around get_next_batch_to_run cannot close it.
    Phases are the step kind."""
    marks, started = [], []

    def range_start(text):
        started.append(text)
        marks.append(f"start {text}")
        return len(started)

    nvtx = types.SimpleNamespace(
        range_push=lambda text: marks.append(text),
        range_pop=lambda: marks.append("pop"),
        range_start=range_start,
        range_end=lambda handle: marks.append(f"end {started[handle - 1]}"),
    )
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(nvtx=nvtx))
    monkeypatch.setitem(sys.modules, "torch", torch)
    for name, value in (("MARKS", "steps"), ("_capturing", True), ("_window", [])):
        monkeypatch.setattr(sglang_server, name, value)
    monkeypatch.setattr(sglang_server, "_batch_phase", {})
    monkeypatch.setattr(sglang_server, "_windows", iter(range(1, 100)))

    class Batch:
        def __init__(self, decode):
            self.reqs = [types.SimpleNamespace(rid=r) for r in ("r1", "r2")]
            self.forward_mode = types.SimpleNamespace(is_decode=lambda: decode)

    class Scheduler:  # stacked as the profiled process installs them
        get_next_batch_to_run = sglang_server.open_window(lambda self, chosen: chosen)
        run_batch = sglang_server.batch_scope("run", "scheduler_forward")(
            lambda self, batch: None
        )
        process_batch_result = sglang_server.close_window(
            sglang_server.batch_scope("result", "result")(lambda self, b, r: None)
        )

    scheduler = Scheduler()

    def choose(batch):  # the engine's own range around choosing
        nvtx.range_push("engine")
        scheduler.get_next_batch_to_run(types.SimpleNamespace(batch_to_run=batch))
        nvtx.range_pop()

    choose(None)
    for batch in (Batch(False), Batch(True)):
        choose(batch)
        scheduler.run_batch(batch)
        scheduler.process_batch_result(batch, None)

    def step(n, kind):
        return [
            "engine",
            f"start bench/step:{n}",
            "pop",
            f"bench/phase:{n}:{kind}",
            f"bench/section:{n}:scheduler_forward",
            "pop",
            "pop",
            f"bench/phase:{n}:{kind}",
            f"bench/section:{n}:result",
            "pop",
            "pop",
            f"end bench/step:{n}",
        ]

    idle = ["engine", "start bench/step:1", "end bench/step:1", "pop"]
    assert marks == [*idle, *step(2, "prefill"), *step(3, "decode")]
    assert sglang_server._window == []


@pytest.mark.parametrize("launcher", [sglang_server, sid_gr_server])
def test_marking_steps_also_marks_each_request_in_flight(monkeypatch, launcher):
    """Under load requests overlap, so each gets a start/end range from its
    handler's start to its return, which unlike push and pop need not nest; one
    at a time, the request window instead."""
    marks, started = [], []

    def range_start(text):
        started.append(text)
        marks.append(f"start {text}")
        return len(started)

    nvtx = types.SimpleNamespace(
        range_push=lambda text: marks.append(text),
        range_pop=lambda: marks.append("pop"),
        range_start=range_start,
        range_end=lambda handle: marks.append(f"end {started[handle - 1]}"),
    )
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(nvtx=nvtx))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(launcher, "_capturing", True)
    monkeypatch.setattr(launcher, "_requests", {})

    if launcher is sglang_server:  # its handler is awaited, on one event loop

        async def awaited(*args, **kwargs):
            await asyncio.sleep(0)

        hooked = launcher.request_range(awaited)

        def call(rid):
            return hooked(types.SimpleNamespace(rid=rid))

        def overlapping():
            async def both():
                await asyncio.gather(call("a"), call("b"))

            asyncio.run(both())

        def alone(rid):
            asyncio.run(call(rid))

    else:  # SID-GR's handler runs on a thread per request
        entered, leave = threading.Event(), threading.Event()

        def threaded(self, payload):
            if payload["rid"] == "a":
                entered.set()
                leave.wait(5)  # until b is in its handler too
            elif payload["rid"] == "b":
                leave.set()
                first.join(5)  # until a has returned

        hooked = launcher.request_range(threaded)
        first = threading.Thread(target=hooked, args=(None, {"rid": "a"}))

        def overlapping():
            first.start()
            entered.wait(5)
            hooked(None, {"rid": "b"})

        def alone(rid):
            hooked(None, {"rid": rid})

    monkeypatch.setattr(launcher, "MARKS", "steps")
    overlapping()
    assert marks == [
        "start bench/inflight:a",
        "start bench/inflight:b",
        "end bench/inflight:a",
        "end bench/inflight:b",
    ]
    marks.clear()
    monkeypatch.setattr(launcher, "MARKS", "requests")
    alone("c")
    assert marks == ["bench/request:c", "pop"]


def test_a_decode_batch_is_beam_mixed_or_ordinary_by_its_requests():
    ns = types.SimpleNamespace
    beam, ordinary = ns(beam_group=object()), ns(beam_group=None)
    assert sglang_server.beams_of(ns(reqs=[beam, beam])) == "beam"
    assert sglang_server.beams_of(ns(reqs=[beam, ordinary])) == "mixed"
    assert sglang_server.beams_of(ns(reqs=[ordinary])) is None
    assert sglang_server.beams_of(ns(reqs=[ns()])) is None  # no beam groups at all


@pytest.mark.parametrize(
    "requests, graph, counted",
    [
        ("beam", True, {"beam.decode": 1, "beam.decode.graph": 1}),
        ("beam", False, {"beam.decode": 1}),
        ("mixed", True, {"beam.mixed_decode": 1, "beam.mixed_decode.graph": 1}),
        (None, True, {}),
    ],
)
def test_decode_forwards_are_counted_by_the_requests_of_their_batch(
    monkeypatch, requests, graph, counted
):
    """What an experiment arm's `expect` is held against: decode forwards of
    batches made of beam requests, and how many of them replayed a graph."""
    ns = types.SimpleNamespace
    batch = ns(forward_mode=ns(is_decode=lambda: True), batch_size=64)
    monkeypatch.setattr(sglang_server, "_capturing", False)
    monkeypatch.setattr(sglang_server, "_running", None)
    monkeypatch.setattr(sglang_server, "_running_beams", requests)
    counts = dict.fromkeys(sglang_server.COUNTERS.split(), 0)
    monkeypatch.setattr(sglang_server, "_counts", counts)
    result = ns(can_run_graph=graph)
    sglang_server.count_forward(lambda runner, batch: result)(object(), batch)
    beam = {name: value for name, value in counts.items() if name.startswith("beam.")}
    assert {name: value for name, value in beam.items() if value} == counted
