# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLang, upstream or a fork: what the benchmark knows about it, and the
launcher of its server.

- SGLangAdapter tells the runner, the client and the reports how to configure,
  call and check SGLang. It runs on the host and in the client.
- The launcher starts SGLang's own HTTP server with the benchmark's patches:

      python3 -m bench.engines.sglang --config /work/run_config.json --port PORT

Compared with the image's native server (`python3 -m sglang.launch_server`):

Same
  - The server: SGLang's http_server.launch_server, from the SGLang the image
    holds. Requests go to SGLang's own /generate; there is no proxy or extra hop.
  - ServerArgs: `server_settings` from the solution file verbatim, plus what
    SGLangAdapter.server_args sets: model_path, host, port, and from the
    scenario dtype, random_seed, the CUDA graph sizes and request slots.

Different, and nothing else
  - routes(): three added GET routes (/pilot/ready, /pilot/runtime,
    /pilot/config), a wrapper on /generate that notes when the handler starts
    and returns, and, when profiling, wrappers on /start_profile and
    /stop_profile. /pilot/config serves the resolved ServerArgs and the
    environment; the client reads it once, after the measured requests.
  - patches(): the scheduler-process methods listed there. Hooks follow the
    rules in bench/engines/patching.py: original arguments and results, no GPU
    sync.
  - Latency runs keep only the "always" entries, which count forwards, read
    state and note when each engine step is scheduled, launched and finished
    (time.perf_counter_ns, a few microseconds per step). /pilot/runtime hands
    the step and request times over and forgets them. "profile" entries exist
    only in the profiled process and push NVTX ranges only while a capture is
    active.

server.log lists every applied and every skipped patch at startup.
"""

import argparse
import array
import contextlib
import functools
import importlib.metadata
import json
import math
import os
import struct
import sys
import threading
import time
from pathlib import Path

from bench.common import TRIE_HEAD_FILE, call, fail
from bench.config import RunConfig
from bench.engines.adapter import Adapter, sum_counters
from bench.engines.patching import Patch, apply, configuration

# SGLang refuses its profiling and GC controls without an admin key, so the
# adapter starts the server with this one and sends it. The server listens only
# inside its container, which has no network.
ADMIN_KEY = "benchmark"
# Request slots, as a multiple of the exact fit: SGLang's prefill admission holds
# a batch to about half of an exact-fit pool.
SLOT_FACTOR = 2
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN_KEY}"}
# What the profiled process marks: each request ("requests") or, under load, each
# engine step ("steps"); "0" in the latency runs.
MARKS = os.environ.get("BENCH_PROFILE", "0")
PROFILE = MARKS != "0"
PACKAGES = (
    "sglang-kernel torch triton flashinfer-python nvidia-cutlass-dsl transformers "
    "quack-kernels nvidia-cublas nvidia-cublas-cu13 nvidia-cublas-cu12"
)
# forward.*: every forward.
# beam.decode*: decode forwards of batches made of beam requests only, and how
#   many of them replayed a graph and went through the compact trie output head.
# beam.mixed_decode*: the same for batches that also hold ordinary requests.
COUNTERS = """forward.prefill.graph forward.prefill.eager forward.decode.graph
    forward.decode.eager forward.decode.rows beam.decode beam.decode.graph
    beam.decode.trie_head beam.mixed_decode beam.mixed_decode.graph
    beam.mixed_decode.trie_head beam.device_history"""


class SGLangAdapter(Adapter):
    """SGLang with its native `beam_width` API: upstream `main`, a pull
    request's branch or a fork.

    Supported scenarios:
    - beam search over the whole vocabulary (no catalog);
    - beams constrained to a catalog, at a commit that has the trie output
      head: the benchmark writes the head's file and opts the checkpoint copy
      in;
    - requests of several beam widths, and ordinary requests (beam width 1),
      which decode greedily and need not be catalog items; not with an
      attention backend that takes beam requests only.

    The adapter reads no beam-search setting of the engine by name. A solution
    passes them in `env` and `server_settings`; the report says how many
    forwards replayed a CUDA graph, from the launcher's counters.
    """

    name = "sglang"
    title = "SGLang"
    recipe = "docker/Dockerfile of the source, target framework_final (images/build.sh)"
    takes_server_settings = True
    managed_env = Adapter.managed_env | {"SGLANG_PROFILE_V2"}
    # Set by server_args; a solution must not.
    managed_settings = frozenset(
        """model_path host port dtype random_seed cuda_graph_bs_decode
        cuda_graph_bs_prefill max_running_requests admin_api_key""".split()
    )
    model_view = True
    catalog_file = TRIE_HEAD_FILE
    # The checkpoint copy opts in to the trie output head with this key.
    model_config_keys = {"beam_trie_output_head": True}
    # The trie output head admits widths up to its trie frontier, the smallest
    # count of distinct prefixes after the first.
    catalog_frontier = "trie"
    # beam_width 1 is no beam request in this API; such a request decodes greedily.
    ordinary_at_width_one = True

    # ---- host ------------------------------------------------------------
    def validate(self, solution, scenario):
        settings = solution.server_settings
        managed = sorted(self.managed_settings & settings.keys())
        if managed:
            fail(f"server_settings must not set {managed}: the runner sets them")
        if settings.get("tp_size", 1) != 1:
            fail("server_settings need tp_size 1: phase markers need one process")
        if scenario.catalog is None:
            return
        if scenario.catalog.sid_codebooks is None:
            fail(
                "sglang with a catalog needs catalog.sid_codebooks in the scenario: "
                "where the catalog's SID tokens sit in the vocabulary"
            )
        if scenario.workload.output_tokens != 3:
            fail(
                "sglang with a catalog needs workload.output_tokens 3: its trie "
                "output head takes exactly three SID codebooks"
            )

    def convert_catalog(self, paths, catalog, vocab_size):
        layout = catalog.sid_codebooks
        return trie_output_head(
            paths,
            token_start=layout.token_start,
            codebook_size=layout.codebook_size,
            vocab_size=vocab_size,
        )

    def overlaps_steps(self, solution):
        return not solution.server_settings.get("disable_overlap_schedule", False)

    # ---- container -------------------------------------------------------
    def server(self, config, port, profile):
        env = self.environment(config, profile)
        env["SGLANG_PROFILE_V2"] = "0"  # the cudaProfilerApi control path
        argv = [sys.executable, "-m", "bench.engines.sglang"]
        return argv + ["--config", "/work/run_config.json", "--port", str(port)], env

    def server_args(self, config, port):
        """Where the model and the port are, and what follows from the scenario.

        One deployment serves every concurrency, so it is sized for the largest,
        top. Every solution gets the same CUDA graph sizes (decode_rows,
        prefill_tokens). Request slots: a request holds one for each beam and one
        more, and the server gets SLOT_FACTOR times that; with too few, requests
        queue or the server fails.
        """
        workload = config.workload
        top = max(workload.levels)
        return {
            "model_path": "/model",
            "host": "127.0.0.1",
            "port": port,
            "dtype": config.scenario.model.dtype,
            "random_seed": workload.seed,
            "cuda_graph_bs_decode": decode_rows(workload.beam_width, top),
            "cuda_graph_bs_prefill": prefill_tokens(workload, top),
            "max_running_requests": SLOT_FACTOR * top * (workload.beam_width + 1),
            "admin_api_key": ADMIN_KEY,
        }

    def freeze_gc(self, config, port):
        """SGLang freezes its GC after the server warmup. With skip_server_warmup it
        posts /freeze_gc to itself before it listens, the call fails, and the GC
        stays unfrozen (lauthu/sglang#6 fixes this in the server). Full collections
        then stalled 4.4% of replies by ~350 ms in 2,000-beam runs."""
        try:
            call(
                port,
                "POST",
                "/freeze_gc",
                text=True,
                headers=ADMIN_HEADERS,
            )
        except RuntimeError as exc:
            if "HTTP 404" in str(exc):  # an SGLang without the endpoint
                return False
            raise
        return True

    def profile(self, config, port, start):
        # Native endpoints answer with plain text.
        body = {"activities": ["CUDA_PROFILER"]} if start else None
        call(
            port,
            "POST",
            "/start_profile" if start else "/stop_profile",
            body,
            text=True,
            headers=ADMIN_HEADERS,
        )

    def payload(self, row, workload):
        width = workload.width_of(row["request_id"])
        # A width of 1 is an ordinary request, decoded greedily.
        search = {"beam_width": width} if width > 1 else {"temperature": 0.0}
        params = {
            "n": width,
            "max_new_tokens": workload.output_tokens,
            "ignore_eos": True,
            **search,
        }
        return {
            "input_ids": row["input_ids"],
            "rid": row["request_id"],
            "stream": False,
            "sampling_params": params,
        }

    def beams(self, response, rid, runtime):
        meta = response["meta_info"]
        if meta.get("id") != rid:
            fail(f"response does not belong to {rid}")
        if "beam_results" not in meta:  # an ordinary request: one unscored sequence
            return [(response["output_ids"], 0.0)]
        # SGLang reports a beam's cumulative log-probability divided by
        # len(tokens) ** length_penalty; scores here are cumulative. The penalty
        # is the server's: 1 upstream (the mean per token), 0 in a fork's GR mode.
        penalty = runtime["length_penalty"]
        result = []
        for beam in meta["beam_results"]:
            tokens = beam["output_ids"]
            score = float(beam["meta_info"]["sequence_score"])
            result.append((tokens, score * len(tokens) ** penalty))
        return result

    def catalog_status(self, port, runtime):
        return runtime.get("catalog")

    def check_counters(self, config, counters, requests):
        """The trie output head must decode exactly when the scenario has a
        catalog."""
        problems = trie_head_problems(config.catalog_items, counters, requests)
        if problems:
            raise RuntimeError("sglang check failed: " + "; ".join(problems))

    # ---- reports ---------------------------------------------------------
    def graph_usage(self, rounds):
        counts = sum_counters(rounds)
        parts = []
        for phase in ("prefill", "decode"):
            graph, eager = (
                counts[f"forward.{phase}.graph"],
                counts[f"forward.{phase}.eager"],
            )
            parts.append(
                f"{phase}: {graph:,} of {graph + eager:,} forwards as graph replays"
            )
        decodes = counts["forward.decode.graph"] + counts["forward.decode.eager"]
        if counts["forward.decode.rows"]:  # the beams of every request batched
            rows = counts["forward.decode.rows"] / decodes
            each = (
                f"{rows:g} rows each"
                if rows.is_integer()
                else f"{rows:.1f} rows on average"
            )
            parts[-1] += f", {each}"
        if mixed := counts["beam.mixed_decode"]:
            parts.append(
                f"decode with beam and ordinary requests: "
                f"{counts['beam.mixed_decode.graph']:,} of {mixed:,} forwards as "
                "graph replays"
            )
        return "; ".join(parts)

    def setup_rows(self, solution, catalog):
        text = "off: no catalog"
        if catalog:
            text = "compact trie output head and device beam history on every "
            text += "measured beam request"
        return [("Trie output head (observed)", text)]


def trie_head_problems(catalog_items, counters, requests):
    """What the trie output head did against what the catalog requires. With a
    catalog it decodes every batch made of beam requests; a batch that also
    holds ordinary requests may use it or the dense LM head."""
    pure, mixed = (
        counters["beam.decode.trie_head"],
        counters["beam.mixed_decode.trie_head"],
    )
    if catalog_items is None:
        ran = pure or mixed or counters["beam.device_history"]
        return ["the trie output head ran without a catalog"] if ran else []
    problems = []
    beam = counters["beam.decode"]
    if pure != beam:
        problems.append(
            f"the trie output head decoded {pure:,} of the {beam:,} batches of "
            "beam requests; with a catalog it must decode all of them"
        )
    if counters["beam.device_history"] != requests:
        problems.append("not every beam request finalized beams with device history")
    return problems


def decode_rows(beam_width, top):
    """Decode CUDA graph sizes in rows for up to `top` requests in flight:
    - every multiple of the beam width, which a batch of full-width requests
      fits exactly;
    - SGLang's dense list up to 512 rows, then sizes each about 12.5% larger
      than the last, rounded to 16 rows, so a batch of other beam widths, or
      with ordinary requests, pads little.
    """
    largest = top * beam_width
    dense = [1, 2, 4, 8, 12, *range(16, 257, 8), *range(272, 513, 16)]
    while dense[-1] < largest:
        dense.append(-(-dense[-1] * 9 // 8 // 16) * 16)
    multiples = {beam_width * k for k in range(1, top + 1)}
    return sorted(multiples | {size for size in dense if size < largest})


def trie_output_head(paths, *, token_start, codebook_size, vocab_size):
    """trie_output_head.safetensors for SGLang's trie output head.

    Depth d of a three-token path must lie in codebook range
    [token_start + d * codebook_size, token_start + (d + 1) * codebook_size).
    The file stores range-local codes as three-level CSR int32 indices; the
    head reads exactly three codebooks.
    """
    if token_start < 0 or codebook_size <= 0:
        raise ValueError("sid_codebooks needs token_start >= 0 and codebook_size > 0")
    if token_start + 3 * codebook_size > vocab_size:
        raise ValueError("sid_codebooks ranges exceed the model vocabulary")
    tree = {}
    for path in paths:
        if len(path) != 3:
            raise ValueError("trie output head paths must have exactly three tokens")
        codes = [
            token - token_start - depth * codebook_size
            for depth, token in enumerate(path)
        ]
        if any(not 0 <= code < codebook_size for code in codes):
            raise ValueError(
                f"token path {path} is outside the catalog.sid_codebooks ranges"
            )
        tree.setdefault(codes[0], {}).setdefault(codes[1], []).append(codes[2])
    roots, level1, level2 = sorted(tree), [], []
    level1_offsets, level2_offsets = [0], [0]
    for a in roots:
        for b in sorted(tree[a]):
            level1.append(b)
            level2.extend(sorted(tree[a][b]))
            level2_offsets.append(len(level2))
        level1_offsets.append(len(level1))
    arrays = {
        "root_token_ids": roots,
        "level1_offsets": level1_offsets,
        "level1_token_ids": level1,
        "level2_offsets": level2_offsets,
        "level2_token_ids": level2,
    }
    header = {
        "__metadata__": {
            "format_version": "1",
            "token_start": str(token_start),
            "codebook_size": str(codebook_size),
            "num_codebooks": "3",
        }
    }
    payload = bytearray()
    for name, values in arrays.items():
        start = len(payload)
        packed = array.array("i", values)
        if sys.byteorder != "little":
            packed.byteswap()
        payload += packed.tobytes()
        header[name] = {
            "dtype": "I32",
            "shape": [len(values)],
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + bytes(payload)


def prefill_tokens(workload, top):
    """Prefill CUDA graph sizes in tokens for up to `top` requests in flight.

    Fixed lengths: k prompts of context_length for k = 1..top. Variable lengths:
    1.5x steps from min_context_length up to top * context_length, so a batch pads
    by less than 1.5x; SGLang replays a prefill graph only below 2x padding and
    runs the batch eagerly otherwise.
    """
    longest, shortest = workload.context_length, workload.min_context_length
    if shortest is None:
        return [longest * k for k in range(1, top + 1)]
    sizes, size = [], shortest
    while size < top * longest:
        sizes.append(size)
        size = math.ceil(size * 1.5)
    return sizes + [top * longest]


# ==== the launcher ==============================================================
# ---- every difference from the native server ------------------------------
def patches():
    """Scheduler-process patches, installed before SGLang builds the Scheduler."""
    scheduler = "sglang.srt.managers.scheduler:Scheduler"
    batch = "sglang.srt.managers.schedule_batch:ScheduleBatch"
    profiler = (
        "sglang.srt.managers.scheduler_components.profiler_manager"
        ":SchedulerProfilerManager"
    )
    coordinator = "sglang.srt.beam_search.coordinator:BeamCoordinator"
    return [
        # Always: counters, state and step times for /pilot/runtime.
        Patch(
            f"{scheduler}.get_internal_state",
            add_runtime,
            "adds the runtime snapshot that /pilot/runtime returns",
        ),
        Patch(
            "sglang.srt.model_executor.model_runner:ModelRunner.forward",
            count_forward,
            "counts forwards by phase and graph/eager mode, decode rows, decode "
            "batches of beam requests and the trie output head's decode path; "
            "notes the running step's rows; NVTX section `model` when profiling",
        ),
        Patch(
            f"{scheduler}.get_next_batch_to_run",
            note_schedule,
            "notes when the scheduler starts choosing the next batch",
        ),
        Patch(
            f"{scheduler}.run_batch",
            open_step,
            "notes a step's kind, requests, prompt tokens and launch time",
        ),
        Patch(
            f"{scheduler}.process_batch_result",
            close_step,
            "notes when a step's results are processed",
        ),
        Patch(
            f"{batch}.copy",
            keep_step,
            "gives the copy the overlap scheduler processes its batch's step "
            "(and NVTX phase when profiling)",
        ),
        Patch(
            "sglang.srt.beam_search.beam_group:BeamGroup.finalize",
            record_finalize,
            "records length_penalty, which turns reported scores into cumulative "
            "ones, and device beam history; NVTX section `beam_history` when "
            "profiling",
        ),
        # Profile only: capture state, then NVTX phases and sections.
        Patch(
            f"{profiler}._start_profile",
            capture_started,
            "notes that a capture started",
            profile_only=True,
        ),
        Patch(
            f"{profiler}._stop_profile",
            capture_stopped,
            "notes that the capture stopped",
            profile_only=True,
        ),
        *(
            Patch(
                target,
                batch_scope(mode, label),
                f"NVTX phase range and section `{label}`",
                profile_only=True,
            )
            for target, mode, label in (
                (f"{batch}.prepare_for_extend", "prefill", "input_preparation"),
                (f"{batch}.prepare_for_decode", "decode", "input_preparation"),
                (f"{scheduler}.run_batch", "run", "scheduler_forward"),
                (f"{scheduler}.process_batch_result", "result", "result_processing"),
            )
        ),
        *(
            Patch(
                f"{coordinator}.{method}",
                section(label),
                f"NVTX section `{label}`",
                profile_only=True,
            )
            for method, label in (
                ("select_leader_prefill", "beam_selection"),
                ("select_and_relay_decode", "beam_selection"),
                ("commit_prefill", "beam_commit"),
                ("commit_decode", "beam_commit"),
                ("_spawn_member_rows", "beam_kv"),
                ("_reclaim_orphans", "beam_kv"),
            )
        ),
        # Listed after the phase patches, so their wrappers enclose those ranges.
        Patch(
            f"{scheduler}.get_next_batch_to_run",
            open_window,
            "NVTX window `bench/step:<n>` from choosing a batch (marking steps)",
            profile_only=True,
        ),
        Patch(
            f"{scheduler}.process_batch_result",
            close_window,
            "ends the NVTX step window after the step's results (marking steps)",
            profile_only=True,
        ),
        # Sections of code that only some commits have.
        *(
            Patch(
                target,
                section(label),
                f"NVTX section `{label}`",
                profile_only=True,
                optional=True,
            )
            for target, label in (
                (
                    "sglang.srt.beam_search.shared_context_attention:forward",
                    "shared_context_attention",
                ),
                (
                    "sglang.srt.beam_search.trie_output_head"
                    ":BeamTrieOutputHead.project_mixed",
                    "trie_output_head",
                ),
                (
                    "sglang.srt.layers.attention.gr_paged_backend"
                    ":GRPagedAttentionBackend._decode_attention",
                    "gr_paged_attention",
                ),
            )
        ),
    ]


def routes(http_server):
    """HTTP-process changes: (path, hook or None to add, profile_only, adds)."""
    return [
        ("/pilot/ready", ready_route(http_server), False, "added: 200 once Up"),
        ("/pilot/runtime", runtime_route(http_server), False, "added: snapshot"),
        ("/pilot/config", config_route(http_server), False, "added: settings"),
        (
            "/generate",
            request_range,
            False,
            "notes when the handler starts and returns; NVTX request range when "
            "profiling, in-flight range under load",
        ),
        ("/start_profile", capture_route(True), True, "notes the capture start"),
        ("/stop_profile", capture_route(False), True, "notes the capture stop"),
    ]


# ---- state the hooks share --------------------------------------------------
_counts = dict.fromkeys(COUNTERS.split(), 0)
_observed: dict[str, object] = {}
_capturing = False
_context = threading.local()  # request ID of the batch running on this thread
_decode_steps: dict[str, int] = {}
_batch_phase: dict[int, tuple[str, str]] = {}
_window: list[int] = []  # the open step window: [number, NVTX range ID]
# Engine steps, in the scheduler process: finished ones until /pilot/runtime takes
# them, launched ones by batch until their results are processed.
_steps: list[dict] = []
_open_steps: dict[int, dict] = {}
_running: dict | None = None  # the step whose forward runs now
# The running decode step's requests (beams_of): "beam", "mixed" or None.
_running_beams: str | None = None
_scheduled_ns = 0  # when the scheduler last started choosing a batch
# Requests, in the HTTP process: {rid: [handler start, return]} in ns.
_requests: dict[str, list[int]] = {}


@contextlib.contextmanager
def nvtx(kind, rid, label=None):
    if not (_capturing and rid is not None):
        yield
        return
    import torch

    torch.cuda.nvtx.range_push(f"bench/{kind}:{rid}" + (f":{label}" if label else ""))
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


@contextlib.contextmanager
def inflight(rid):
    """Marking steps, also each request's time in the handler: requests overlap
    there, so a start/end range, which unlike push and pop need not nest."""
    if not (_capturing and MARKS == "steps" and rid is not None):
        yield
        return
    import torch

    window = torch.cuda.nvtx.range_start(f"bench/inflight:{rid}")
    try:
        yield
    finally:
        torch.cuda.nvtx.range_end(window)


# ---- hooks of every run -------------------------------------------------------
def section(label):
    """NVTX section while capturing."""

    def make(original):
        def wrapped(*args, **kwargs):
            if not _capturing:
                return original(*args, **kwargs)
            with nvtx("section", getattr(_context, "rid", None), label):
                return original(*args, **kwargs)

        return wrapped

    return make


def add_runtime(original):
    def wrapped(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        result.internal_state["bench"] = runtime(self)
        return result

    return wrapped


def count_forward(original):
    traced = section("model")(original)

    def wrapped(self, batch, *args, **kwargs):
        result = traced(self, batch, *args, **kwargs)
        kind = "decode" if batch.forward_mode.is_decode() else "prefill"
        mode = "graph" if result.can_run_graph else "eager"
        _counts[f"forward.{kind}.{mode}"] += 1
        if _running is not None:  # rows include every beam; batch.reqs only leaders
            _running["rows"] = batch.batch_size
        if kind == "decode":
            _counts["forward.decode.rows"] += batch.batch_size
        if kind == "decode" and _running_beams is not None:
            name = "beam.decode" if _running_beams == "beam" else "beam.mixed_decode"
            # The batch's beam inputs carry the trie levels when the head decodes it.
            trie = getattr(getattr(batch, "beam", None), "trie_levels", None)
            _counts[name] += 1
            _counts[f"{name}.graph"] += bool(result.can_run_graph)
            _counts[f"{name}.trie_head"] += trie is not None
        return result

    return wrapped


def record_finalize(original):
    traced = section("beam_history")(original)

    def wrapped(self, *args, **kwargs):
        result = traced(self, *args, **kwargs)
        _counts["beam.device_history"] += bool(getattr(self, "device_history", False))
        _observed["length_penalty"] = self.length_penalty
        return result

    return wrapped


def note_schedule(original):
    def wrapped(self, *args, **kwargs):
        global _scheduled_ns
        _scheduled_ns = time.perf_counter_ns()
        return original(self, *args, **kwargs)

    return wrapped


def open_step(original):
    """A step's record from its batch; its forward adds the rows (count_forward)."""

    def wrapped(self, *args, **kwargs):
        global _running, _running_beams
        batch = args[0] if args else kwargs["batch"]
        decode = batch.forward_mode.is_decode()
        _running_beams = beams_of(batch) if decode else None
        step = {
            "kind": "decode" if decode else "prefill",
            "requests": list(dict.fromkeys(str(req.rid) for req in batch.reqs)),
            "rows": None,
            "tokens": None if decode else batch.extend_num_tokens,
            "scheduled_ns": _scheduled_ns,
            "launched_ns": time.perf_counter_ns(),
            "finished_ns": None,
        }
        _open_steps[id(batch)] = _running = step
        try:
            return original(self, *args, **kwargs)
        finally:
            _running = _running_beams = None

    return wrapped


def beams_of(batch):
    """Whose requests a decode batch holds: "beam" if all are beam requests,
    "mixed" if some are ordinary requests, None if none is a beam request."""
    beam = [getattr(req, "beam_group", None) is not None for req in batch.reqs]
    if not any(beam):
        return None
    return "beam" if all(beam) else "mixed"


def close_step(original):
    def wrapped(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        finally:
            batch = args[0] if args else kwargs["batch"]
            step = _open_steps.pop(id(batch), None)
            if step is not None:
                step["finished_ns"] = time.perf_counter_ns()
                _steps.append(step)

    return wrapped


def keep_step(original):
    # The overlap scheduler processes a copy of each batch after launching the next.
    def wrapped(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if id(self) in _open_steps:  # the copy's results end the step, not the batch's
            _open_steps[id(result)] = _open_steps.pop(id(self))
        if id(self) in _batch_phase:
            _batch_phase[id(result)] = _batch_phase.pop(id(self))
        return result

    return wrapped


def taken(records):
    """The records gathered since the last call, which /pilot/runtime hands over."""
    copy = records.copy()
    records.clear()
    return copy


# ---- profile-only hooks ------------------------------------------------------
def capture_started(original):
    def wrapped(self, *args, **kwargs):
        global _capturing
        result = original(self, *args, **kwargs)
        _batch_phase.clear()
        _decode_steps.clear()
        _capturing = bool(self.profile_in_progress)
        return result

    return wrapped


def capture_stopped(original):
    def wrapped(self, *args, **kwargs):
        global _capturing
        try:
            return original(self, *args, **kwargs)
        finally:
            _capturing = False
            _batch_phase.clear()
            _decode_steps.clear()

    return wrapped


def batch_phase(batch, advance=False, preparation=None):
    """(request ID, "prefill" | "decode_<k>") for a batch holding one request; when
    marking steps, (step window, "prefill" | "decode") for any batch."""
    if MARKS == "steps":
        if not _window:
            return None, None
        decode = preparation == "decode" or (
            preparation is None and batch.forward_mode.is_decode()
        )
        unit = (str(_window[0]), "decode" if decode else "prefill")
        if advance:
            _batch_phase[id(batch)] = unit
        return unit
    ids = {str(req.rid) for req in getattr(batch, "reqs", ())}
    if len(ids) != 1:
        return None, None
    rid = ids.pop()
    decode = preparation == "decode" or (
        preparation is None and batch.forward_mode.is_decode()
    )
    step = _decode_steps.get(rid, 0) + 1 if decode else 0
    label = f"decode_{step}" if decode else "prefill"
    if advance:
        _decode_steps[rid] = step
        _batch_phase[id(batch)] = (rid, label)
    return rid, label


_windows = iter(range(1, 1 << 62))  # step window numbers


def open_window(original):
    """Marking steps: a window opens when the scheduler starts choosing a batch and,
    if it chose one, stays open until the batch's results are processed. It spans
    several calls, between which an engine may push and pop ranges of its own,
    so it is a start/end range, which no pop can close."""

    def wrapped(self, *args, **kwargs):
        if MARKS != "steps" or not _capturing or _window:
            return original(self, *args, **kwargs)
        import torch

        number = next(_windows)
        _window[:] = [number, torch.cuda.nvtx.range_start(f"bench/step:{number}")]
        chosen = original(self, *args, **kwargs)
        if chosen.batch_to_run is None:  # an idle iteration: the trace drops it
            torch.cuda.nvtx.range_end(_window[1])
            _window.clear()
        return chosen

    return wrapped


def close_window(original):
    def wrapped(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        finally:
            if _window:
                import torch

                torch.cuda.nvtx.range_end(_window[1])
                _window.clear()

    return wrapped


def batch_scope(mode, label):
    """NVTX phase and section around a batch step; mode says how to find it."""

    def make(original):
        def wrapped(self, *args, **kwargs):
            if not _capturing:
                return original(self, *args, **kwargs)
            # ScheduleBatch methods run on the batch; Scheduler methods take it.
            on_batch = mode in ("prefill", "decode")
            batch = self if on_batch else args[0] if args else kwargs["batch"]
            if mode == "result":
                fallback = (batch_phase(batch)[0], "result")
                rid, phase = _batch_phase.pop(id(batch), fallback)
            else:
                preparation = None if mode == "run" else mode
                rid, phase = batch_phase(batch, mode == "run", preparation)
            previous, _context.rid = getattr(_context, "rid", None), rid
            try:
                with nvtx("phase", rid, phase), nvtx("section", rid, label):
                    return original(self, *args, **kwargs)
            finally:
                _context.rid = previous

        return wrapped

    return make


# ---- HTTP routes -------------------------------------------------------------
def ready_route(http_server):
    from fastapi.responses import JSONResponse

    async def ready():
        manager = http_server._global_state.tokenizer_manager
        up = (
            str(manager.server_status) == "ServerStatus.Up"
            and not manager.gracefully_exit
        )
        return JSONResponse({"ready": up}, status_code=200 if up else 503)

    return ready


def runtime_route(http_server):
    from fastapi.responses import JSONResponse

    async def runtime_snapshot():
        states = await http_server._global_state.tokenizer_manager.get_internal_state()
        # Request times are this HTTP process's; step times come from the scheduler.
        snapshot = {"pid": os.getpid(), **states[0]["bench"]}
        return JSONResponse({**snapshot, "requests": taken(_requests)})

    return runtime_snapshot


def config_route(http_server):
    from fastapi.responses import JSONResponse

    async def config_snapshot():
        # The client reads this once, after the measured requests. resolved_dict()
        # gives the values a resolving ServerArgs (upstream SGLang) runs with;
        # older ones resolve their fields in place.
        args = http_server._global_state.tokenizer_manager.server_args
        resolved = getattr(args, "resolved_dict", None)
        if callable(resolved):
            snapshot = configuration(
                resolved(), "ServerArgs.resolved_dict()", os.environ
            )
        else:
            snapshot = configuration(args, "ServerArgs fields", os.environ)
        return JSONResponse(snapshot)

    return config_snapshot


def request_range(original):
    async def wrapped(*args, **kwargs):
        obj = kwargs.get("obj", args[0] if args else None)
        rid = getattr(obj, "rid", None)
        started = time.perf_counter_ns()
        try:  # requests overlap under load: no request window there, but inflight
            with nvtx("request", rid if MARKS == "requests" else None), inflight(rid):
                return await original(*args, **kwargs)
        finally:
            if rid is not None:
                _requests[str(rid)] = [started, time.perf_counter_ns()]

    return wrapped


def capture_route(active):
    def make(original):
        async def wrapped(*args, **kwargs):
            global _capturing
            if active:
                response = await original(*args, **kwargs)
                if 200 <= getattr(response, "status_code", 200) < 300:
                    _capturing = True
                return response
            try:
                return await original(*args, **kwargs)
            finally:
                _capturing = False

        return wrapped

    return make


def install_routes(http_server):
    wrappers = {}
    for path, hook, profile_only, adds in routes(http_server):
        if profile_only and not PROFILE:
            continue
        if path.startswith("/pilot/"):
            http_server.app.add_api_route(path, hook, methods=["GET"])
        else:
            wrappers[path] = hook
        kind = "profile" if profile_only else "always"
        print(f"[bench] route {path} ({kind}): {adds}", flush=True)
    for route in http_server.app.routes:
        make = wrappers.pop(getattr(route, "path", None), None)
        if make:
            wrapped = functools.wraps(route.endpoint)(make(route.endpoint))
            dependency = route.dependant  # codespell:ignore dependant
            route.endpoint = dependency.call = wrapped
    if wrappers:
        raise RuntimeError(
            f"unsupported SGLang revision: routes {sorted(wrappers)} are missing"
        )


# ---- runtime snapshot (/pilot/runtime) ----------------------------------------
def _class(value):
    return type(value).__name__ if value is not None else None


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def catalog_status(scheduler):
    coordinator = getattr(scheduler, "beam_coordinator", None)
    trie = getattr(coordinator, "trie_constraint", None)
    return trie and {
        "active": True,
        "source": trie.config.tensor_path,
        "items": list(trie.level_cardinalities)[-1],
    }


def phase_attention_backend(runner, phase):
    backend = runner.attn_backend
    child = getattr(runner, f"{phase}_attn_backend", None)
    child = child or getattr(backend, f"{phase}_backend", None)
    # FlashInfer stores kernel selectors as strings. Hybrid backends store
    # the actual phase-specific attention objects in these fields.
    return backend if child is None or isinstance(child, str) else child


def runtime(scheduler):
    """Facts read from the running scheduler; the client checks and reports them."""
    import sglang

    runner = scheduler.tp_worker.model_runner
    return {
        "sglang": sglang.__file__,
        "packages": {name: _version(name) for name in PACKAGES.split()},
        "attention": {
            phase: _class(phase_attention_backend(runner, phase))
            for phase in ("prefill", "decode")
        },
        "dtype": str(runner.dtype).removeprefix("torch."),
        "overlap": scheduler.enable_overlap,
        "catalog": catalog_status(scheduler),
        "length_penalty": _observed.get("length_penalty"),
        "counters": dict(_counts),
        "steps": taken(_steps),
        "patches": [patch.target for patch in applied],
    }


# ---- launch --------------------------------------------------------------------
applied: list[Patch] = []  # in the scheduler process, where runtime() runs


def run_scheduler_process(*args, **kwargs):
    """Spawn target: patch the scheduler process, then run SGLang's own."""
    applied.extend(apply(patches(), PROFILE))
    from sglang.srt.managers.scheduler import run_scheduler_process as native

    return native(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    from sglang.srt.entrypoints import http_server
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import kill_process_tree

    config = RunConfig.read(args.config)
    settings = {
        **config.solution.server_settings,
        **SGLangAdapter().server_args(config, args.port),
    }
    server_args = ServerArgs(**settings)
    if server_args.tp_size != 1:
        raise ValueError("NVTX phases need tp_size=1")
    install_routes(http_server)
    try:
        http_server.launch_server(
            server_args, run_scheduler_process_func=run_scheduler_process
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    # Run the importable module, not this copy named __main__: the scheduler
    # process imports the hooks by module name, and their state must live there.
    from bench.engines import sglang

    sglang.main()
