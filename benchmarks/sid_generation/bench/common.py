# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Constants and helpers shared by the host runner and the container client."""

import http.client
import json
import math
import statistics
from pathlib import Path
from typing import NamedTuple

# NVTX ranges: bench/request:<rid>, bench/phase:<rid>:<phase>, bench/section:<rid>:<name>
MARKER = "bench"
# Where a request's latency goes, in order (bench.client.timeline).
PHASES = ("outside", "queue", "prefill", "decode", "return")
TRIE_HEAD_FILE = "trie_output_head.safetensors"  # generated alongside model weights
# JIT and model caches; the runner points each at a per-image directory.
CACHE_ENV = """XDG_CACHE_HOME HF_HOME TORCH_HOME TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR
    TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH FLASHINFER_WORKSPACE_BASE TVM_FFI_CACHE_DIR
    CUTE_DSL_CACHE_DIR QUACK_CACHE_DIR SGLANG_CACHE_DIR SGLANG_JIT_CACHE_DIR
    NUMBA_CACHE_DIR MPLCONFIGDIR""".split()


# The server processes that run under Nsight Systems, and what the server marks
# in each (BENCH_PROFILE for its launcher): every request, or every engine step.
PROFILES = {"profile": "requests", "load_profile": "steps"}


class Step(NamedTuple):
    """One engine step of a concurrency level. results.json.gz saves it as a
    list in this order (bench.client.timeline writes it, results.load reads it)."""

    kind: str  # "prefill" or "decode"
    requests: int
    rows: int | None  # rows of the batch; a decode step has one per beam
    tokens: int | None  # prompt tokens of a prefill step, where the engine says
    schedule_ms: float  # from choosing the batch to launching it
    ms: float  # the whole step


def fail(message):
    raise ValueError(message)


def call(port, method, path, body=None, timeout=60, text=False, headers=None):
    """HTTP request to a local server; returns parsed JSON, or the raw body if text."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        data = None if body is None else json.dumps(body).encode()
        request_headers = {"Content-Type": "application/json"} if data else {}
        request_headers.update(headers or {})
        connection.request(method, path, data, request_headers)
        response = connection.getresponse()
        payload = response.read()
    finally:
        connection.close()
    if response.status != 200:
        raise RuntimeError(f"{method} {path}: HTTP {response.status} {payload[:300]!r}")
    return payload if text else json.loads(payload)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, indent=2):
    """Write atomically so an interrupted run never leaves truncated JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=indent, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def quantile(values, q):
    """Linear interpolation between order statistics at position (n - 1) * q."""
    return interpolate(sorted(values), q)


def interpolate(ordered, q):
    """quantile() of values already sorted ascending."""
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(values):
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "p50": quantile(values, 0.5),
        "p95": quantile(values, 0.95),
        "p99": quantile(values, 0.99),
        "max": max(values),
    }
