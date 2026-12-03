# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-container measurement shared by both native blocking APIs."""

import gc
import hashlib
import importlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

from bench import validation
from bench.common import quantile, read_json, write_json
from bench.config import check

DRIVERS = {"sglang": "sglang", "vllm-gr": "vllm_gr"}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def measure(driver, cell, prompts, vocab_size, output):
    limits = SimpleNamespace(
        beam_width=cell["beam_width"], output_tokens=cell["output_tokens"]
    )
    latency, hashes, stored = [], [], {}

    def validate(outputs, facts):
        rows = driver.beams(outputs, facts)
        check(len(rows) == len(prompts), "wrong number of prompt results")
        for row in rows:
            validation.check(row, limits, vocab_size)
        return rows

    for _ in range(cell["runs"]["warmups"]):
        warm = driver.generate()
        validate(warm, driver.runtime())
        del warm
    driver.freeze()
    gc.collect()
    gc.freeze()
    before = driver.runtime()
    check(
        before["prefix_cache"] is False and before["gc_frozen"],
        "worker cache/GC policy differs",
    )
    check(
        before["dtype"] == cell["dtype"] and all(before["attention"].values()),
        "worker dtype/attention differs",
    )
    try:
        gc.disable()
        for _ in range(cell["runs"]["samples"]):
            start = perf_counter_ns()
            native = driver.generate()
            latency.append((perf_counter_ns() - start) / 1e6)
            # Only the API call is timed. Copy/validate lazy beam output and drop it
            # before the next sample so destructors do not fall inside its timer.
            facts = (
                before
                if before.get("length_penalty", 0) is not None
                else driver.runtime()
            )
            rows = validate(native, facts)
            refs = []
            for row in rows:
                key = digest(row)
                if key not in stored:
                    stored[key] = row
                refs.append(key)
            hashes.append(refs)
            del native, rows
    finally:
        gc.enable()
    after = driver.runtime()
    counters = {k: v - before["counters"][k] for k, v in after["counters"].items()}
    check(all(v >= 0 for v in counters.values()), "runtime counters regressed")
    if driver.expect_decode_graph:
        check(counters["decode.graph_replays"] > 0, "no measured decode graph replays")
    write_json(output / "beams.json", stored, indent=None)
    return dict(
        latency_ms=latency,
        p99_ms=quantile(latency, 0.99),
        prompt_sha256=digest(prompts),
        beam_hashes=hashes,
        runtime_before=before,
        runtime_after=after,
        measured_counters=counters,
    )


def main(path):
    cell = read_json(path)
    model = read_json("/model/config.json")
    prompt_file = path.parent / "prompts.json"
    check(
        hashlib.sha256(prompt_file.read_bytes()).hexdigest()
        == cell["prompt_file_sha256"],
        "prompt file differs from manifest",
    )
    prompts = read_json(prompt_file)
    check(
        len(prompts) == cell["batch_size"]
        and all(len(row) == cell["context_length"] for row in prompts),
        "incorrect prompt batch shape",
    )
    driver = importlib.import_module(
        "bench.offline." + DRIVERS[cell["solution"]["engine"]]
    ).Driver(cell, prompts)
    try:
        result = measure(driver, cell, prompts, model["vocab_size"], path.parent)
    finally:
        driver.close()
    write_json(path.parent / "raw.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
