# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from bench import engines
from bench.client import launch
from bench.config import CatalogPin
from bench.engines import vllm_gr_server as server
from bench.engines.patching import selected
from tests.fixtures import run_config


def test_launch_and_validation(monkeypatch):
    adapter = engines.get("vllm-gr")
    cfg = run_config("vllm-gr", dtype="float16")
    cfg = replace(
        cfg,
        solution=replace(cfg.solution, server_settings={"beam_graph_enabled": False}),
    )
    adapter.validate(cfg.solution, cfg.scenario)
    assert adapter.overlaps_steps(cfg.solution)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    argv, env = launch(adapter, cfg, 8123, "")
    assert "VLLM_USE_V2_MODEL_RUNNER" not in env
    assert "--async-scheduling" in argv and "--no-enable-chunked-prefill" in argv
    gr = json.loads(argv[argv.index("--gr-config") + 1])
    assert gr["beam_width"] == gr["candidate_width"] == [4]
    assert gr["beam_graph_enabled"] is False and gr["beam_batch_sizes"] == [1]
    for change, reason in [
        ({"model": replace(cfg.scenario.model, dtype="float32")}, "dtype"),
        ({"catalog": CatalogPin("e" * 64)}, "constraint table"),
        (
            {"workload": replace(cfg.workload, min_context_length=1)},
            "min_context_length",
        ),
        ({"workload": replace(cfg.workload, beam_widths=[1, 4])}, "beam_widths"),
        ({"workload": replace(cfg.workload, beam_width=1025)}, "1024"),
    ]:
        with pytest.raises(ValueError, match=reason):
            adapter.validate(cfg.solution, replace(cfg.scenario, **change))
    for settings in ({"prefill_graph_enabled": "true"}, {"async-scheduling": False}):
        with pytest.raises(ValueError):
            adapter.validate(
                replace(cfg.solution, server_settings=settings), cfg.scenario
            )


def test_native_completion_and_runtime_scores():
    adapter = engines.get("vllm-gr")
    row = {"request_id": "request-3", "input_ids": [15, 9]}
    payload = adapter.payload(row, run_config().workload)
    assert payload["prompt"] == row["input_ids"] and payload["return_token_ids"] is True
    assert adapter.endpoint == "/v1/completions" and payload["n"] == 4
    rid = row["request_id"]
    response = {
        "id": "cmpl-" + rid,
        "choices": [{"token_ids": [1, 2]}, {"token_ids": [2, 3]}],
    }
    out = [
        SimpleNamespace(
            request_id=response["id"],
            outputs=[SimpleNamespace(cumulative_logprob=x) for x in (-0.5, -2)],
        )
    ]
    assert server.read_scores(lambda: out)() is out
    runtime = {"beam_scores": server.take(server._scores)}
    assert adapter.beams(response, rid, runtime) == [([1, 2], -0.5), ([2, 3], -2)]
    with pytest.raises(ValueError, match="belong"):
        adapter.beams(response, "request-4", {})
    with pytest.raises(ValueError):
        adapter.beams(response, rid, {"beam_scores": {rid: [-0.5]}})


def test_hooks_pair_overlapping_dispatches_and_preserve_results():
    result = object()

    async def native(serving, request, raw_request):
        return result

    assert (
        asyncio.run(
            server.time_request(native)(
                None, SimpleNamespace(request_id="request-3"), None
            )
        )
        is result
    )
    start, end = server.take(server._requests)["request-3"]
    assert start <= end

    def frame(index):
        stage = SimpleNamespace(
            session_id="cmpl-request-3-gr-beam-v1-abc",
            dispatch_id=index,
            stage_index=index,
            kind=SimpleNamespace(value="prefill" if index == 0 else "decode"),
            num_prompt_tokens=12,
            beam_params=SimpleNamespace(beam_width=4),
        )
        return SimpleNamespace(gr_stage_metadata={"session": stage})

    frames = [frame(i) for i in (0, 1)]
    for output in frames:
        assert server.schedule(lambda x: x)(output) is output
    for output in reversed(frames):
        assert server.finish(lambda *a: result)(None, output) is result
    decode, prefill = server.take(server._steps)
    assert (decode["rows"], prefill["tokens"]) == (4, 12)
    assert decode["requests"] == prefill["requests"] == ["request-3"]
    assert prefill["launched_ns"] <= decode["scheduled_ns"] <= prefill["finished_ns"]
    targets = [p.target for p in selected(server.patches(), False)]
    assert all("GPUBeamStageRunner." not in t for t in targets)
    assert [
        p.target.rsplit(".", 1)[-1] for p in server.patches() if p.profile_only
    ] == ["execute", "sample"]
