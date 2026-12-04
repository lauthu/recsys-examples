# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One full-vocabulary Beam session per native HTTP completion."""

import json
import sys

from bench.common import call, fail
from bench.engines.adapter import AMBIENT, Adapter, sum_counters


class VllmGrAdapter(Adapter):
    name = "vllm-gr"
    title = "vLLM-GR"
    recipe = "images/Dockerfile.vllm-gr"
    endpoint = "/v1/completions"
    ambient = AMBIENT + ("VLLM_",)
    takes_server_settings = True
    managed_env = Adapter.managed_env | {
        "VLLM_PLUGINS",  # GR's native plugin must be loaded
        "VLLM_ENABLE_V1_MULTIPROCESSING",
        "VLLM_USE_V2_MODEL_RUNNER",  # use the pinned release's CUDA default
    }

    def validate(self, solution, scenario):
        if scenario.catalog is not None:
            fail("vllm-gr requires a tokenizer-bound constraint table for a catalog")
        if scenario.workload.min_context_length is not None:
            fail(
                "vllm-gr uses one prefill bucket and requires fixed lengths (min_context_length)"
            )
        if scenario.workload.beam_widths is not None:
            fail("vllm-gr requires its startup width for every request (beam_widths)")
        if scenario.workload.beam_width > 1024:
            fail("vllm-gr supports beam_width up to 1024")
        if scenario.model.dtype not in ("float16", "bfloat16"):
            fail("vllm-gr requires model.dtype float16 or bfloat16")
        for key, value in solution.server_settings.items():
            if key not in ("beam_graph_enabled", "prefill_graph_enabled"):
                fail(f"unsupported vllm-gr server setting {key}")
            if type(value) is not bool:
                fail(f"vllm-gr {key} must be a boolean")

    def overlaps_steps(self, solution):
        return True  # GRExecutionCapacity allows two outstanding dispatches.

    def server(self, config, port, profile):
        w = config.workload
        length = w.context_length + w.output_tokens
        # HTTP concurrency queues independent B=1 sessions. Only an explicit
        # multi-prompt POST would form an atomic Beam batch in this release.
        gr = {
            **config.solution.server_settings,
            "constraint_mode": "none",
            "beam_width": [w.beam_width],
            "candidate_width": [w.beam_width],
            "max_decode_steps": w.output_tokens,
            "beam_batch_sizes": [1],
            "prefill_token_buckets": [w.context_length],
        }
        argv = [
            sys.executable,
            "-m",
            "bench.engines.vllm_gr_server",
            "serve",
            "/model",
            "--gr",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            config.scenario.model.dtype,
            "--seed",
            str(w.seed),
            "--max-model-len",
            str(length),
            "--max-num-batched-tokens",
            str(max(length, w.beam_width)),
            "--max-num-seqs",
            "1",
            "--max-logprobs",
            str(w.beam_width),
            "--async-scheduling",
            "--no-enable-chunked-prefill",
            "--no-enable-prefix-caching",
            "--attention-backend",
            "CUSTOM",
            "--distributed-executor-backend",
            "uni",
            "--worker-extension-cls",
            "bench.engines.vllm_gr_server.PilotWorker",
            "--gr-config",
            json.dumps(gr),
        ]
        return argv, self.environment(config, profile)

    def payload(self, row, workload):
        return {
            "request_id": row["request_id"],
            "model": "/model",
            "prompt": row["input_ids"],
            "use_beam_search": True,
            "n": workload.beam_width,
            "temperature": 0.0,
            "max_tokens": workload.output_tokens,
            "ignore_eos": True,
            "return_token_ids": True,
        }

    def beams(self, response, rid, runtime):
        if response["id"] != f"cmpl-{rid}":
            fail(f"response does not belong to {rid}")
        # Consume the transient scores so the saved runtime does not duplicate beams.
        scores = runtime["beam_scores"].pop(rid)
        return [
            (c["token_ids"], s)
            for c, s in zip(response["choices"], scores, strict=True)
        ]

    def freeze_gc(self, config, port):
        reply = call(port, "POST", "/pilot/freeze_gc")
        return reply["frozen"]

    def profile(self, config, port, start):
        call(port, "POST", f"/pilot/profile/{'start' if start else 'stop'}")

    def graph_usage(self, rounds):
        counts = sum_counters(rounds)
        return f"{counts['decode.graph_replays']} full decode graph dispatches"
