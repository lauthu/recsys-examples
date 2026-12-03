# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU GRLLM with a single atomic beam_search call per batch."""

import os

from bench.config import check
from bench.engines.patching import Patch, apply
from bench.engines.vllm_gr_server import PilotWorker

_counts = {"decode.graph_replays": 0, "cuda.graph_replays": 0}


def count(key):
    def hook(original):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            _counts[key] += 1
            return result

        return wrapped

    return hook


class Worker:
    def offline_install(self):
        apply(
            [
                Patch(
                    "vllm_gr.v1.worker.cuda.beam_decode_graph:BeamDecodeGraph.replay",
                    count("decode.graph_replays"),
                    "count GR decode replays",
                ),
                Patch(
                    "torch.cuda:CUDAGraph.replay",
                    count("cuda.graph_replays"),
                    "count CUDA graph launches in the worker",
                ),
            ],
            False,
        )

    def offline_freeze(self):
        return PilotWorker.pilot_freeze_gc(self)

    def offline_runtime(self):
        import gc

        cfg = self.vllm_config
        layers = [
            layer.impl
            for layer in cfg.compilation_config.static_forward_context.values()
            if getattr(layer, "impl", None) is not None
        ]
        check(layers, "no initialized attention layers in vLLM worker")
        impls = sorted({f"{type(x).__module__}.{type(x).__name__}" for x in layers})
        check(
            all(x.endswith(".BeamAttentionImpl") for x in impls),
            f"unexpected attention layers: {impls}",
        )
        check(
            type(self.model_runner).__name__ == "CudaGRModelRunnerV2",
            "expected the V2 beam runner",
        )
        return dict(
            attention={"prefill": impls, "decode": impls},
            model_runner=type(self.model_runner).__name__,
            capacity={
                "max_model_len": cfg.model_config.max_model_len,
                "max_num_seqs": cfg.scheduler_config.max_num_seqs,
                "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens,
                "gpu_memory_utilization": cfg.cache_config.gpu_memory_utilization,
            },
            flash_attention_versions={
                phase: sorted({str(getattr(x, attr)) for x in layers})
                for phase, attr in (
                    ("prefill", "prefill_flash_attn_version"),
                    ("decode", "vllm_flash_attn_version"),
                )
            },
            dtype=str(next(self.get_model().parameters()).dtype).removeprefix("torch."),
            prefix_cache=cfg.cache_config.enable_prefix_caching,
            gc_frozen=gc.get_freeze_count() > 0,
            counters=dict(_counts),
        )


class Driver:
    def __init__(self, cell, prompts):
        settings = dict(cell["solution"]["server_settings"])
        settings.pop("model_runner", None)
        memory = settings.pop("gpu_memory_utilization", 0.5)
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        from vllm.inputs import tokens_input
        from vllm_gr.entrypoints.gr import GRLLM
        from vllm_gr.sampling_params import BeamSearchParams

        b, w, length, steps = (
            cell[k]
            for k in ("batch_size", "beam_width", "context_length", "output_tokens")
        )
        self.expect_decode_graph = (
            settings.get("beam_graph_enabled", True) and steps > 1
        )
        self.prompts = [tokens_input(row.copy()) for row in prompts]
        # The shared inputs already include any scenario-specified boundary.
        # Optional native begin/end wrappers would add an extra position.
        self.params = BeamSearchParams(
            beam_width=w,
            max_tokens=steps,
            begin_token=None,
            end_token=None,
            temperature=0.0,
            ignore_eos=True,
        )
        self.engine = GRLLM(
            model="/model",
            trust_remote_code=True,
            dtype=cell["dtype"],
            seed=cell["seed"],
            gr={
                **settings,
                "constraint_mode": "none",
                "worker_decision": True,
                "beam_width": [w] * steps,
                "candidate_width": [w] * steps,
                "max_decode_steps": steps,
                "beam_batch_sizes": sorted({1, b}),
                "prefill_token_buckets": [b * length],
            },
            attention_config={"backend": "CUSTOM"},
            async_scheduling=True,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            max_model_len=max(8192, length + steps),
            max_num_batched_tokens=max(8192, length + steps, b * length, b * w),
            max_num_seqs=max(w, b),
            max_logprobs=w,
            gpu_memory_utilization=memory,
            distributed_executor_backend="uni",
            worker_extension_cls="bench.offline.vllm_gr.Worker",
        )
        self.engine.collective_rpc("offline_install")

    def generate(self):
        return self.engine.beam_search(self.prompts, self.params, output_mode="full")

    def beams(self, outputs, runtime):
        result = []
        for prompt, output in zip(self.prompts, outputs, strict=True):
            ids = prompt["prompt_token_ids"]
            row = []
            for sequence in output.sequences:
                # The public full-output API materializes the prompt lazily.
                check(
                    sequence.orig_prompt["prompt_token_ids"] == ids,
                    "vllm-gr returned a different prompt",
                )
                row.append((sequence.tokens[len(ids) :], sequence.cum_logprob))
            result.append(row)
        return result

    def freeze(self):
        (ok,) = self.engine.collective_rpc("offline_freeze")
        check(ok, "vllm-gr worker GC freeze failed")

    def runtime(self):
        (facts,) = self.engine.collective_rpc("offline_runtime")
        counts = facts["counters"]
        # This GR beam-only worker has one prefill stage, then decode stages.
        # Count total graph launches independently of GR's decode wrapper.
        counts["other_cuda.graph_replays"] = (
            counts["cuda.graph_replays"] - counts["decode.graph_replays"]
        )
        return facts

    def close(self):
        self.engine.shutdown()
