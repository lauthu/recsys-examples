# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One synchronous SGLang Engine.generate call per fixed-size batch."""

import gc
import os

from bench.config import check
from bench.engines import sglang as http
from bench.engines.patching import Patch, apply

KNOWN_BACKENDS = {
    "fa3": "FlashAttentionBackend",
    "fa4": "FlashAttentionBackend",
    "flashinfer": "FlashInferAttnBackend",
}


def state(original):
    def wrapped(scheduler, *args, **kwargs):
        response = original(scheduler, *args, **kwargs)
        facts = http.runtime(scheduler)
        runner = scheduler.tp_worker.model_runner
        backend = runner.attn_backend
        implementations = {
            phase: getattr(backend, phase + "_backend", backend)
            for phase in ("prefill", "decode")
        }
        kernel = getattr(implementations["decode"], "shared_context_kernel", None)
        response.internal_state["bench"] = {
            "flash_attention_versions": {
                phase: getattr(impl, "fa_impl_ver", None)
                for phase, impl in implementations.items()
            },
            "attention_classes": {
                phase: [base.__name__ for base in type(impl).__mro__]
                for phase, impl in implementations.items()
            },
            "shared_context_kernel": (
                f"{kernel.__module__}.{kernel.__name__}" if kernel else None
            ),
            "attention": facts["attention"],
            "dtype": facts["dtype"],
            "length_penalty": facts["length_penalty"],
            "prefix_cache": not scheduler.server_args.disable_radix_cache,
            "gc_frozen": gc.get_freeze_count() > 0,
            "counters": {
                "decode.graph_replays": facts["counters"]["forward.decode.graph"],
                "prefill.graph_replays": facts["counters"]["forward.prefill.graph"],
            },
        }
        return response

    return wrapped


def scheduler_process(*args, **kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process

    apply(
        [
            Patch(
                "sglang.srt.managers.scheduler:Scheduler.get_internal_state",
                state,
                "worker runtime facts",
            ),
            Patch(
                "sglang.srt.model_executor.model_runner:ModelRunner.forward",
                http.count_forward,
                "actual graph/eager forwards",
            ),
            Patch(
                "sglang.srt.beam_search.beam_group:BeamGroup.finalize",
                http.record_finalize,
                "observed score length penalty",
            ),
        ],
        False,
    )
    return run_scheduler_process(*args, **kwargs)


class Driver:
    def __init__(self, cell, prompts):
        from sglang.srt.entrypoints.engine import Engine

        class ObservedEngine(Engine):
            run_scheduler_process_func = staticmethod(scheduler_process)

        b, w, length, steps = (
            cell[k]
            for k in ("batch_size", "beam_width", "context_length", "output_tokens")
        )
        settings = dict(cell["solution"]["server_settings"])
        check(
            settings.pop("disable_radix_cache", True) is True,
            "prefix caching must be disabled",
        )
        self.expect_decode_graph = (
            os.environ.get("SGLANG_ENABLE_BEAM_DECODE_GRAPH", "").lower() == "true"
            and steps > 1
        )
        if self.expect_decode_graph:
            os.environ.update(
                SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH=str(w),
                SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY=str(steps),
            )
        settings.update(
            dtype=cell["dtype"],
            random_seed=cell["seed"],
            disable_radix_cache=True,
            max_running_requests=2 * b * (w + 1),
            cuda_graph_bs_decode=sorted({w, b * w}),
            cuda_graph_bs_prefill=[b * length],
        )
        if b * length >= 16384:
            settings["max_prefill_tokens"] = b * (length + steps + 1)
        self.settings = settings
        self.request_ids = iter(
            [
                [f"batch-{sample}-row-{i}" for i in range(b)]
                for sample in range(cell["runs"]["warmups"] + cell["runs"]["samples"])
            ]
        )
        self.prompts = prompts
        self.params = dict(beam_width=w, n=w, max_new_tokens=steps, ignore_eos=True)
        self.engine = ObservedEngine(model_path="/model", **settings)

    def generate(self):
        self.current_ids = next(self.request_ids)
        return self.engine.generate(
            input_ids=self.prompts,
            sampling_params=self.params,
            rid=self.current_ids.copy(),
        )

    def beams(self, outputs, runtime):
        adapter = http.SGLangAdapter()
        return [
            adapter.beams(output, rid, runtime)
            for output, rid in zip(outputs, self.current_ids, strict=True)
        ]

    def freeze(self):
        self.engine.freeze_gc()

    def runtime(self):
        (worker,) = self.engine.get_server_info()["internal_states"]
        facts = worker["bench"]
        for phase in ("prefill", "decode"):
            requested = self.settings.get(phase + "_attention_backend")
            if requested in KNOWN_BACKENDS:
                check(
                    KNOWN_BACKENDS[requested] in facts["attention_classes"][phase],
                    f"unexpected {phase} backend: {facts}",
                )
            if requested in ("fa3", "fa4"):
                check(
                    facts["flash_attention_versions"][phase] == int(requested[-1]),
                    f"unexpected {phase} FlashAttention version",
                )
        return facts

    def close(self):
        self.engine.shutdown()
