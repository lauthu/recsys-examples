# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A scenario expands into fixed whole-batch measurements for any solution."""

import itertools
from dataclasses import dataclass

from bench.config import Model, check
from bench.test_data import Prompt


@dataclass(frozen=True)
class Sweep:
    context_length: list[int]
    beam_width: list[int]
    batch_size: list[int] | None = None

    def __post_init__(self):
        for axis in (self.context_length, self.beam_width):
            check(axis and min(axis) > 0, "sweep axes must contain positive values")


@dataclass(frozen=True)
class Workload:
    batch_size: int | list[int]
    output_tokens: int
    seed: int
    prompt: Prompt
    max_output_tokens: int | None = None
    sweeps: list[Sweep] | None = None
    context_length: int | None = None
    beam_width: int | None = None

    def __post_init__(self):
        sizes = self.sizes
        check(
            sizes and min(sizes) >= 1 and len(sizes) == len(set(sizes)),
            "invalid batch_size",
        )
        if self.sweeps is None:
            check(
                self.context_length is not None
                and self.context_length > 0
                and self.beam_width is not None
                and self.beam_width > 0,
                "specify context_length and beam_width or sweeps",
            )
        else:
            for sweep in self.sweeps:
                if sweep.batch_size is not None:
                    check(
                        sweep.batch_size and set(sweep.batch_size) <= set(sizes),
                        "sweep.batch_size must select workload.batch_size values",
                    )
            check(
                self.sweeps and self.context_length is None and self.beam_width is None,
                "specify either scalar shape or sweeps",
            )
        check(
            self.output_tokens > 0 and self.seed >= 0,
            "invalid workload",
        )
        check(
            self.max_output_tokens is None
            or self.output_tokens <= self.max_output_tokens,
            "output_tokens exceeds this workload's maximum",
        )

    @property
    def sizes(self):
        return (
            self.batch_size if isinstance(self.batch_size, list) else [self.batch_size]
        )

    def cells(self):
        if self.sweeps is None:
            return [(b, self.beam_width, self.context_length) for b in self.sizes]
        return list(
            dict.fromkeys(
                cell
                for sweep in self.sweeps
                for cell in itertools.product(
                    sweep.batch_size or self.sizes,
                    sweep.beam_width,
                    sweep.context_length,
                )
            )
        )


@dataclass(frozen=True)
class Runs:
    warmups: int
    samples: int

    def __post_init__(self):
        check(
            self.samples > 0 and self.warmups >= 0,
            "invalid runs.samples or runs.warmups",
        )


@dataclass(frozen=True)
class Scenario:
    mode: str
    model: Model
    workload: Workload
    runs: Runs

    def __post_init__(self):
        check(self.mode == "offline", "offline scenarios require mode: offline")


def validate_solution(solution, scenario):
    settings = solution.server_settings
    check(settings is not None, "offline solutions require server_settings")
    if solution.engine == "vllm-gr":
        check(
            set(settings)
            <= {
                "model_runner",
                "beam_graph_enabled",
                "prefill_graph_enabled",
                "gpu_memory_utilization",
            },
            "unsupported offline vllm-gr setting",
        )
        check(
            settings.get("model_runner", "v2") == "v2",
            "vllm-gr offline requires the V2 model runner",
        )
        memory = settings.get("gpu_memory_utilization", 0.5)
        check(
            type(memory) in (float, int) and 0 < memory <= 1,
            "gpu_memory_utilization must be in (0,1]",
        )
        for key in ("prefill_graph_enabled", "beam_graph_enabled"):
            check(type(settings.get(key, True)) is bool, f"{key} must be boolean")
        check(
            scenario.model.dtype in ("float16", "bfloat16"), "unsupported vllm-gr dtype"
        )
        check(
            max(w for _, w, _ in scenario.workload.cells()) <= 1024,
            "unsupported vllm-gr beam width",
        )
    elif solution.engine == "sglang":
        from bench.engines.sglang import SGLangAdapter

        check(
            not (settings.keys() & SGLangAdapter.managed_settings),
            "solution sets a runner-managed SGLang setting",
        )
        check(
            settings.get("tp_size", 1) == 1
            and settings.get("disable_radix_cache", True) is True,
            "requires single-GPU SGLang with prefix caching disabled",
        )
        check(
            min(w for _, w, _ in scenario.workload.cells()) > 1,
            "SGLang beam search requires width > 1",
        )
    else:
        raise ValueError(f"unsupported offline engine {solution.engine}")
