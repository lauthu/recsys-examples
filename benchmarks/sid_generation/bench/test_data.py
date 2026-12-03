# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Effective token IDs delivered to every engine, including optional boundaries."""

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    source: str
    batch_rows: str
    text: str | None = None
    padding: str | None = None
    boundary_token: str | None = None

    def __post_init__(self):
        if self.source not in ("text", "seeded") or self.batch_rows not in (
            "identical",
            "distinct",
        ):
            raise ValueError("invalid prompt source or batch_rows")
        if self.source == "text" and (not self.text or not self.padding):
            raise ValueError(
                "text prompts require text and a single-token padding string"
            )
        if self.source == "seeded" and (
            self.text is not None or self.padding is not None
        ):
            raise ValueError("seeded prompts do not use text or padding")


def allowed_tokens(model_config):
    special = set()
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        value = model_config.get(key)
        special.update(value if isinstance(value, list) else [value])
    return [t for t in range(model_config["vocab_size"]) if t not in special]


class PromptBuilder:
    """Tokenizer-dependent preparation and one deterministic seeded stream."""

    def __init__(self, spec, seed, model_config, tokenizer=None):
        self.spec = spec
        self.rng = random.Random(seed)
        self.tokenizer = tokenizer
        self.vocab = model_config["vocab_size"]
        self.allowed = allowed_tokens(model_config) if spec.source == "seeded" else None
        self.boundary = None
        if spec.boundary_token is not None:
            self.boundary = tokenizer.convert_tokens_to_ids(spec.boundary_token)
            if (
                self.boundary is None
                or tokenizer.convert_ids_to_tokens(self.boundary) != spec.boundary_token
            ):
                raise ValueError(f"unknown boundary token {spec.boundary_token}")
        self.pad = None
        if spec.source == "text":
            padding = tokenizer.encode(spec.padding, add_special_tokens=False)
            if len(padding) != 1:
                raise ValueError("padding must encode as one token")
            self.pad = padding[0]
        self.repeated = {}

    def row(self, length, index):
        if length in self.repeated:
            return self.repeated[length].copy()
        count = length - int(self.boundary is not None)
        if count < 0:
            raise ValueError("context_length cannot fit the boundary")
        if self.spec.source == "seeded":
            ids = self.rng.choices(self.allowed, k=count)
        else:
            text = self.spec.text
            if self.spec.batch_rows == "distinct":
                text = f"{text} {index}"
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            ids = tokens[-count:] if count else []
            ids = [self.pad] * (count - len(ids)) + ids
        if self.boundary is not None:
            ids.append(self.boundary)
        if any(type(t) is not int or not 0 <= t < self.vocab for t in ids):
            raise ValueError("prompt token is outside the checkpoint vocabulary")
        if self.spec.batch_rows == "identical":
            self.repeated[length] = ids.copy()
        return ids


def prompt_tokenizer(spec, model_path):
    if spec.source == "seeded" and spec.boundary_token is None:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def make_batch(spec, size, length, seed, model_config, tokenizer):
    builder = PromptBuilder(spec, seed, model_config, tokenizer)
    rows = [builder.row(length, i) for i in range(size)]
    if spec.batch_rows == "distinct" and len({tuple(row) for row in rows}) != size:
        raise ValueError("distinct rows collided after truncation")
    return rows


def block_layout(scenario):
    """(warmup rows, rows) of each concurrency's block of requests (a level):
    every block holds the warmups the largest concurrency sends, then the
    measured requests, which so start at the same row in every block."""
    runs = scenario.runs
    warmups = runs.warmups_at(max(scenario.workload.levels))
    return warmups, warmups + max(runs.samples, runs.profile_requests)


def make_workload(scenario, model_config, model_path=None):
    """Seeded random token IDs without special tokens, identical for every engine.

    Each concurrency gets a separate block of request IDs. The default
    seeded stream advances across blocks. With min_context_length, the
    seeded lengths are the same in every block.
    """
    workload = scenario.workload
    spec = workload.prompt or Prompt("seeded", "distinct")
    builder = PromptBuilder(
        spec, workload.seed, model_config, prompt_tokenizer(spec, model_path)
    )
    count = block_layout(scenario)[1]
    lengths = [workload.context_length] * count
    if workload.min_context_length is not None:
        draw = random.Random(f"{workload.seed}/lengths")
        low, high = workload.min_context_length, workload.context_length
        lengths = [draw.randint(low, high) for _ in range(count)]
    return [
        {
            "request_id": f"request-{i}",
            "input_ids": builder.row(lengths[i % count], i),
        }
        for i in range(count * len(workload.levels))
    ]


def write_batches(directory):
    """Prepare a grid once with the baseline image's tokenizer, outside GPU runs."""
    from bench.common import read_json, write_json

    plan = read_json(directory / "plan.json")
    spec = Prompt(**plan["prompt"])
    tokenizer = prompt_tokenizer(spec, "/model")
    model = read_json("/model/config.json")
    for size, length in plan["shapes"]:
        rows = make_batch(spec, size, length, plan["seed"], model, tokenizer)
        path = directory / f"b{size}_l{length}.json"
        if path.exists():
            if read_json(path) != rows:
                raise ValueError(f"effective prompt IDs changed for {path.name}")
        else:
            write_json(path, rows, indent=None)


if __name__ == "__main__":
    from pathlib import Path

    write_batches(Path("/inputs"))
