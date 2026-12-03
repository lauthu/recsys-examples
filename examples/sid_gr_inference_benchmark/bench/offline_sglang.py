# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one fixed-size batch configuration inside the pinned SGLang image."""

import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter


def prompt_ids(tokenizer, text, length):
    """Match vLLM-GR's offline make_prompt and the SID begin ID its processor adds."""
    tokens = tokenizer.encode(text, add_special_tokens=False)[-(length - 1) :]
    padding = tokenizer.encode("\n", add_special_tokens=False)
    begin = tokenizer.convert_tokens_to_ids("<|sid_begin|>")
    if len(padding) != 1 or begin in (None, tokenizer.unk_token_id):
        raise ValueError("the checkpoint needs one newline ID and a SID begin ID")
    return padding * (length - 1 - len(tokens)) + tokens + [begin]


def check_outputs(outputs, batch, width, steps):
    if len(outputs) != batch:
        raise ValueError(f"expected {batch} prompt outputs, got {len(outputs)}")
    for output in outputs:
        beams = output["meta_info"]["beam_results"]
        if len(beams) != width:
            raise ValueError(f"expected {width} beams, got {len(beams)}")
        for beam in beams:
            if len(beam["output_ids"]) != steps or not math.isfinite(
                beam["meta_info"]["sequence_score"]
            ):
                raise ValueError("invalid SID length or score")


def main(path):
    from sglang.srt.entrypoints.engine import Engine
    from transformers import AutoTokenizer

    config = json.loads(path.read_text())
    batch, width, length = config["cell"]
    steps = config["output_tokens"]
    ids = prompt_ids(
        AutoTokenizer.from_pretrained("/model", trust_remote_code=True),
        config["prompt"],
        length,
    )
    prompts = [ids.copy() for _ in range(batch)]
    params = dict(beam_width=width, n=width, max_new_tokens=steps, ignore_eos=True)
    settings = dict(config["engine_settings"])
    settings.update(
        dtype=config["dtype"],
        max_running_requests=2 * batch * (width + 1),
        cuda_graph_bs_decode=[width * i for i in range(1, batch + 1)],
        cuda_graph_bs_prefill=[length * i for i in range(1, batch + 1)],
    )
    if batch * length >= 16384:
        settings["max_prefill_tokens"] = batch * (length + steps + 1)
    engine = Engine(model_path="/model", **settings)
    runs = []
    try:
        for _ in range(config["warmup_batches"]):
            engine.generate(input_ids=prompts, sampling_params=params)
        engine.freeze_gc()
        for i in range(config["measured_batches"]):
            started = perf_counter()
            outputs = engine.generate(input_ids=prompts, sampling_params=params)
            elapsed = (perf_counter() - started) * 1000
            check_outputs(outputs, batch, width, steps)
            runs.append(
                dict(run=i + 1, batch_latency_ms=elapsed, returned_beams=batch * width)
            )
    finally:
        engine.shutdown()
    result = dict(
        batch_size=batch,
        beam_width=width,
        input_len=length,
        generated_steps=steps,
        warmup_runs=config["warmup_batches"],
        repeat=config["measured_batches"],
        prompt_ids_sha256=hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest(),
        engine_settings=settings,
        runs=runs,
    )
    (path.parent / "raw.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
