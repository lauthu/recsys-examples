# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure native whole-batch beam-search calls using suite checkpoint and image pins."""

import argparse
import dataclasses
import fcntl
import itertools
import math
import os
import platform
import shlex
import statistics
import subprocess
from pathlib import Path
from typing import Any

from bench import machine, provenance
from bench.common import read_json, write_json
from bench.config import Model, check, load_image, parse, read_yaml
from run_benchmark import cpu_list, cpu_numbers

ROOT = Path(__file__).resolve().parent
NATIVE_DRIVER = "examples/offline_inference/beam_search/offline_beam_search.py"


@dataclasses.dataclass(frozen=True)
class Sweep:
    beam_widths: list[int]
    input_lengths: list[int]


@dataclasses.dataclass(frozen=True)
class Workload:
    batch_sizes: list[int]
    output_tokens: int
    prompt: str
    sweeps: list[Sweep]

    def cells(self):
        cells = {}
        for sweep in self.sweeps:
            for batch, width, length in itertools.product(
                self.batch_sizes, sweep.beam_widths, sweep.input_lengths
            ):
                check(
                    batch > 0 and width > 0 and length >= 2,
                    "invalid batch size, beam width or input length",
                )
                cells[batch, width, length] = None
        check(
            cells and self.prompt and 1 <= self.output_tokens <= 3,
            "empty workload or invalid SID length",
        )
        return list(cells)


@dataclasses.dataclass(frozen=True)
class Runs:
    warmup_batches: int
    measured_batches: int


@dataclasses.dataclass(frozen=True)
class SGLang:
    env: dict[str, str]
    engine_settings: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class OfflineScenario:
    model: Model
    workload: Workload
    runs: Runs
    sglang: SGLang


def engine_command(engine, config):
    b, w, length = config["cell"]
    if engine == "sglang":
        return ["python3", "/bench/offline_sglang.py", "/out/cell.json"]
    model_len = 8192
    if length + config["output_tokens"] + 1 > model_len:
        model_len = length + 64
    return [
        "python3",
        NATIVE_DRIVER,
        "--model",
        "/model",
        "--prompt",
        "/out/prompt.txt",
        "--batch-size",
        str(b),
        "--beam-width",
        str(w),
        "--candidate-width",
        str(w),
        "--input-len",
        str(length),
        "--generated-steps",
        str(config["output_tokens"]),
        "--max-model-len",
        str(model_len),
        "--warmup-runs",
        str(config["warmup_batches"]),
        "--repeat",
        str(config["measured_batches"]),
        "--output-json",
        "/out/raw.json",
    ]


def whole_batch_p99(raw, config):
    batch, width, length = config["cell"]
    observed = (
        raw["batch_size"],
        raw["beam_width"],
        raw["input_len"],
        raw["generated_steps"],
        raw["repeat"],
        raw["warmup_runs"],
    )
    expected = (
        batch,
        width,
        length,
        config["output_tokens"],
        config["measured_batches"],
        config["warmup_batches"],
    )
    check(observed == expected, f"driver workload {observed} differs from {expected}")
    runs = raw["runs"]
    check(len(runs) == config["measured_batches"], "wrong number of measured batches")
    times = []
    for run in runs:
        elapsed = run["batch_latency_ms"]
        check(math.isfinite(elapsed) and elapsed > 0, "invalid batch latency")
        check(run["returned_beams"] == batch * width, "wrong number of returned beams")
        times.append(elapsed)
    return statistics.quantiles(times, n=100, method="inclusive")[-1]


def run_cell(args, image, scenario, cell, directory):
    batch, width, _ = cell
    config = dict(
        cell=list(cell),
        dtype=scenario.model.dtype,
        output_tokens=scenario.workload.output_tokens,
        prompt=scenario.workload.prompt,
        **dataclasses.asdict(scenario.runs),
    )
    env = dict(
        HOME="/cache/home",
        USER="benchmark",
        LOGNAME="benchmark",
        HF_HUB_OFFLINE="1",
        XDG_CACHE_HOME="/cache/xdg",
        TORCHINDUCTOR_CACHE_DIR="/cache/torchinductor",
        TRITON_CACHE_DIR="/cache/triton",
        OMP_NUM_THREADS=str(len(args.cpus)),
        MKL_NUM_THREADS=str(len(args.cpus)),
    )
    if image.engine == "sglang":
        config["engine_settings"] = scenario.sglang.engine_settings
        env.update(
            scenario.sglang.env,
            SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH=str(width),
            SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY=str(
                scenario.workload.output_tokens
            ),
        )
    cache = args.cache_dir / image.id[7:19]
    (cache / "home").mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    raw_path = directory / "raw.json"
    record_path = directory / "result.json"
    if record_path.exists():
        record = read_json(record_path)
        check(
            record["raw_sha256"] == provenance.sha256_file(raw_path),
            f"changed samples in {directory}",
        )
        check(
            record["p99_ms"] == whole_batch_p99(read_json(raw_path), config),
            "invalid saved P99",
        )
        return
    argv = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        f"device={args.gpu}",
        "--network",
        "none",
        "--shm-size",
        "4g",
        "--cpuset-cpus",
        cpu_list(args.cpus),
        "--user",
        f"{os.getuid()}:{os.getgid()}",
    ]
    for key, value in env.items():
        argv.extend(["-e", f"{key}={value}"])
    for source, target in [
        (args.model, "/model:ro"),
        (ROOT / "bench", "/bench:ro"),
        (directory, "/out"),
        (cache, "/cache"),
    ]:
        argv.extend(["-v", f"{source}:{target}"])
    argv.extend([image.id, *engine_command(image.engine, config)])
    write_json(directory / "cell.json", config)
    (directory / "prompt.txt").write_text(scenario.workload.prompt)
    print(f"{image.engine} batch={batch} width={width} length={cell[2]}", flush=True)
    with (directory / "run.log").open("a") as log, machine.Watch(
        args.cpus, args.gpu
    ) as watch:
        print(shlex.join(argv), file=log, flush=True)
        check(not machine.gpu_processes(args.gpu), "GPU already has a compute process")
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
    check(not machine.slowdown(watch.seen), f"GPU slowdown: {watch.seen}")
    p99 = whole_batch_p99(read_json(raw_path), config)
    record = dict(
        p99_ms=p99,
        raw_sha256=provenance.sha256_file(raw_path),
        machine=watch.seen,
        command=argv,
    )
    write_json(record_path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument(
        "--image", type=Path, required=True, help="suite image YAML for this engine"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cpus", type=cpu_numbers, required=True)
    parser.add_argument("--cell", nargs=3, type=int, metavar=("B", "W", "L"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for key in ("model", "output", "cache_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    s = parse(OfflineScenario, read_yaml(args.scenario), "offline scenario")
    check(
        s.runs.measured_batches >= 2 and s.runs.warmup_batches >= 0,
        "invalid batch counts",
    )
    cells = s.workload.cells()
    if args.cell:
        check(tuple(args.cell) in cells, "--cell is outside the scenario")
        cells = [tuple(args.cell)]
    image = load_image(args.image)
    check(
        image.engine in ("sglang", "vllm-gr"),
        "offline runner supports sglang and vllm-gr",
    )
    if args.dry_run:
        print(
            f"{image.engine}: {len(cells)} configurations (batch size, beam width, input length)"
        )
        print(*cells, sep="\n")
        return
    dtype = read_json(args.model / "config.json")
    check(
        dtype.get("dtype", dtype.get("torch_dtype")) == s.model.dtype,
        "checkpoint dtype differs from scenario",
    )
    image_info = provenance.verify_image(image)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            args.gpu,
            "--format=csv,noheader",
            "--query-gpu=name,uuid,driver_version",
        ],
        text=True,
    ).strip()
    code = subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
    ).strip()
    manifest = dict(
        metric="offline whole-batch P99 (ms)",
        source_commit=code,
        image=image_info["id"],
        engine_commit=image.source.commit,
        model=provenance.verify_model(args.model, s.model),
        scenario=dataclasses.asdict(s),
        scenario_sha256=provenance.sha256_file(args.scenario),
        image_yaml_sha256=provenance.sha256_file(args.image),
        gpu=gpu,
        cpus=args.cpus,
        host=platform.node(),
        driver_sha256={
            p.name: provenance.sha256_file(p)
            for p in (Path(__file__), ROOT / "bench/offline_sglang.py")
        },
    )
    output = args.output / image.engine
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin = output / "manifest.json"
        if pin.exists():
            check(
                read_json(pin) == manifest,
                f"run provenance changed; choose a new output directory: {output}",
            )
        else:
            write_json(pin, manifest)
        for cell in cells:
            b, w, length = cell
            run_cell(args, image, s, cell, output / f"b{b}_w{w}_l{length}")


if __name__ == "__main__":
    main()
