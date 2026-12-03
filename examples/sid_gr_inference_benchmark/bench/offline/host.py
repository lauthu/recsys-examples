# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run native whole-batch beam search and compare the saved outputs of each solution."""

import argparse
import dataclasses
import fcntl
import math
import os
import platform
import shlex
import shutil
import subprocess
from pathlib import Path

from bench import machine, provenance
from bench.cli import cpu_list, cpu_numbers
from bench.common import quantile, read_json, write_json
from bench.config import (
    check,
    load_experiment,
    load_image,
    load_scenario,
    load_solution,
)
from bench.offline.config import Scenario
from bench.offline.runner import DRIVERS
from bench.outputs.summary import parity

ROOT = Path(__file__).resolve().parents[2]


def prepare_inputs(args, work, cells, image):
    directory = args.output / "inputs"
    write_json(
        directory / "plan.json",
        dict(
            prompt=dataclasses.asdict(work.prompt),
            seed=work.seed,
            shapes=sorted({(b, length) for b, _, length in cells}),
        ),
    )
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--cpuset-cpus",
            cpu_list(args.cpus),
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-e",
            "HOME=/tmp",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "PYTHONPATH=/suite",
            "-v",
            f"{ROOT / 'bench'}:/suite/bench:ro",
            "-v",
            f"{args.model}:/model:ro",
            "-v",
            f"{directory}:/inputs",
            image,
            "python3",
            "-m",
            "bench.test_data",
        ],
        check=True,
    )
    return directory


def run_cell(args, cell, image, directory, manifest, prompt_file):
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "cell.json"
    result = directory / "result.json"
    if result.exists():
        record = read_json(result)
        check(
            set(record["artifacts"]) == {"prompts.json", "beams.json", "raw.json"},
            "incomplete cell artifacts",
        )
        check(
            read_json(config) == cell and record["manifest_sha256"] == manifest,
            "cell provenance changed",
        )
        for name, checksum in record["artifacts"].items():
            check(
                provenance.sha256_file(directory / name) == checksum,
                f"{directory/name} changed",
            )
        check(
            record["p99_ms"]
            == quantile(read_json(directory / "raw.json")["latency_ms"], 0.99),
            "saved P99 differs from timings",
        )
        return
    observed = machine.observe(args.gpu)
    reasons = machine.busy_reasons(observed)
    check(
        not reasons or args.allow_busy,
        f"machine is busy: {reasons} (override with --allow-busy)",
    )
    shutil.copyfile(prompt_file, directory / "prompts.json")
    write_json(config, cell)
    cache = args.cache_dir / image[7:19]
    (cache / "home").mkdir(parents=True, exist_ok=True)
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
        PYTHONPATH="/suite",
    )
    check(
        not (env.keys() & cell["solution"]["env"].keys()),
        "solution overrides a runner-managed environment variable",
    )
    env.update(cell["solution"]["env"])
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
        (ROOT / "bench", "/suite/bench:ro"),
        (args.model, "/model:ro"),
        (directory, "/out"),
        (cache, "/cache"),
    ]:
        argv.extend(["-v", f"{source}:{target}"])
    argv.extend([image, "python3", "-m", "bench.offline.runner", "/out/cell.json"])
    print(directory, flush=True)
    with (directory / "run.log").open("a") as log, machine.Watch(
        args.cpus, args.gpu
    ) as watch:
        print(shlex.join(argv), file=log, flush=True)
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
    check(
        args.allow_busy or not machine.slowdown(watch.seen),
        f"GPU slowdown: {watch.seen}",
    )
    raw = read_json(directory / "raw.json")
    times = raw["latency_ms"]
    check(
        len(times) == cell["runs"]["samples"]
        and all(math.isfinite(t) and t > 0 for t in times),
        "invalid timing samples",
    )
    check(raw["p99_ms"] == quantile(times, 0.99), "invalid P99")
    artifacts = {
        name: provenance.sha256_file(directory / name)
        for name in ("raw.json", "beams.json", "prompts.json")
    }
    write_json(
        result,
        dict(
            p99_ms=raw["p99_ms"],
            machine_before=observed,
            busy_reasons=reasons,
            machine=watch.seen,
            artifacts=artifacts,
            manifest_sha256=manifest,
            command=argv,
        ),
    )


def compare(directories, baseline, score_atol):
    reference = read_json(directories[baseline] / "raw.json")
    ref_beams = read_json(directories[baseline] / "beams.json")
    comparisons = {}
    for name, directory in directories.items():
        if name == baseline:
            continue
        raw = read_json(directory / "raw.json")
        check(
            raw["prompt_sha256"] == reference["prompt_sha256"],
            "effective prompt IDs differ across solutions",
        )
        candidates = read_json(directory / "beams.json")
        # Repeated identical outputs share an entry on disk and in the comparison.
        pairs = {}
        for ref_batch, batch in zip(
            reference["beam_hashes"], raw["beam_hashes"], strict=True
        ):
            for r, c in zip(ref_batch, batch, strict=True):
                if (r, c) not in pairs:
                    pairs[r, c] = parity({0: ref_beams[r]}, {0: candidates[c]})
        comparisons[name] = {
            "baseline": baseline,
            "score_atol": score_atol,
            "ranked_beams_within_tolerance": all(
                p["rank"] == 1 and p["score_delta"] <= score_atol
                for p in pairs.values()
            ),
            "identical_outputs": all(r == c for r, c in pairs),
            "unique_output_pairs": [
                dict(reference=r, candidate=c, **facts)
                for (r, c), facts in pairs.items()
            ],
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scenario", type=Path)
    group.add_argument("--experiment", type=Path)
    parser.add_argument("--solution", type=Path, action="append")
    for name in ("model", "output", "cache-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cpus", type=cpu_numbers, required=True)
    parser.add_argument("--cell", type=int, nargs=3, metavar=("B", "W", "L"))
    parser.add_argument(
        "--score-atol",
        type=float,
        default=0.0,
        help="absolute score tolerance for ranked beam agreement",
    )
    for name in ("dry-run", "allow-busy", "allow-dirty"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    check(
        math.isfinite(args.score_atol) and args.score_atol >= 0,
        "invalid score tolerance",
    )
    check(args.cpus and len(set(args.cpus)) == len(args.cpus), "invalid CPU list")
    for name in ("model", "output", "cache_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.experiment:
        check(not args.solution, "--experiment specifies its solutions")
        exp = load_experiment(args.experiment)
        root = args.experiment.parent.parent
        args.scenario = root / exp.scenario
        arms = {arm.name: root / arm.solution for arm in exp.measured_arms}
        baseline = exp.baseline
    else:
        check(args.solution, "--scenario requires --solution")
        arms = {p.stem: p for p in args.solution}
        check(len(arms) == len(args.solution), "duplicate solution names")
        baseline = next(iter(arms))
    scenario = load_scenario(args.scenario)
    check(isinstance(scenario, Scenario), "use run_benchmark.py for HTTP scenarios")
    work = scenario.workload
    cells = work.cells()
    if args.cell:
        check(tuple(args.cell) in cells, "--cell is outside scenario")
        cells = [tuple(args.cell)]
    solutions = {}
    for name, path in arms.items():
        _, solution = load_solution(path, scenario)
        check(
            solution.engine in DRIVERS and solution.server_settings is not None,
            "unsupported offline solution",
        )
        image = load_image(path.parent.parent / solution.image)
        check(image.engine == solution.engine, "image and solution engines differ")
        solutions[name] = (dataclasses.asdict(solution), image)
    if args.dry_run:
        print(f"{len(cells)} cells per solution: {', '.join(arms)}")
        print(*cells, sep="\n")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = provenance.verify_model(args.model, scenario.model)
        model_cfg = read_json(args.model / "config.json")
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                args.gpu,
                "--query-gpu=name,uuid,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        commit = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
        ).strip()
        code = {
            str(p.relative_to(ROOT)): provenance.sha256_file(p)
            for p in [
                ROOT / "run_offline_benchmark.py",
                *sorted((ROOT / "bench").rglob("*.py")),
            ]
        }
        manifests = {}
        for name, (solution, pin) in solutions.items():
            image = provenance.verify_image(pin, allow_other=args.allow_dirty)
            manifest = dict(
                source_commit=commit,
                source_files=code,
                model=model,
                scenario=dataclasses.asdict(scenario),
                config_sha256=dict(
                    scenario=provenance.sha256_file(args.scenario),
                    solution=provenance.sha256_file(arms[name]),
                    image=provenance.sha256_file(
                        arms[name].parent.parent / solution["image"]
                    ),
                ),
                solution=solution,
                image_pin=dataclasses.asdict(pin),
                image_id=image["id"],
                image_labels=image["labels"],
                pin_enforced=image["enforced"],
                gpu=gpu,
                cpus=args.cpus,
                host=platform.node(),
                allow_busy=args.allow_busy,
                allow_dirty=args.allow_dirty,
            )
            path = args.output / name / "manifest.json"
            if path.exists():
                check(read_json(path) == manifest, f"run provenance differs: {path}")
            else:
                write_json(path, manifest)
            manifests[name] = (image["id"], provenance.sha256_file(path))
        inputs = prepare_inputs(args, work, cells, manifests[baseline][0])
        for index, (b, w, length) in enumerate(cells):
            prompt_file = inputs / f"b{b}_l{length}.json"
            check(
                w <= model_cfg["vocab_size"]
                and length + work.output_tokens <= model_cfg["max_position_embeddings"],
                "cell exceeds checkpoint limits",
            )
            tag = f"b{b}_w{w}_l{length}"
            directories = {}
            for name in (list(arms) if index % 2 == 0 else list(reversed(arms))):
                cell = dict(
                    prompt_file_sha256=provenance.sha256_file(prompt_file),
                    batch_size=b,
                    beam_width=w,
                    context_length=length,
                    output_tokens=work.output_tokens,
                    dtype=scenario.model.dtype,
                    seed=work.seed,
                    prompt=dataclasses.asdict(work.prompt),
                    runs=dataclasses.asdict(scenario.runs),
                    solution=solutions[name][0],
                )
                directory = args.output / name / tag
                image, manifest = manifests[name]
                run_cell(args, cell, image, directory, manifest, prompt_file)
                directories[name] = directory
            if len(arms) > 1:
                write_json(
                    args.output / "comparisons" / (tag + ".json"),
                    compare(directories, baseline, args.score_atol),
                )
