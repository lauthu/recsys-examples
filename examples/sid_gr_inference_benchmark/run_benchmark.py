#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark HTTP beam-search solutions on one scenario, each in Docker.

A scenario (configs/scenarios/*.yaml) fixes what is measured: the model, the
workload, the runs and an optional catalog. A solution (configs/solutions/*.yaml)
fixes one engine configuration and names the image that holds the engine
(configs/images/*.yaml). An experiment (configs/experiments/*.yaml) fixes one
comparison: its arms, each a solution, measured in alternating order. The
command line gives the paths, CPUs and GPU of this invocation. Every round and
each GPU profile is a fresh container and server process. Each solution's
directory receives results.json.gz,
everything measured and observed, report.md with its charts, rendered from that
file alone, and the Nsight Systems traces; with several solutions, OUTPUT also
gets summary.md and its chart. tools/render_reports.py renders the reports
again from the saved results. Intermediate files are kept in .work only when a
run fails.
"""

import argparse
import hashlib
import os
import shlex
import shutil
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from bench import catalog, machine, provenance
from bench.common import CACHE_ENV, PROFILES, fail, read_json, write_json
from bench.config import (
    Image,
    Resources,
    RunConfig,
    Scenario,
    Solution,
    block_layout,
    load_experiment,
    load_image,
    load_model,
    load_scenario,
    load_solution,
    make_workload,
    round_order,
)
from bench.outputs import results, trace

ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "bench"
LABEL = "sid-gr-inference-benchmark"


@dataclass
class Run:
    """One solution to measure: its configs, image and output."""

    name: str  # the solution file name without .yaml, or an experiment's arm
    adapter: object  # bench.engines.adapter.Adapter of the solution's engine
    scenario: Scenario
    solution: Solution
    image_pin: Image  # the solution's image file
    output: Path
    # SHA-256 of the scenario, solution and image files, taken when they were read.
    config_sha256: dict
    image: str | None = None  # the ID of the local image that runs, once checked
    manifest: dict | None = None  # the image's identity, set before the runs
    # {phase: machine.Watch.seen}: other work on the machine while it ran.
    load: dict = field(default_factory=dict)

    @property
    def work(self):
        return self.output / ".work"


def cpu_list(cpus):
    """[0, 1, 2, 5] -> "0-2,5"."""
    spans = []
    for cpu in sorted(cpus):
        if spans and cpu == spans[-1][1] + 1:
            spans[-1][1] = cpu
        else:
            spans.append([cpu, cpu])
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in spans)


def cpu_numbers(text):
    """ "0-2,5" -> [0, 1, 2, 5]; the inverse of cpu_list."""
    cpus = []
    for part in text.split(","):
        first, dash, last = part.partition("-")
        if not first.isdigit() or (dash and not last.isdigit()):
            raise argparse.ArgumentTypeError(f"{text!r} is not a CPU list like 0-2,5")
        cpus += range(int(first), int(last or first) + 1)
    return cpus


def git(path, *args):
    command = ["git", "-C", str(path), *args]
    return subprocess.run(command, capture_output=True, text=True).stdout


def checkout(path, *pathspec, untracked="no"):
    """Report label and a fingerprint that changes with the checked-out files."""
    commit = git(path, "rev-parse", "HEAD").strip()
    if not commit:
        return "(not a git checkout)", None
    status = git(path, "status", "--porcelain", f"-u{untracked}", "--", *pathspec)
    diff = git(path, "diff", "HEAD", "--", *pathspec)
    label = commit[:12] + (" with uncommitted changes" if status else "")
    return label, hashlib.sha256((commit + status + diff).encode()).hexdigest()


def input_state(args, run):
    """Benchmark code and model identity; compared before and after the runs."""
    files = [p for p in sorted(BENCH.rglob("*")) if p.is_file()]
    files = [p.read_bytes() for p in files if "__pycache__" not in p.parts]
    model = [
        (p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in args.model.iterdir()
    ]
    return {
        "tools": checkout(ROOT, "bench", untracked="normal")[0],
        "tools_hash": hashlib.sha256(b"".join(files)).hexdigest(),
        "model": sorted(model),
    }


def docker_command(args, run, cache, image, name, phase):
    adapter, resources = run.adapter, args.resources
    view = adapter.model_view and run.scenario.catalog is not None
    model = "/model-source" if view else "/model"
    mounts = [(BENCH, "/benchmark-tools/bench", True), (run.work, "/work", False)]
    mounts += [(cache, "/cache", False), (args.model, model, True)]
    if view:  # links to /model-source plus the generated trie head
        mounts.append((run.work / "model", "/model", True))
    env = {key: f"/cache/{key.lower()}" for key in CACHE_ENV}
    env.update(HOME="/cache/home", USER="benchmark", LOGNAME="benchmark")
    env.update(PYTHONPATH="/benchmark-tools", PYTHONDONTWRITEBYTECODE="1")
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cpus = cpu_list(resources.server_cpus + resources.client_cpus)
    argv = ["docker", "run", "--rm", "--init", "--name", name, "--label", LABEL]
    argv += ["--network", "none", "--gpus", f"device={resources.gpu}"]
    argv += ["--cpuset-cpus", cpus, "--user", f"{os.getuid()}:{os.getgid()}"]
    argv += ["--shm-size", "4g", "--cap-add", "SYS_PTRACE"]
    argv += ["--security-opt", "seccomp=unconfined"]
    for key, value in sorted(env.items()):
        argv += ["--env", f"{key}={value}"]
    for path, target, readonly in mounts:
        option = f"type=bind,src={path},dst={target}"
        argv += ["--mount", option + (",readonly" if readonly else "")]
    argv += [image, "python3", "-m", "bench.client"]
    argv += ["--config", "/work/run_config.json"]
    return argv + ["--run", phase]


def run_container(argv, name, log):
    try:
        with log.open("w") as stream:
            code = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT)
    finally:
        # Never leave a container measuring after the runner stops for any reason.
        subprocess.run(["docker", "kill", name], capture_output=True)
    if code.returncode:
        server_log = log.with_suffix("") / "server.log"
        fail(f"container exited with {code.returncode}; see {log} and {server_log}")


@dataclass
class Catalog:
    """The --catalog file, read once for the whole invocation: the bytes every
    run gets, their token paths and identity, and each engine's native file."""

    data: bytes
    paths: dict
    info: dict
    native: dict = field(default_factory=dict)  # {engine: its native catalog file}

    def native_file(self, adapter, scenario, vocab):
        """The engine's own form of the catalog, converted once per engine."""
        if adapter.name not in self.native:
            converted = adapter.convert_catalog(self.paths, scenario.catalog, vocab)
            self.native[adapter.name] = converted
        return self.native[adapter.name]


def load_catalog(args, scenario, runs, vocab):
    """Read the --catalog file once, or return None without one. The bytes that
    are hashed against the scenario's pin are the bytes that are parsed and
    handed to every run. They are checked against the workload with the
    strictest catalog frontier among the runs' engines."""
    if not args.catalog:
        return None
    data = args.catalog.read_bytes()
    if hashlib.sha256(data).hexdigest() != scenario.catalog.sha256:
        fail(f"{args.catalog} differs from the scenario's catalog.sha256")
    # "first" asks for more than "trie", so it holds for every engine.
    trie = all(run.adapter.catalog_frontier == "trie" for run in runs)
    workload = scenario.workload
    paths, info = catalog.parse(
        data,
        output_tokens=workload.output_tokens,
        beam_width=workload.beam_width,
        vocab_size=vocab,
        frontier="trie" if trie else "first",
    )
    return Catalog(data, paths, {**info, "name": args.catalog.name})


def run_config(args, run, vocab, catalog_items):
    """What the container reads (/work/run_config.json), never the YAML files."""
    return RunConfig(
        scenario=run.scenario,
        solution=run.solution,
        resources=args.resources,
        vocab_size=vocab,
        catalog_items=catalog_items,
    )


def prepare(args, run, model_config, workload_rows, shared_catalog):
    """Write the run config, the workload and the engine's catalog files;
    `shared_catalog` is the invocation's Catalog, or None."""
    adapter, work = run.adapter, run.work
    vocab = model_config["vocab_size"]
    if shared_catalog is not None:
        (work / "catalog.jsonl").write_bytes(shared_catalog.data)
        if adapter.catalog_file:
            native = shared_catalog.native_file(adapter, run.scenario, vocab)
            directory = work
            if adapter.model_view:  # links to /model-source plus the native file
                directory = work / "model"
                directory.mkdir()
                overrides = adapter.model_config_keys
                for item in args.model.iterdir():
                    if item.name == adapter.catalog_file:
                        continue
                    if item.name == "config.json" and overrides:
                        write_json(directory / item.name, read_json(item) | overrides)
                    else:
                        (directory / item.name).symlink_to(f"/model-source/{item.name}")
            (directory / adapter.catalog_file).write_bytes(native)
    write_json(work / "workload.json", workload_rows)
    info = shared_catalog.info if shared_catalog is not None else None
    run_config(args, run, vocab, info and info["items"]).write(work / "run_config.json")
    return info


def added_settings(run, config):
    """What the benchmark adds to the solution's env and server_settings for this
    scenario and machine; PORT stands for the port, which differs per run."""
    env = run.adapter.server(config, "PORT", profile=False)[1]
    added = {
        "env": {k: v for k, v in sorted(env.items()) if run.solution.env.get(k) != v}
    }
    settings = run.adapter.server_args(config, "PORT")
    if settings is not None:
        added["server_settings"] = settings
    return added


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        type=Path,
        help="experiment YAML: a scenario and the solutions to compare, each as "
        "an arm; instead of --scenario and --solution",
    )
    parser.add_argument(
        "--solution",
        action="append",
        default=[],
        type=Path,
        metavar="CONFIG",
        help="solution YAML; repeat to compare solutions (see --baseline)",
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        help="scenario YAML: model pin and dtype, workload, runs, optional catalog pin",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="checkpoint directory matching the scenario's model pin",
    )
    parser.add_argument(
        "--server-cpus",
        type=cpu_numbers,
        required=True,
        help="CPUs for the server, such as 0-9 or 4-6,20-22",
    )
    parser.add_argument(
        "--client-cpus",
        type=cpu_numbers,
        required=True,
        help="CPUs for the client, apart from the server CPUs",
    )
    parser.add_argument(
        "--gpu", required=True, help="one GPU: a device index such as 0, or a UUID"
    )
    parser.add_argument(
        "--catalog", type=Path, help="the catalog JSONL that the scenario pins"
    )
    parser.add_argument("--output", type=Path, required=True, help="new or empty dir")
    parser.add_argument(
        "--cache-dir", type=Path, help="JIT cache (default: OUTPUT/../.cache/IMAGE)"
    )
    parser.add_argument(
        "--baseline",
        help="solution name (file name without .yaml) the summary compares the "
        "others with (default: sglang if given, else the first solution)",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run another build of an image than the one its image file pins: "
        "the local image of that name; the report marks the result as not "
        "reproducible",
    )
    parser.add_argument(
        "--allow-busy",
        action="store_true",
        help="run although other work uses the machine; the report says so",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print what the benchmark adds to each solution's settings, and the "
        "docker commands",
    )
    args = parser.parse_args(argv)
    if args.experiment:
        if args.scenario or args.solution or args.baseline:
            parser.error("--experiment names its own scenario, arms and baseline")
    elif not (args.scenario and args.solution):
        parser.error("give --experiment, or --scenario with --solution")
    for name in ("experiment", "scenario", "model", "catalog", "output", "cache_dir"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).expanduser().resolve())
    args.solution = [path.expanduser().resolve() for path in args.solution]
    args.resources = Resources(args.server_cpus, args.client_cpus, args.gpu)
    return args


def check_catalog(args, scenario):
    """The scenario says whether beams follow a catalog; --catalog says where it is."""
    if scenario.catalog is None:
        if args.catalog:
            fail("--catalog needs a scenario that pins it in catalog.sha256")
        return
    if not args.catalog:
        fail("the scenario pins a catalog; give its file with --catalog")


def load_run(name, solution_path, scenario, scenario_path, output):
    """The run of one solution file. The solution names its image file by a path
    relative to configs/, the directory above solutions/."""
    adapter, solution = load_solution(solution_path, scenario)
    image_path = (solution_path.parent.parent / solution.image).resolve()
    digests = {
        "scenario": provenance.sha256_file(scenario_path),
        "solution": provenance.sha256_file(solution_path),
        "image": provenance.sha256_file(image_path),
    }
    image_pin = load_image(image_path)
    if image_pin.engine != solution.engine:
        fail(
            f"{solution_path.name} configures {solution.engine}, but its image "
            f"{image_path.name} holds {image_pin.engine}"
        )
    return Run(name, adapter, scenario, solution, image_pin, output, digests)


def solution_runs(args, scenario):
    """The runs of --solution CONFIG, in command-line order."""
    runs = []
    for solution_path in args.solution:
        name = solution_path.stem
        output = args.output if len(args.solution) == 1 else args.output / name
        runs.append(load_run(name, solution_path, scenario, args.scenario, output))
    if len({run.name for run in runs}) != len(runs):
        fail("--solution configs need distinct file names")
    if args.baseline and args.baseline not in {run.name for run in runs}:
        fail(f"--baseline {args.baseline} is not one of the --solution configs")
    return runs


def experiment_runs(args, experiment, scenario):
    """The runs of an experiment's arms, in their listed order, then the
    baseline measured again if the experiment asks for it. Its paths are
    relative to configs/, the directory above the experiment file's."""
    configs = args.experiment.parent.parent
    scenario_path = (configs / experiment.scenario).resolve()
    runs = []
    for arm in experiment.measured_arms:
        solution_path = (configs / arm.solution).resolve()
        output = args.output / arm.name
        run = load_run(arm.name, solution_path, scenario, scenario_path, output)
        # Two arms with one solution compare nothing; only the baseline is
        # measured a second time.
        twin = next((r.name for r in runs if r.solution == run.solution), None)
        if twin is not None and arm.name != experiment.refresh_name:
            fail(f"arms {twin} and {arm.name} run the same solution")
        runs.append(run)
    return runs


def check_same_packages(runs):
    """Arms of one engine must run on the same package versions: otherwise a
    difference between them is not only the code's. Each arm's first server
    reports its versions, so this is called after every server of round 1."""
    reported = {}
    for run in runs:
        result = run.work / "round_1/result.json"
        if not result.exists():
            continue
        packages = read_json(result)["runtime"]["packages"]
        name, first = reported.setdefault(run.adapter.name, (run.name, packages))
        differing = sorted(
            f"{package} {first.get(package)} and {packages.get(package)}"
            for package in first.keys() | packages.keys()
            if first.get(package) != packages.get(package)
        )
        if differing:
            fail(
                f"arms {name} and {run.name} run different package versions: "
                f"{'; '.join(differing)}. Build their images together, or one on "
                "the other (`base` in the image file)"
            )


def schedule(runs, scenario, alternate):
    """The server processes of the invocation, in order, as (run, phase).

    Solutions from the command line run one after another, each through all
    its phases. An experiment's arms take turns: every round measures each arm
    once, in round_order, and then each arm runs its GPU profiles.
    """
    if not alternate:
        return [(run, phase) for run in runs for phase in run_phases(scenario, run)]
    by_name = {run.name: run for run in runs}
    steps = []
    for number in range(1, scenario.runs.rounds + 1):
        order = round_order(list(by_name), number)
        steps += [(by_name[name], f"round_{number}") for name in order]
    for run in runs:
        profiles = [p for p in run_phases(scenario, run) if not p.startswith("round")]
        steps += [(run, phase) for phase in profiles]
    return steps


def dry_run_commands(args, cache, steps, label=False):
    """Print the docker command of each (run, phase), under a line that names
    it if `label`."""
    for run, phase in steps:
        image = run.image_pin.id
        if label:
            print(f"== {run.name} {phase}")
        print(shlex.join(docker_command(args, run, cache, image, "bench", phase)))


def experiment_record(args, experiment, names, rounds):
    """What the results keep of the experiment; None without one."""
    if experiment is None:
        return None
    return {
        "name": args.experiment.stem,
        "sha256": provenance.sha256_file(args.experiment),
        "order": [round_order(names, number) for number in range(1, rounds + 1)],
        "refresh": experiment.refresh_name,
    }


def check_quiet(args):
    """The machine before the first server; a busy one stops the run unless
    --allow-busy."""
    observed = machine.observe(args.resources.gpu)
    reasons = machine.busy_reasons(observed)
    if reasons and not args.allow_busy:
        fail(
            f"the machine is busy: {'; '.join(reasons)} "
            "(--allow-busy measures anyway and the reports say so)"
        )
    return {**observed, "busy": reasons}


def main(argv=None):
    args = parse_args(argv)
    experiment = load_experiment(args.experiment) if args.experiment else None
    if experiment:  # its paths are relative to configs/
        args.scenario = (args.experiment.parent.parent / experiment.scenario).resolve()
    scenario = load_scenario(args.scenario)
    check_catalog(args, scenario)
    model_config = load_model(args.model, scenario.workload)
    if experiment:
        runs = experiment_runs(args, experiment, scenario)
    else:
        runs = solution_runs(args, scenario)
    if args.output.exists() and any(args.output.iterdir()):
        fail(f"output directory {args.output} is not empty")
    steps = schedule(runs, scenario, alternate=experiment is not None)
    vocab = model_config["vocab_size"]
    shared_catalog = load_catalog(args, scenario, runs, vocab)
    if args.dry_run:
        items = shared_catalog.info["items"] if shared_catalog is not None else None
        cache = args.cache_dir or args.output.parent / ".cache"
        for run in runs:
            added = added_settings(run, run_config(args, run, vocab, items))
            print(f"# {run.name}: added to the solution's settings (PORT is per run)")
            print(yaml.safe_dump(added, sort_keys=False).rstrip())
            if not experiment:  # its server processes, one after another
                dry_run_commands(
                    args, cache, [(run, p) for p in run_phases(scenario, run)]
                )
        if experiment:  # the arms' server processes, in the order they take turns
            dry_run_commands(args, cache, steps, label=True)
        return 0

    for run in runs:
        run.manifest = {
            "image": provenance.verify_image(run.image_pin, args.allow_dirty)
        }
        run.image = run.manifest["image"]["id"]
    model = provenance.verify_model(args.model, scenario.model)
    running = ["docker", "ps", "-q", "--filter", f"label={LABEL}"]
    busy = subprocess.run(running, capture_output=True, text=True, check=True).stdout
    if busy.split():
        fail(f"benchmark containers {busy.split()} are running; they would interfere")
    quiet = check_quiet(args)
    rows = make_workload(scenario, model_config)
    names = [run.name for run in runs]
    invocation = {
        "solutions": names,
        "baseline": experiment.baseline if experiment else baseline_name(args, names),
        "experiment": experiment_record(args, experiment, names, scenario.runs.rounds),
        "machine_start": quiet,
    }
    prepared = {
        run.name: prepare_run(args, run, model_config, rows, shared_catalog)
        for run in runs
    }
    for run, phase in steps:
        print(f"== {run.name} {phase}", flush=True)
        run_phase(args, run, phase)
        if experiment and phase == "round_1":
            check_same_packages(runs)
    for run in runs:
        finish_run(args, run, prepared[run.name], model_config, rows, model, invocation)
    if len(runs) > 1:
        results.write_summary(args.output, results.engines(args.output))
    print(f"Wrote the reports to {args.output}")
    return 0


def run_phases(scenario, run):
    """The server processes of one solution, in order: the rounds, the profile
    one request at a time and, with several concurrency values, the profile
    under load at runs.profile_concurrency (by default the largest), unless
    the engine overlaps steps (then no step can be told apart)."""
    phases = [f"round_{i}" for i in range(1, scenario.runs.rounds + 1)]
    phases.append("profile")
    if len(scenario.workload.levels) > 1 and not run.adapter.overlaps_steps(
        run.solution
    ):
        phases.append("load_profile")
    return phases


def cache_dir(args, run):
    """The JIT cache of the run's image, kept between server processes."""
    return (
        args.cache_dir or args.output.parent / ".cache" / run.image.split(":")[-1][:12]
    )


def prepare_run(args, run, model_config, rows, shared_catalog):
    """Write what the run's containers read; return (catalog identity, input
    state), which finish_run takes."""
    (cache_dir(args, run) / "home").mkdir(parents=True, exist_ok=True)
    run.work.mkdir(parents=True)
    catalog_info = prepare(args, run, model_config, rows, shared_catalog)
    return catalog_info, input_state(args, run)


def run_phase(args, run, phase):
    """One server process of the run, in a new container, watched for other
    work on the machine and for a GPU that slows its clocks."""
    name = f"bench-{uuid.uuid4().hex[:12]}"
    argv = docker_command(args, run, cache_dir(args, run), run.image, name, phase)
    resources = args.resources
    own = resources.server_cpus + resources.client_cpus
    with machine.Watch(own, resources.gpu) as watch:
        run_container(argv, name, run.work / f"{phase}.log")
    run.load[phase] = watch.seen
    slowdown = machine.slowdown(watch.seen)
    if slowdown and not args.allow_busy:
        fail(
            f"{run.name} {phase}: {slowdown}, so its latency is not the code's "
            "(--allow-busy measures on and the reports say so)"
        )


def finish_run(args, run, prepared, model_config, rows, model, invocation):
    """After the run's last server process: check its inputs again and write
    its outputs."""
    catalog_info, before = prepared
    phases = run_phases(run.scenario, run)
    if input_state(args, run) != before:
        fail("benchmark code or model files changed during the runs")
    # Newer configs name it "dtype"; Hugging Face reads a config without either as float32.
    dtype = model_config.get("torch_dtype") or model_config.get("dtype") or "float32"
    lengths = prompt_lengths(run.scenario, rows)
    write_outputs(
        args, run, phases, catalog_info, before, model, dtype, lengths, invocation
    )
    shutil.rmtree(run.work)


def manifest(args, run, before, model, profile):
    """Everything needed to reproduce the run, printed at the end of the report."""
    return {
        **run.manifest,
        "model": model,
        "benchmark_code": before["tools"],
        "recipe": run.adapter.recipe,
        "configs": run.config_sha256,
        "nsys": profile.get("nsys"),
    }


def prompt_lengths(scenario, rows):
    """Prompt tokens of the measured requests, in the order every level sends them."""
    first, size = block_layout(scenario)
    measured = rows[first:size]
    return [len(row["input_ids"]) for row in measured]


def load_capture(work):
    """The capture under load: its trace's GPU accounting and the client's
    result. The report divides the trace's GPU time by the requests and steps
    the server recorded, so the trace must hold exactly those:
    - the in-flight range of every measured request;
    - one step window for every recorded step."""
    analyzed = trace.analyze(work / "load_profile/trace.sqlite", window="step")
    result = read_json(work / "load_profile/result.json")
    (level,) = result["levels"]
    measured, marked = len(level["latency_ms"]), len(analyzed["inflight"])
    if marked != measured:
        fail(f"the capture under load marked {marked} of its {measured} requests")
    recorded, traced = len(level["steps"]), analyzed["windows"]
    if traced != recorded:
        fail(
            f"the capture under load traced {traced} steps, the server recorded {recorded}"
        )
    return {"trace": analyzed, "result": result}


def write_outputs(
    args,
    run,
    phases,
    catalog_info,
    before,
    model,
    checkpoint_dtype,
    lengths,
    invocation,
):
    """Save the results, move the traces next to them and render the report."""
    work, resources = run.work, args.resources
    profile = read_json(work / "profile/result.json")
    load = load_capture(work) if "load_profile" in phases else None
    found = {
        "name": run.name,
        **invocation,
        "scenario": run.scenario,
        "solution": run.solution,
        "machine": {"busy_cores": machine.BUSY_CORES, "phases": run.load},
        "rounds": [
            read_json(work / p / "result.json") for p in phases if p.startswith("round")
        ],
        "profile": profile,
        "trace": trace.analyze(work / "profile/trace.sqlite"),
        "load": load,
        "catalog": catalog_info,
        "model": model["id"].split("/")[-1],
        "checkpoint_dtype": checkpoint_dtype,
        "manifest": manifest(args, run, before, model, profile),
        "cpus": {
            "server": cpu_list(resources.server_cpus),
            "client": cpu_list(resources.client_cpus),
        },
        "added": added_settings(run, RunConfig.read(work / "run_config.json")),
        "command": shlex.join(["python3", *sys.argv]),
        "lengths": lengths,
        # The first round's beams per concurrency and request, for the summary.
        "outputs": read_json(work / phases[0] / "outputs.json"),
    }
    results.save(run.output, found)
    for phase in PROFILES:  # the runs under Nsight Systems
        if phase in phases:
            shutil.move(
                work / phase / "trace.nsys-rep", run.output / f"{phase}.nsys-rep"
            )
    results.write_report(run.output)


def baseline_name(args, names):
    """The solution the summary compares the others with."""
    return args.baseline or ("sglang" if "sglang" in names else names[0])


if __name__ == "__main__":
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda signum, frame: sys.exit(128 + signum))
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"benchmark failed: {exc}")
