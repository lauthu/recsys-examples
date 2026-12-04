# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The machine: the check before the runs, the watch during them and the GPU's clocks."""

import subprocess
from argparse import Namespace
from types import SimpleNamespace

import pytest
import run_benchmark as runner
from bench import config as configs
from bench import machine

# {cpu: (busy, total)} readings one second apart at 100 ticks a second: CPU 2 is
# fully busy, CPU 3 half, the others idle.
BEFORE = {0: (0, 1000), 1: (0, 1000), 2: (500, 1000), 3: (100, 1000)}
AFTER = {0: (0, 1100), 1: (1, 1100), 2: (600, 1100), 3: (150, 1100)}


def test_cpu_times_reads_every_cpu_of_the_machine():
    times = machine.cpu_times()
    assert times and all(isinstance(cpu, int) for cpu in times)
    assert all(0 <= busy <= total for busy, total in times.values())


def test_busy_cores_adds_up_the_work_on_the_named_cpus():
    assert machine.busy_cores(BEFORE, AFTER, [2]) == pytest.approx(1.0)
    assert machine.busy_cores(BEFORE, AFTER, [2, 3]) == pytest.approx(1.5)
    assert machine.busy_cores(BEFORE, AFTER, [0, 1]) == pytest.approx(0.01)
    # A CPU that went offline, or a reading without elapsed time, adds nothing.
    assert machine.busy_cores(BEFORE, AFTER, [7]) == 0
    assert machine.busy_cores(BEFORE, BEFORE, [2, 3]) == 0


QUIET = {"cores": 0.9, "busiest": [[31, 0.7], [5, 0.1], [0, 0.05]], "gpu_processes": 0}
SIX_CORES = "6.00 CPU cores of other work on the machine (limit 2; busiest: "
SIX_CORES += "CPU 31 0.7, CPU 5 0.1, CPU 0 0.05)"
BUSY_CASES = [
    ({}, []),  # an idle machine: most of one core of system work
    ({"gpu_processes": 2}, ["2 compute processes on the GPU"]),
    ({"cores": 6.0}, [SIX_CORES]),
]


@pytest.mark.parametrize("changes, reasons", BUSY_CASES)
def test_a_machine_is_busy_with_other_gpu_processes_or_cpu_work(changes, reasons):
    assert machine.busy_reasons({**QUIET, **changes}) == reasons


def observed(monkeypatch, **changes):
    monkeypatch.setattr(machine, "observe", lambda gpu: {**QUIET, **changes})
    resources = configs.Resources([4, 5], [6], "0")
    return Namespace(resources=resources, allow_busy=False)


def test_the_runner_refuses_a_busy_machine_unless_allowed(monkeypatch):
    args = observed(monkeypatch)
    assert runner.check_quiet(args) == {**QUIET, "busy": []}
    args = observed(monkeypatch, cores=6.0)
    with pytest.raises(ValueError, match="the machine is busy: 6.00 CPU cores"):
        runner.check_quiet(args)
    args.allow_busy = True
    assert runner.check_quiet(args)["busy"] == [SIX_CORES]


def test_observing_the_machine_counts_every_cpu_and_names_the_busiest(monkeypatch):
    readings = iter([BEFORE, AFTER])
    monkeypatch.setattr(machine, "cpu_times", lambda: next(readings))
    monkeypatch.setattr(machine, "gpu_processes", lambda gpu: [])
    found = machine.observe("0", seconds=0)
    assert found["cores"] == pytest.approx(1.51) and found["gpu_processes"] == 0
    assert found["busiest"] == [[2, 1.0], [3, 0.5], [1, 0.01]]


def test_a_watch_reports_the_other_cpus_and_the_gpu_before_the_server(monkeypatch):
    readings = iter([BEFORE, AFTER])
    monkeypatch.setattr(machine, "cpu_times", lambda: next(readings))
    monkeypatch.setattr(machine, "gpu_processes", lambda gpu: [101])
    slow = iter([{"thermal slowdown": 800.0, "power brake": 0.0}] * 2)
    monkeypatch.setattr(machine, "slowdown_seconds", lambda gpu: next(slow))
    with machine.Watch([0, 1], "0") as watch:
        pass
    # CPUs 2 and 3 are not the benchmark's: 1.5 cores of other work.
    assert watch.seen == {"other_cores": 1.5, "gpu_processes": 1, "gpu_slowdown_s": {}}


def test_a_watch_reports_how_long_the_gpu_ran_below_its_clocks(monkeypatch):
    """The counters run since the driver loaded; a server's share is their growth."""
    monkeypatch.setattr(machine, "cpu_times", lambda: BEFORE)
    monkeypatch.setattr(machine, "gpu_processes", lambda gpu: [])
    before = {"thermal slowdown": 800.0, "hardware thermal slowdown": 100.0}
    after = {"thermal slowdown": 841.26, "hardware thermal slowdown": 100.0}
    readings = iter([before, after])
    monkeypatch.setattr(machine, "slowdown_seconds", lambda gpu: next(readings))
    with machine.Watch([0, 1], "0") as watch:
        pass
    assert watch.seen["gpu_slowdown_s"] == {"thermal slowdown": 41.3}
    why = "the GPU ran below its clocks (41.3 s of thermal slowdown)"
    assert machine.slowdown(watch.seen) == why
    # A blip is no slowdown, and a GPU without the counters reports none.
    assert machine.slowdown({"gpu_slowdown_s": {"thermal slowdown": 0.4}}) is None
    assert machine.slowdown({"gpu_slowdown_s": {}}) is None


@pytest.mark.parametrize(
    "stdout, code, found",
    [
        ("882740630, 112014420, 0\n", 0, [882.74063, 112.01442, 0.0]),
        ("[N/A], [N/A], [N/A]\n", 0, None),  # a GPU without the counters
        ("", 6, None),  # an nvidia-smi without the fields
    ],
)
def test_slowdown_counters_are_read_in_seconds(monkeypatch, stdout, code, found):
    done = SimpleNamespace(returncode=code, stdout=stdout)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: done)
    expected = dict(zip(machine.SLOWDOWNS, found)) if found else {}
    assert machine.slowdown_seconds("0") == pytest.approx(expected)


def test_busy_server_processes_are_named_with_the_reason():
    quiet = {"other_cores": 0.4, "gpu_processes": 0, "gpu_slowdown_s": {}}
    hot = {"thermal slowdown": 41.3, "hardware thermal slowdown": 6.0}
    phases = {
        "round_1": quiet,
        "round_2": {**quiet, "other_cores": 2.44},
        "round_3": {**quiet, "gpu_slowdown_s": hot},
        "profile": {**quiet, "gpu_processes": 1},
    }
    clocks = "the GPU ran below its clocks (41.3 s of thermal slowdown, "
    assert machine.busy_phases(phases) == [
        ("round_2", "2.4 CPU cores of other work"),
        ("round_3", clocks + "6 s of hardware thermal slowdown)"),
        ("profile", "1 other processes on the GPU"),
    ]


def test_the_runner_stops_when_the_gpu_ran_below_its_clocks(tmp_path, monkeypatch):
    """A GPU that overheats slows its clocks: what it measures is not the code."""
    hot = {"thermal slowdown": 41.3}
    seen = {"other_cores": 0.1, "gpu_processes": 0, "gpu_slowdown_s": hot}

    class Watch:
        def __init__(self, own_cpus, gpu):
            self.seen = seen

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(machine, "Watch", Watch)
    monkeypatch.setattr(runner, "run_container", lambda argv, name, log: None)
    monkeypatch.setattr(runner, "docker_command", lambda *args: [])
    monkeypatch.setattr(runner, "cache_dir", lambda args, run: tmp_path)
    run = SimpleNamespace(name="eager", image="image", work=tmp_path, load={})
    resources = configs.Resources([4, 5], [6], "0")
    args = Namespace(resources=resources, allow_busy=False)
    with pytest.raises(ValueError, match="eager round_1: the GPU ran below its clocks"):
        runner.run_phase(args, run, "round_1")
    args.allow_busy = True
    runner.run_phase(args, run, "round_1")
    assert run.load["round_1"] == seen
