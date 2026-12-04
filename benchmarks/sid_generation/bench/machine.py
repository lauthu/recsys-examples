# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The machine while the benchmark runs: what else used its CPUs and GPU, and
whether the GPU held its clocks.

Latency measured next to other work, or on a GPU that slowed its clocks because
it ran too hot, is not comparable with latency measured on a quiet, cool
machine, and the measurement itself cannot tell. The runner therefore:

- refuses to start on a busy machine (busy_reasons of a first observe());
- measures the other work next to every server process (Watch) and saves it
  with the results, so a report names the server processes it ran next to;
- stops when the GPU ran below its clocks while a server ran (slowdown).

"Other work" is CPU time read from /proc/stat, which counts the whole machine,
also what the runner's own process list does not show, and compute processes
on the benchmark's GPU while no benchmark server runs:
- before the first server, the work on every CPU: none of it is the benchmark's;
- while a server runs, the work on the CPUs the benchmark does not use.
Host side, standard library only.
"""

import subprocess
import time

# More other work than this, in CPU cores, counts as busy. A judgment, not a
# measured limit: a parallel test run on other cores has moved the latency of a
# served run, while an idle machine can show most of one core of work by
# system processes.
BUSY_CORES = 2.0
# nvidia-smi's counters of the time the GPU ran below its requested clocks, in
# microseconds since its driver loaded, by reason. A power cap is not among
# them: a GPU at its power limit is capped in normal operation.
SLOWDOWNS = {
    "thermal slowdown": "clocks_event_reasons_counters.sw_thermal_slowdown",
    "hardware thermal slowdown": "clocks_event_reasons_counters.hw_thermal_slowdown",
    "power brake": "clocks_event_reasons_counters.hw_power_brake_slowdown",
}
# A server during which the GPU ran below its clocks for longer than this did
# not measure the code. A judgment: the counters of a GPU that is cooled well
# do not move.
SLOWDOWN_SECONDS = 1.0


def cpu_times():
    """{cpu: (busy, total)} in clock ticks since boot, for every CPU online."""
    times = {}
    with open("/proc/stat") as stream:
        for line in stream:
            name, *fields = line.split()
            if not (name.startswith("cpu") and name[3:].isdigit()):
                continue
            # user nice system idle iowait irq softirq steal
            ticks = [int(value) for value in fields[:8]]
            idle = ticks[3] + ticks[4]
            times[int(name[3:])] = (sum(ticks) - idle, sum(ticks))
    return times


def busy_cores(before, after, cpus):
    """The work on `cpus` between two cpu_times() readings, in CPU cores."""
    cores = 0.0
    for cpu in cpus:
        if cpu not in before or cpu not in after:
            continue
        ticks = after[cpu][1] - before[cpu][1]
        if ticks > 0:
            cores += (after[cpu][0] - before[cpu][0]) / ticks
    return cores


def gpu_processes(gpu):
    """PIDs of the compute processes on the GPU (a device index or a UUID)."""
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    done = subprocess.run(
        [*query, "-i", gpu], capture_output=True, text=True, check=True
    )
    return [int(line) for line in done.stdout.split() if line.strip().isdigit()]


def slowdown_seconds(gpu):
    """{reason: seconds the GPU has run below its requested clocks since its
    driver loaded}; empty where nvidia-smi does not report the counters."""
    fields = ",".join(SLOWDOWNS.values())
    query = ["nvidia-smi", f"--query-gpu={fields}", "-i", gpu]
    query.append("--format=csv,noheader,nounits")
    done = subprocess.run(query, capture_output=True, text=True)
    values = [value.strip() for value in done.stdout.split(",")]
    if done.returncode or len(values) != len(SLOWDOWNS):
        return {}
    if not all(value.isdigit() for value in values):  # "[N/A]" on some GPUs
        return {}
    return {reason: int(value) / 1e6 for reason, value in zip(SLOWDOWNS, values)}


def observe(gpu, seconds=5.0):
    """The machine before any server runs, over a short sample: the work on all
    its CPUs, in CPU cores, the three busiest CPUs as [[CPU, cores]], and the
    GPU's processes."""
    before = cpu_times()
    time.sleep(seconds)
    after = cpu_times()
    work = {cpu: busy_cores(before, after, [cpu]) for cpu in after}
    busiest = sorted(work, key=work.get, reverse=True)[:3]
    return {
        "cores": sum(work.values()),
        "busiest": [[cpu, round(work[cpu], 2)] for cpu in busiest],
        "gpu_processes": len(gpu_processes(gpu)),
    }


def busy_reasons(observed):
    """Why an observe() result is a busy machine; empty if it is quiet."""
    reasons = []
    if observed["gpu_processes"]:
        reasons.append(f"{observed['gpu_processes']} compute processes on the GPU")
    if observed["cores"] > BUSY_CORES:
        busiest = ", ".join(
            f"CPU {cpu} {cores:g}" for cpu, cores in observed["busiest"]
        )
        reasons.append(
            f"{observed['cores']:.2f} CPU cores of other work on the machine "
            f"(limit {BUSY_CORES:g}; busiest: {busiest})"
        )
    return reasons


class Watch:
    """Measures the other work on the machine while one server process runs.

        with Watch(own_cpus, gpu) as watch:
            ...run the container...
        watch.seen  # saved with the results

    seen holds:
    - the work on the CPUs the benchmark does not use, in CPU cores over the
      whole time;
    - the GPU's compute processes just before the server started;
    - the seconds the GPU ran below its clocks meanwhile, by reason.
    """

    def __init__(self, own_cpus, gpu):
        self.own_cpus = set(own_cpus)
        self.gpu = gpu
        self.seen = None

    def __enter__(self):
        self._gpu_processes = len(gpu_processes(self.gpu))
        self._slow = slowdown_seconds(self.gpu)
        self._before = cpu_times()
        return self

    def __exit__(self, *exc):
        after = cpu_times()
        others = sorted(set(after) - self.own_cpus)
        slow = slowdown_seconds(self.gpu)
        grown = {reason: slow[reason] - self._slow.get(reason, 0) for reason in slow}
        self.seen = {
            "other_cores": round(busy_cores(self._before, after, others), 3),
            "gpu_processes": self._gpu_processes,
            "gpu_slowdown_s": {r: round(s, 1) for r, s in grown.items() if s > 0},
        }


def slowdown(seen):
    """Why a server process (its Watch.seen) ran on a GPU below its clocks, or
    None if the GPU held them."""
    reasons = seen["gpu_slowdown_s"]
    if max(reasons.values(), default=0) <= SLOWDOWN_SECONDS:
        return None
    times = ", ".join(
        f"{seconds:g} s of {reason}" for reason, seconds in reasons.items()
    )
    return f"the GPU ran below its clocks ({times})"


def busy_phases(phases):
    """[(phase, why)] for the server processes of one solution that ran next to
    other work or on a GPU below its clocks, from {phase: Watch.seen}."""
    found = []
    for phase, seen in phases.items():
        reasons = []
        if seen["other_cores"] > BUSY_CORES:
            reasons.append(f"{seen['other_cores']:.1f} CPU cores of other work")
        if seen["gpu_processes"]:
            reasons.append(f"{seen['gpu_processes']} other processes on the GPU")
        if slowdown(seen):
            reasons.append(slowdown(seen))
        if reasons:
            found.append((phase, " and ".join(reasons)))
    return found
