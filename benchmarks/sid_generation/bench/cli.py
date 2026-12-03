# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU selection shared by benchmark entry points."""

import argparse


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
        if dash and int(last) < int(first):
            raise argparse.ArgumentTypeError(f"reversed CPU range {part}")
        cpus += range(int(first), int(last or first) + 1)
    return cpus
