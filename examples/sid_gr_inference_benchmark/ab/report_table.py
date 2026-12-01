#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One README table of a served run: mean latency rows, then paired-change rows.

usage: report_table.py RUN_DIR "LABEL=ARM" ... [-- "LABEL=REFERENCE:ARM" ...]
Mean client latency in ms over all rounds; the change is compare_arms.py's paired
bootstrap (round pairs, then requests; 2,000 draws, seed 0) with its 95% interval.
Then one line per arm: decode forwards replayed as graphs of all decode forwards
(the harness's counters, all rounds).
"""
import collections
import glob
import gzip
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import compare_arms  # noqa: E402


def counters(run, arm):
    total = collections.Counter()
    for path in glob.glob(str(Path(run) / f"*-{arm}" / "results.json.gz")):
        for measured in json.load(gzip.open(path, "rt"))["rounds"]:
            total.update(measured["counters"])
    return total


def main():
    run, *specs = sys.argv[1:]
    split = specs.index("--") if "--" in specs else len(specs)
    rows, changes = specs[:split], specs[split + 1 :]
    arms, _ = compare_arms.load(run)
    levels = sorted(arms[rows[0].split("=", 1)[1]])
    print("| | " + " | ".join(f"c = {c}" for c in levels) + " |")
    print("| --- | " + " | ".join("---:" for _ in levels) + " |")
    for spec in rows:
        label, arm = spec.split("=", 1)
        cells = [
            f"{st.mean(x for r in arms[arm][c].values() for x in r):.2f}"
            for c in levels
        ]
        print(f"| {label} | " + " | ".join(cells) + " |")
    for spec in changes:
        label, pair = spec.split("=", 1)
        reference, arm = pair.split(":")
        cells = []
        for c in levels:
            rounds = sorted(set(arms[arm][c]) & set(arms[reference][c]))
            d, lo, hi = compare_arms.change(
                [arms[reference][c][r] for r in rounds],
                [arms[arm][c][r] for r in rounds],
                random.Random(0),
            )
            cells.append(f"{d:+.1%} ({lo * 100:+.1f} to {hi * 100:+.1f})")
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()
    for spec in rows:
        arm = spec.split("=", 1)[1]
        c = counters(run, arm)
        graph, eager = c["forward.decode.graph"], c["forward.decode.eager"]
        extra = ""
        if c["vedantjh2.mixed_decode"]:
            extra = f"; with beam and ordinary requests: {c['vedantjh2.mixed_graph']:,} of {c['vedantjh2.mixed_decode']:,} on a beam graph"
        print(
            f"- `{arm}`: {graph:,} of {graph + eager:,} decode forwards replayed a graph{extra}"
        )


if __name__ == "__main__":
    main()
