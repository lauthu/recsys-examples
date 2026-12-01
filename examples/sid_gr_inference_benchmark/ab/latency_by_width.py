#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mean client latency per arm, split by the request's beam width (1 = an ordinary request).

usage: latency_by_width.py RUN_DIR
RUN_DIR holds vedantjh2-sglang__abc-r<round>-<arm>/results.json.gz; all rounds are pooled.
A request's width is the number of sequences it returned.
"""
import collections
import glob
import gzip
import json
import os
import re
import statistics as st
import sys


def main():
    run_dir = sys.argv[1]
    latency = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(os.path.join(run_dir, "*", "results.json.gz"))):
        arm = re.search(
            r"abc-r\d+-(.+)$", os.path.basename(os.path.dirname(path))
        ).group(1)
        data = json.load(gzip.open(path, "rt"))
        for level in data["rounds"][0]["levels"]:
            outputs = data["outputs"][str(level["concurrency"])]
            rids = sorted(outputs, key=lambda rid: int(rid.split("-")[1]))
            if len(rids) != len(level["latency_ms"]):
                raise SystemExit(
                    f"{path}: {len(rids)} outputs for {len(level['latency_ms'])} latencies"
                )
            for rid, ms in zip(rids, level["latency_ms"]):
                latency[(arm, level["concurrency"])][len(outputs[rid])].append(ms)
    arms = sorted({arm for arm, _ in latency})
    widths = sorted({w for by_width in latency.values() for w in by_width})
    print(
        "Mean client latency by the request's beam width, ms (all rounds pooled; 1 = ordinary request)\n"
    )
    print("| in flight | arm | " + " | ".join(f"width {w}" for w in widths) + " |")
    print("| ---: | --- | " + " | ".join("---:" for _ in widths) + " |")
    for c in sorted({c for _, c in latency}):
        for arm in arms:
            cells = " | ".join(f"{st.mean(latency[(arm, c)][w]):.2f}" for w in widths)
            print(f"| {c} | `{arm}` | {cells} |")


if __name__ == "__main__":
    main()
