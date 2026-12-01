#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per arm and concurrency of a served run: mean, p50 and p95 client latency (ms) and throughput.
usage: latency_summary.py RUN_DIR [ARM ...]
RUN_DIR holds vedantjh2-sglang__abc-r<round>-<arm>/results.json.gz; all rounds are pooled.
Throughput is measured requests over the measured time of the level (closed loop), summed over rounds.
Prints one JSON object: {arm: {concurrency: {n, mean, p50, p95, rps}}}.
"""
import collections
import glob
import gzip
import json
import os
import re
import statistics
import sys


def percentile(values, q):
    values = sorted(values)
    i = (len(values) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (i - lo)


def main():
    run_dir, wanted = sys.argv[1], sys.argv[2:]
    latency = collections.defaultdict(lambda: collections.defaultdict(list))
    seconds = collections.defaultdict(lambda: collections.defaultdict(float))
    for path in sorted(glob.glob(os.path.join(run_dir, "*", "results.json.gz"))):
        arm = re.search(
            r"abc-r\d+-(.+)$", os.path.basename(os.path.dirname(path))
        ).group(1)
        for level in json.load(gzip.open(path, "rt"))["rounds"][0]["levels"]:
            latency[arm][level["concurrency"]].extend(level["latency_ms"])
            seconds[arm][level["concurrency"]] += level["duration_s"]
    out = {}
    for arm in wanted or sorted(latency):
        out[arm] = {
            c: {
                "n": len(v),
                "mean": round(statistics.fmean(v), 2),
                "p50": round(percentile(v, 0.5), 2),
                "p95": round(percentile(v, 0.95), 2),
                "rps": round(len(v) / seconds[arm][c], 1),
            }
            for c, v in sorted(latency[arm].items())
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
