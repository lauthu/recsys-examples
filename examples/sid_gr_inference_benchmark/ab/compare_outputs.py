#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Returned beams per arm against a reference arm, request by request.

usage: compare_outputs.py RUN_DIR REFERENCE ARM...
RUN_DIR holds vedantjh2-sglang__abc-r<round>-<arm>/results.json.gz; outputs are
compared within each round, then pooled. Per concurrency:
- same: requests whose beams are the same token sequences in the same order;
- top-1: requests whose best beam is the same sequence;
- overlap: mean share of the reference's beams (as a set) that the arm returned;
- ordinary: requests with one unscored sequence (beam width 1) that are equal.
"""
import collections
import glob
import gzip
import json
import os
import re
import sys


def load(run_dir):
    outputs = collections.defaultdict(
        dict
    )  # arm -> round -> concurrency -> rid -> beams
    for path in sorted(glob.glob(os.path.join(run_dir, "*", "results.json.gz"))):
        m = re.search(r"abc-r(\d+)-(.+)$", os.path.basename(os.path.dirname(path)))
        if m:
            data = json.load(gzip.open(path, "rt"))
            outputs[m.group(2)][int(m.group(1))] = data["outputs"]
    return outputs


def compare(reference, arm):
    stats = collections.defaultdict(lambda: collections.Counter())
    for round_id, by_level in reference.items():
        for level, requests in by_level.items():
            other = arm[round_id][level]
            s = stats[int(level)]
            for rid, beams in requests.items():
                ref = [tuple(tokens) for tokens, _ in beams]
                got = [tuple(tokens) for tokens, _ in other[rid]]
                if len(ref) == 1:
                    s["ordinary"] += 1
                    s["ordinary_same"] += ref == got
                    continue
                s["beam"] += 1
                s["same"] += ref == got
                s["top1"] += ref[0] == got[0]
                s["overlap"] += len(set(ref) & set(got)) / len(ref)
    return stats


def main():
    run_dir, reference, others = sys.argv[1], sys.argv[2], sys.argv[3:]
    outputs = load(run_dir)
    print(f"Returned beams against `{reference}`, all rounds pooled\n")
    print(
        "| Arm | in flight | beam requests | same beams | same best beam | beam overlap | ordinary equal |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in others:
        stats = compare(outputs[reference], outputs[arm])
        for level in sorted(stats):
            s = stats[level]
            beam = s["beam"]
            cells = (
                [f"{s['same']}", f"{s['top1']}", f"{100 * s['overlap'] / beam:.1f}%"]
                if beam
                else ["-", "-", "-"]
            )
            ordinary = (
                f"{s['ordinary_same']} of {s['ordinary']}" if s["ordinary"] else "-"
            )
            print(
                f"| {arm} | {level} | {beam} | "
                + " | ".join(cells)
                + f" | {ordinary} |"
            )


if __name__ == "__main__":
    main()
