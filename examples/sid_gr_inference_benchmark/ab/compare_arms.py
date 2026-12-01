#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mean client latency per arm and concurrency, and each arm's paired change against a reference.

usage: compare_arms.py RUN_DIR REFERENCE ARM...
RUN_DIR holds vedantjh2-sglang__abc-r<round>-<arm>/results.json.gz. The change is bootstrapped
over round pairs, then over requests (2,000 draws, seed 0), like the PR's summary.
"""
import collections
import glob
import gzip
import json
import os
import random
import re
import statistics as st
import sys


def load(run_dir):
    arms = collections.defaultdict(
        dict
    )  # arm -> concurrency -> [per-round latency lists]
    steps = collections.defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(run_dir, "*", "results.json.gz"))):
        m = re.search(r"abc-r(\d+)-(.+)$", os.path.basename(os.path.dirname(path)))
        if not m:
            continue
        round_id, arm = int(m.group(1)), m.group(2)
        for level in json.load(gzip.open(path, "rt"))["rounds"][0]["levels"]:
            c = level["concurrency"]
            arms[arm].setdefault(c, {})[round_id] = level["latency_ms"]
            decode = collections.Counter(
                s[1] for s in level["steps"] if s[0] == "decode"
            )
            steps[arm].setdefault(c, collections.Counter()).update(decode)
    return arms, steps


def change(rounds_a, rounds_b, rng, draws=2000):
    pairs = list(zip(rounds_a, rounds_b))
    mean_a = sum(map(sum, rounds_a)) / sum(map(len, rounds_a))
    mean_b = sum(map(sum, rounds_b)) / sum(map(len, rounds_b))
    out = []
    for _ in range(draws):
        sa = sb = 0.0
        for ra, rb in (rng.choice(pairs) for _ in pairs):
            for i in (rng.randrange(len(ra)) for _ in ra):
                sa += ra[i]
                sb += rb[i]
        out.append(sb / sa - 1)
    out.sort()
    return mean_b / mean_a - 1, out[int(0.025 * draws)], out[int(0.975 * draws) - 1]


def main():
    run_dir, reference, others = sys.argv[1], sys.argv[2], sys.argv[3:]
    arms, steps = load(run_dir)
    levels = sorted(arms[reference])
    print("Mean client latency, ms (all rounds pooled; per-round means in brackets)\n")
    print("| Arm | " + " | ".join(f"c = {c}" for c in levels) + " |")
    print("| --- | " + " | ".join("---" for _ in levels) + " |")
    for arm in (reference, *others):
        cells = []
        for c in levels:
            rounds = [arms[arm][c][r] for r in sorted(arms[arm][c])]
            pooled = [x for r in rounds for x in r]
            cells.append(
                f"{st.mean(pooled):.2f} [{' '.join(f'{st.mean(r):.1f}' for r in rounds)}]"
            )
        print(f"| `{arm}` | " + " | ".join(cells) + " |")
    print(
        f"\nPaired change against `{reference}`, 95% bootstrap interval in brackets\n"
    )
    print("| Arm | " + " | ".join(f"c = {c}" for c in levels) + " |")
    print("| --- | " + " | ".join("---" for _ in levels) + " |")
    for arm in others:
        cells = []
        for c in levels:
            common = sorted(set(arms[arm][c]) & set(arms[reference][c]))
            d, lo, hi = change(
                [arms[reference][c][r] for r in common],
                [arms[arm][c][r] for r in common],
                random.Random(0),
            )
            cells.append(f"{d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        print(f"| `{arm}` | " + " | ".join(cells) + " |")
    print("\nMedian of per-round medians, ms\n")
    print("| Arm | " + " | ".join(f"c = {c}" for c in levels) + " |")
    print("| --- | " + " | ".join("---" for _ in levels) + " |")
    for arm in (reference, *others):
        print(
            f"| `{arm}` | "
            + " | ".join(
                f"{st.median(st.median(arms[arm][c][r]) for r in arms[arm][c]):.2f}"
                for c in levels
            )
            + " |"
        )
    print("\nDecode steps by requests in the batch (all rounds)\n")
    for arm in (reference, *others):
        print(
            f"- `{arm}`: "
            + "; ".join(
                f"c={c}: "
                + " ".join(f"d{k}x{v}" for k, v in sorted(steps[arm][c].items()))
                for c in levels
            )
        )
    slow = []
    for arm in (reference, *others):
        for c in levels:
            for r, lat in arms[arm][c].items():
                n = sum(1 for x in lat if x > 500)
                if n:
                    slow.append(
                        f"`{arm}` round {r} c={c}: {n} requests above 500 ms (max {max(lat):.0f} ms)"
                    )
    print("\nRequests above 500 ms: " + ("; ".join(slow) if slow else "none"))


if __name__ == "__main__":
    main()
