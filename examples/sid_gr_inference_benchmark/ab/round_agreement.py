#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How much one arm's outputs differ between its own rounds: the floor for compare_outputs.py.

usage: round_agreement.py RUN_DIR ARM...
Every round sends the same requests. Round r is compared with round r + 1 (the last with the
first), with the columns of compare_outputs.py. At one request in flight an arm repeats itself
exactly; with more, the scheduler's batches differ from round to round.
"""
import sys

import compare_outputs


def main():
    run_dir, arms = sys.argv[1], sys.argv[2:]
    outputs = compare_outputs.load(run_dir)
    print("Returned beams of one arm, each round against its next round\n")
    print(
        "| Arm | in flight | beam requests | same beams | same best beam | beam overlap | ordinary equal |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in arms:
        rounds = sorted(outputs[arm])
        following = {
            r: outputs[arm][rounds[(i + 1) % len(rounds)]] for i, r in enumerate(rounds)
        }
        stats = compare_outputs.compare(outputs[arm], following)
        for level in sorted(stats):
            s = stats[level]
            beam = s["beam"]
            cells = (
                [f"{s['same']}", f"{s['top1']}", f"{100 * s['overlap'] / beam:.1f}%"]
                if beam
                else ["-"] * 3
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
