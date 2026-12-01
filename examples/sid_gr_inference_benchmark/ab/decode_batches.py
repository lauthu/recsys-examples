#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which decode batches of a served run replayed which graph, per arm (the harness's counters).

usage: decode_batches.py RUN_DIR ARM...
RUN_DIR holds vedantjh2-sglang__abc-r<round>-<arm>/results.json.gz; all rounds are summed.
A batch holds beam requests only, beam and regular requests, or regular requests only. It replays
a beam decode graph or the ordinary decode graph, or it decodes eagerly.
"""
import collections
import glob
import gzip
import json
import sys


def main():
    run, *arms = sys.argv[1:]
    print(
        "Decode batches by the requests they hold and by how they ran (the harness's counters, all rounds)\n"
    )
    print(
        "| Arm | decode batches | beam requests only | beam and regular requests | regular requests only "
        "| replayed a beam graph | of them with a regular request | replayed the ordinary graph | eager |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in arms:
        c = collections.Counter()
        for path in glob.glob(f"{run}/*-{arm}/results.json.gz"):
            for measured in json.load(gzip.open(path, "rt"))["rounds"]:
                c.update(measured["counters"])
        graph, eager = c["forward.decode.graph"], c["forward.decode.eager"]
        with_beam, mixed = (
            c["vedantjh2.beam_decode"],
            c["vedantjh2.mixed_decode"],
        )  # mixed is part of with_beam
        beam_graph, mixed_graph = c["vedantjh2.beam_graph"], c["vedantjh2.mixed_graph"]
        cells = [
            graph + eager,
            with_beam - mixed,
            mixed,
            graph + eager - with_beam,
            beam_graph,
            mixed_graph,
            graph - beam_graph,
            eager,
        ]
        print(f"| `{arm}` | " + " | ".join(f"{v:,}" for v in cells) + " |")


if __name__ == "__main__":
    main()
