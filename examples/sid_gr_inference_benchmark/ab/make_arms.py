#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write an arms file for run_arms.py.

usage: make_arms.py SCENARIO OUT.json ARM[=SOLUTION]@SOURCE ...

SCENARIO  a file in configs/scenarios, without .yaml
ARM       the arm's name
SOLUTION  a file in configs/solutions, without .yaml (default: the arm's name)
SOURCE    a name from SOURCES: the SGLang checkout the arm serves

Environment:
  SOURCES     "NAME=DIR ...": the SGLang checkouts, such as
              "main=/path/to/sglang-main pr=/path/to/sglang-pr". Use detached
              checkouts that only the benchmark touches, so a run's sources
              cannot move; every arms file records the commits it ran.
  MODELS_DIR  holds the checkpoint of the scenario's model id, by its name
              (MODELS_DIR/Qwen3-0.6B for Qwen/Qwen3-0.6B)
  CATALOG     the catalog JSONL the scenario pins; not read for a scenario
              without a catalog (native_*.yaml)
  IMAGE       the Docker image the servers run in (default: the name
              image/Dockerfile was built under for the published runs)
  HARNESS     the benchmark harness (default: the directory above this one)
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = "sglang-main:runtime-cu131-a92f5a1ed2"


def sources():
    """{name: checkout} from SOURCES."""
    found = {}
    for item in os.environ.get("SOURCES", "").split():
        name, _, directory = item.partition("=")
        found[name] = Path(directory)
    return found


def main():
    scenario, out, *arms = sys.argv[1:]
    checkouts = sources()
    scenario_path = HERE / "configs/scenarios" / f"{scenario}.yaml"
    model_name = re.search(r"(?m)^  id: \S+/(\S+)$", scenario_path.read_text()).group(1)
    if "MODELS_DIR" not in os.environ:
        sys.exit("MODELS_DIR is not set")
    model_dir = Path(os.environ["MODELS_DIR"]) / model_name
    if not model_dir.is_dir():
        sys.exit(f"no local checkpoint for {model_name}: {model_dir}")
    spec = {
        "scenario": str(scenario_path),
        "model": str(model_dir),
        "harness": os.environ.get("HARNESS", str(HERE.parent)),
        "arms": [],
    }
    # A scenario that pins no catalog is a model without a trie (native_*.yaml).
    if any(
        line.startswith("catalog:") for line in scenario_path.read_text().splitlines()
    ):
        if "CATALOG" not in os.environ:
            sys.exit(f"{scenario} pins a catalog: CATALOG is not set")
        spec["catalog"] = os.environ["CATALOG"]
    for arm in arms:
        name, source = arm.split("@")
        name, _, solution = name.partition("=")
        if source not in checkouts:
            sys.exit(f"{arm}: SOURCES names no checkout {source!r}")
        commit = subprocess.check_output(
            ["git", "-C", str(checkouts[source]), "rev-parse", "HEAD"], text=True
        ).strip()
        spec["arms"].append(
            {
                "name": name,
                "template": str(
                    HERE / "configs/solutions" / f"{solution or name}.yaml"
                ),
                "source": str(checkouts[source]),
                "image": os.environ.get("IMAGE", IMAGE),
                "commit": commit,
            }
        )
    Path(out).write_text(json.dumps(spec, indent=1) + "\n")


if __name__ == "__main__":
    main()
