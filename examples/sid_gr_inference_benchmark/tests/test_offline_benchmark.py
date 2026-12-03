# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from bench.config import parse, read_yaml
from bench.offline_sglang import check_outputs
from run_offline_benchmark import OfflineScenario, engine_command, whole_batch_p99

ROOT = Path(__file__).resolve().parents[1]


def test_onerec_grid_uses_native_batch_sizes():
    scenario = parse(
        OfflineScenario,
        read_yaml(ROOT / "configs/offline/onerec_1_7b.yaml"),
        "scenario",
    )
    cells = scenario.workload.cells()
    assert len(cells) == len(set(cells)) == 66
    assert {b for b, _, _ in cells} == {1, 4, 8}
    config = dict(
        cell=[8, 256, 10240], output_tokens=3, warmup_batches=3, measured_batches=48
    )
    command = engine_command("vllm-gr", config)
    assert command[command.index("--batch-size") + 1] == "8"
    assert int(command[command.index("--max-model-len") + 1]) > 10240


def test_p99_counts_complete_batches():
    config = dict(
        cell=[4, 2, 1024], output_tokens=3, measured_batches=2, warmup_batches=3
    )
    raw = dict(
        batch_size=4,
        beam_width=2,
        input_len=1024,
        generated_steps=3,
        repeat=2,
        warmup_runs=3,
        runs=[dict(batch_latency_ms=x, returned_beams=8) for x in (10, 20)],
    )
    assert whole_batch_p99(raw, config) == pytest.approx(19.9)
    raw["runs"][1]["returned_beams"] = 2
    with pytest.raises(ValueError, match="number of returned beams"):
        whole_batch_p99(raw, config)
    with pytest.raises(ValueError, match="expected 4 prompt outputs"):
        check_outputs([], 4, 2, 3)
