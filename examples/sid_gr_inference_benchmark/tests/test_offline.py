# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import dataclasses
import json

import pytest

from bench import config
from bench.offline.config import Workload
from bench.offline.runner import measure
from bench.test_data import Prompt, make_batch
from tests.fixtures import RUNS
from tests.test_experiment import CONFIGS


def test_whole_batch_grid_and_legacy_request_count():
    scenario = config.load_scenario(CONFIGS / "scenarios/onerec_1_7b_offline.yaml")
    assert len(scenario.workload.cells()) == 66
    assert (4, 128, 1024) in scenario.workload.cells()
    assert scenario.runs.samples == 48
    l20 = config.load_scenario(CONFIGS / "scenarios/onerec_1_7b_offline_l20.yaml")
    assert len(l20.workload.cells()) == 62
    assert (8, 128, 4096) in l20.workload.cells() and (
        8,
        128,
        8192,
    ) not in l20.workload.cells()
    old = dataclasses.asdict(RUNS)
    old["requests"] = old.pop("samples")
    assert config.parse(config.Runs, old, "runs") == RUNS
    with pytest.raises(ValueError, match="only runs.samples"):
        config.parse(config.Runs, dict(old, samples=2), "runs")
    generic = Workload(
        batch_size=4,
        context_length=8,
        beam_width=2,
        output_tokens=5,
        seed=12,
        prompt=Prompt("seeded", "distinct"),
    )
    assert generic.cells() == [(4, 2, 8)]


class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [10] if text == "\n" else [1, 2, 3]

    def convert_tokens_to_ids(self, token):
        return 11

    def convert_ids_to_tokens(self, idx):
        return "<sid>"


def test_prompt_length_includes_exactly_one_optional_boundary():
    spec = Prompt("text", "identical", "text", "\n", "<sid>")
    cfg = dict(vocab_size=20)
    assert make_batch(spec, 2, 5, 1, cfg, Tokenizer()) == [[10, 1, 2, 3, 11]] * 2
    assert make_batch(spec, 1, 1, 1, cfg, Tokenizer()) == [[11]]
    assert make_batch(
        dataclasses.replace(spec, boundary_token=None), 1, 2, 1, cfg, Tokenizer()
    ) == [[2, 3]]
    rows = make_batch(Prompt("seeded", "distinct"), 4, 5, 1, cfg, None)
    assert len(set(map(tuple, rows))) == 4
    with pytest.raises(ValueError, match="unknown boundary"):
        make_batch(
            dataclasses.replace(spec, boundary_token="bad"), 1, 2, 1, cfg, Tokenizer()
        )


class FakeDriver:
    expect_decode_graph = True

    def __init__(self):
        self.calls = 0
        self.frozen = False

    def generate(self):
        self.calls += 1
        return [[([2], -0.1), ([3], -0.3)]]

    def beams(self, native, facts):
        return native

    def runtime(self):
        return dict(
            dtype="bfloat16",
            gc_frozen=self.frozen,
            prefix_cache=False,
            attention={"prefill": "one", "decode": "two"},
            counters={"decode.graph_replays": self.calls},
        )

    def freeze(self):
        assert self.calls == 2
        self.frozen = True


def test_same_measurement_window_and_saved_beams(tmp_path, monkeypatch):
    # Keep process-wide GC controls local to the fake driver in this unit test.
    from types import SimpleNamespace

    from bench.offline import runner

    monkeypatch.setattr(
        runner,
        "gc",
        SimpleNamespace(
            **{k: (lambda: None) for k in ("collect", "freeze", "disable", "enable")}
        ),
    )
    config = dict(
        beam_width=2, output_tokens=1, dtype="bfloat16", runs=dict(warmups=2, samples=4)
    )
    raw = measure(FakeDriver(), config, [[9]], 20, tmp_path)
    assert (
        len(raw["latency_ms"]) == 4
        and raw["measured_counters"]["decode.graph_replays"] == 4
    )
    beams = json.loads((tmp_path / "beams.json").read_text())
    assert len(beams) == 1 and all(batch == list(beams) for batch in raw["beam_hashes"])
    driver = FakeDriver()
    driver.generate = lambda: [[([2], -0.1), ([2], -0.3)]]
    with pytest.raises(ValueError, match="duplicate beams"):
        measure(driver, config, [[9]], 20, tmp_path)
