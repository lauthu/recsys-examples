# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import dataclasses
import re
import xml.etree.ElementTree as ET

import pytest
from bench.outputs import chart, summary
from tests.test_report import LOAD_TRACE, SVG, at, levels, saved, section

A, B, C, D = ([n, 2, 3] for n in (1, 2, 3, 4))


def beams(*paths):
    return [(path, -float(i)) for i, path in enumerate(paths)]


def test_identical_outputs_agree_completely():
    outputs = {"r": beams(A, B, C)}
    assert summary.parity(outputs, outputs) == {
        "top1": 1.0,
        "overlap": 1.0,
        "overlap_min": 1.0,
        "rank": 1.0,
        "score_delta": 0.0,
    }


def test_parity_separates_order_membership_and_score():
    baseline = {"r": beams(A, B, C, D), "s": beams(A, B, C, D)}
    candidate = {
        "r": [(B, -0.5), (A, -1.0), (C, -2.0), ([9, 9, 9], -3.0)],  # swap and replace
        "s": beams(A, B, C, D),
    }
    found = summary.parity(baseline, candidate)
    assert found["top1"] == 0.5  # request r starts with B
    assert found["overlap"] == (0.75 + 1.0) / 2  # three of four beams shared
    assert found["overlap_min"] == 0.75  # the worst request, r
    assert found["rank"] == (0.25 + 1.0) / 2  # only C is still at its rank
    assert found["score_delta"] == 1.0  # A: -0.0 versus -1.0


def with_outputs(engine, paths, mean_ms, concurrency=(1,)):
    """mean_ms: one latency for every level, or {level: latency}."""
    found = at(saved(engine), *concurrency)
    per_level = (
        mean_ms if isinstance(mean_ms, dict) else dict.fromkeys(concurrency, mean_ms)
    )
    for run in found["rounds"]:
        run["levels"] = [levels(k, latency=[per_level[k]] * 4)[0] for k in concurrency]
    found["outputs"] = {str(k): {"r": beams(*paths)} for k in concurrency}
    return found


def render(everything, names, baseline):
    """summary.md and its charts for results of one invocation, which saves the
    same solution names and baseline with every engine's results."""
    for found in everything:
        found.update(solutions=names, baseline=baseline)
    return summary.render(everything, names, baseline)


def text_of(everything, names, baseline):
    return render(everything, names, baseline)["summary.md"]


def test_summary_tables_each_engine_against_the_reference():
    baseline = with_outputs("sid-gr", [A, B], 10.0)
    other = with_outputs("sglang", [B, A], 15.0)
    names = ["sid_gr", "sglang"]
    text = text_of([baseline, other], names, "sid_gr")
    links = "[sid_gr](sid_gr/report.md) and "
    assert links + "[sglang](sglang/report.md)" in text
    header = (
        "| Engine | Throughput (requests/s) | Mean latency (ms) | p50 (ms) | p95 (ms) |"
    )
    assert header + " p99 (ms) | Mean vs sid_gr |" in text
    # Every request takes the same time, so each interval is a single point.
    row = "| sid_gr | 80.0 (80.0–80.0) | 10.0 (10.0–10.0) | 10.0 | 10.0 | 10.0 |"
    assert row + " baseline |" in text
    assert "| +50.0% (+50.0% to +50.0%) |" in text
    assert "### Concurrency" not in text  # one level, one table
    assert "## Output agreement with sid_gr" in text
    assert "| sglang | 0.0% | 100.0% (100.0%) | 0.0% | 1 |" in text


def test_summary_lists_the_packages_whose_versions_differ():
    """Engines whose images hold different dependencies differ in more than
    their code; the summary says in which packages."""
    baseline = with_outputs("sglang", [A, B], 10.0)
    other = with_outputs("sglang", [A, B], 12.0)
    same = {"torch": "2.14.1", "triton": "3.6.0", "nvidia-cublas-cu12": None}
    baseline["rounds"][0]["runtime"]["packages"] = {
        **same,
        "flashinfer-python": "0.7.4",
    }
    other["rounds"][0]["runtime"]["packages"] = {**same, "flashinfer-python": "0.7.3"}
    assert summary.package_rows([baseline, other]) == [
        ("flashinfer-python", ["0.7.4", "0.7.3"])
    ]
    text = text_of([baseline, other], ["main", "fork"], "main")
    assert "different versions of flashinfer-python ([Versions](#versions))" in text
    assert "| Package | main | fork |" in text
    assert "| flashinfer-python | 0.7.4 | 0.7.3 |" in text
    assert "| torch |" not in text  # the same in both

    # Each launcher asks for its own list: only what both report is compared.
    packages = other["rounds"][0]["runtime"]
    packages["packages"] = {"flashinfer-python": "0.7.3", "quack-kernels": "0.6.5"}
    assert summary.package_rows([baseline, other]) == [
        ("flashinfer-python", ["0.7.4", "0.7.3"])
    ]

    packages["packages"] = baseline["rounds"][0]["runtime"]["packages"]
    text = text_of([baseline, other], ["main", "fork"], "main")
    assert "| Package |" not in text and "**Packages:**" not in text


def test_the_change_against_the_reference_is_paired_by_request():
    # Latencies vary from request to request, so each engine's own interval has
    # width; the candidate takes exactly twice as long on every request, so the
    # paired change is +100% in every resample.
    baseline = with_outputs("sglang", [A, B], 10.0)
    candidate = with_outputs("sglang", [A, B], 10.0)
    for ref_run, run, offset in zip(baseline["rounds"], candidate["rounds"], (0, 5)):
        latency = [10.0 + offset + i for i in range(20)]
        ref_run["levels"] = levels(1, latency=latency)
        run["levels"] = levels(1, latency=[2 * ms for ms in latency])
    text = text_of([baseline, candidate], ["sglang", "legacy"], "sglang")
    assert "| +100.0% (+100.0% to +100.0%) |" in text
    mean = re.search(
        r"\| legacy \| [\d.]+ \([\d.–]+\) \| [\d.]+ \(([\d.]+)–([\d.]+)\)", text
    )
    assert float(mean[1]) < float(mean[2])  # the engine's own mean is uncertain


def test_the_reference_can_be_any_engine():
    first = with_outputs("sid-gr", [A, B], 10.0)
    second = with_outputs("sglang", [B, A], 15.0)
    text = text_of([first, second], ["sid_gr", "sglang"], "sglang")
    assert "## Output agreement with sglang" in text
    # sid_gr is faster
    assert "| -33.3% (-33.3% to -33.3%) |" in text and " baseline |" in text
    assert "| sid_gr | SID-GR | example/engine `cccccccccccc` |" in text


def test_summary_with_several_levels_tables_and_charts_each():
    first = with_outputs("sglang", [A, B], {1: 10.0, 4: 20.0}, concurrency=(1, 4))
    second = with_outputs("sglang", [B, A], 20.0, concurrency=(1, 4))
    files = render([first, second], ["sglang", "legacy"], "sglang")
    text = files["summary.md"]
    assert "### Concurrency 1" in text and "### Concurrency 4" in text
    # Against the baseline at the same level: +100% at 1, +0% at 4.
    assert text.count("| +100.0% (+100.0% to +100.0%) |") == 1
    assert "| +0.0% (+0.0% to +0.0%) |" in section(text, "### Concurrency 4")
    assert "![Throughput and latency by concurrency](load.svg)" in text
    assert "| legacy | 4 | 0.0% | 100.0% (100.0%) | 0.0% | 1 |" in text
    root = ET.fromstring(files["load.svg"].split("\n", 1)[1])
    assert len(root.findall(f".//{SVG}polyline")) == 6  # 2 engines, 3 panels
    assert "legacy at concurrency 4: 20.0 ms" in files["load.svg"]


def test_one_level_has_no_chart():
    files = render([with_outputs("sglang", [A, B], 10.0)], ["sglang"], "sglang")
    assert set(files) == {"summary.md"}
    assert "load.svg" not in files["summary.md"]


def test_summary_splits_the_latency_and_tables_the_steps():
    first = with_outputs("sglang", [A, B], {1: 10.0, 4: 20.0}, concurrency=(1, 4))
    second = with_outputs("sglang", [B, A], 20.0, concurrency=(1, 4))
    text = text_of([first, second], ["sglang", "legacy"], "sglang")
    part = section(text, "## Where the time goes")
    columns = "| Engine | Concurrency | Queue (ms) | Prefill (ms) | Decode (ms) |"
    assert columns + " HTTP and response (ms) | Latency (ms) |" in part
    assert "| sglang | 4 | 1.0 | 4.0 | 4.0 | 11.0 | 20.0 |" in part
    # 4 requests a run, each with one 4 ms prefill and two 2 ms decode steps, in 50 ms.
    assert "| sglang | 4 | 4.0 | 1.00 | 2.0 | 1.00 | 64% |" in section(
        text, "## Batching"
    )


def test_gpu_table_adds_each_requests_gpu_time_under_load():
    result = {"levels": [{"concurrency": 4, "latency_ms": [30.0] * 4, "steps": []}]}
    first = with_outputs("sglang", [A, B], 10.0, concurrency=(1, 4))
    first["load"] = {"trace": LOAD_TRACE, "result": result}
    # The second engine overlaps its steps, so it has no capture under load.
    second = with_outputs("sglang", [B, A], 20.0, concurrency=(1, 4))
    text = text_of([first, second], ["sglang", "legacy"], "sglang")
    part = section(text, "## GPU time per request")
    columns = "a request's time in the server (ms) | Kernels running in it (ms) |"
    assert f"| At concurrency 4: {columns} No GPU activity in it (ms) |" in part
    # Each request's own 30 ms, not the kernel time over the requests served
    assert "| sglang | 6.0 | 60.0% | 30.0 | 22.0 | 7.0 |" in part
    assert "| legacy | 6.0 | 60.0% | – | – | – |" in part
    assert '"–": not captured' in part


def test_the_gpu_table_names_the_profiled_concurrency():
    result = {"levels": [{"concurrency": 2, "latency_ms": [30.0] * 4, "steps": []}]}
    found = with_outputs("sglang", [A, B], 10.0, concurrency=(1, 2, 4))
    runs = dataclasses.replace(found["scenario"].runs, profile_concurrency=2)
    found["scenario"] = dataclasses.replace(found["scenario"], runs=runs)
    found["load"] = {"trace": LOAD_TRACE, "result": result}
    part = section(text_of([found], ["sglang"], "sglang"), "## GPU time per request")
    assert "| At concurrency 2: a request's time in the server (ms) |" in part
    assert "| sglang | 6.0 | 60.0% | 30.0 | 22.0 | 7.0 |" in part


def variable(engine, offset):
    """Two rounds at concurrency 1 and 4 with prompts of 100, 200, 300 and 500
    tokens, answered in 10, 12, 14 and 16 ms plus offset."""
    found = with_outputs(engine, [A, B], 10.0, concurrency=(1, 4))
    workload = dataclasses.replace(
        found["scenario"].workload, context_length=500, min_context_length=100
    )
    found["scenario"] = dataclasses.replace(found["scenario"], workload=workload)
    found["lengths"] = [100, 200, 300, 500]
    for run in found["rounds"]:
        latency = [ms + offset for ms in (10.0, 12.0, 14.0, 16.0)]
        run["levels"] = levels(1, 4, latency=latency)
    return found


def test_summary_tables_and_charts_latency_by_prompt_length():
    everything = [variable("sglang", 0.0), variable("sglang", 5.0)]
    files = render(everything, ["sglang", "legacy"], "sglang")
    part = section(files["summary.md"], "## Latency by prompt length")
    columns = "| Concurrency | Prompt tokens | Requests per round |"
    assert columns + " sglang (ms) | legacy (ms) |" in part
    assert "| 1 | 100–199 | 1 | 10.0 | 15.0 |" in part
    assert "| 4 | 400–500 | 1 | 16.0 | 21.0 |" in part
    assert "![Latency by prompt length at concurrency 1](lengths.svg)" in part
    svg = files["lengths.svg"]
    assert "legacy with 400–500-token prompts: 21.0 ms" in svg
    root = ET.fromstring(svg.split("\n", 1)[1])
    assert len(root.findall(f".//{SVG}polyline")) == 2  # one line per engine
    fixed = render([with_outputs("sglang", [A, B], 10.0)], ["sglang"], "sglang")
    assert "lengths.svg" not in fixed and "by prompt length" not in fixed["summary.md"]


def test_a_prompt_length_bin_without_requests_stays_out_of_the_chart():
    """Few prompts can leave a bin of lengths empty: its row has no mean, and the
    chart draws the other bins."""
    everything = [variable("sglang", 0.0), variable("sglang", 5.0)]
    for found in everything:
        found["lengths"] = [100, 200, 200, 500]  # none of 300 to 399 tokens
    files = render(everything, ["sglang", "legacy"], "sglang")
    part = section(files["summary.md"], "## Latency by prompt length")
    assert "| 1 | 200–299 | 2 | 13.0 | 18.0 |" in part
    assert "| 1 | 300–399 | 0 | – | – |" in part
    svg = files["lengths.svg"]
    assert "300–399-token prompts" not in svg
    assert "legacy with 400–500-token prompts: 21.0 ms" in svg


def two_engines():
    return [with_outputs("sglang", [A, B], 10.0), with_outputs("sglang", [B, A], 15.0)]


def other_seed(found):
    workload = dataclasses.replace(found["scenario"].workload, seed=7)
    found["scenario"] = dataclasses.replace(found["scenario"], workload=workload)


def other_reference(found):
    found["baseline"] = "legacy"


def fewer_requests(found):
    found["rounds"][0]["levels"] = levels(1, latency=[15.0] * 3)


def other_beams(found):
    found["outputs"] = {"1": {"another-request": beams(A, B)}}


NOT_ONE_COMPARISON = [
    (other_seed, "legacy and sglang differ in their scenario"),
    (other_reference, "legacy and sglang differ in their baseline"),
    (fewer_requests, "legacy and sglang measured different numbers of requests"),
    (other_beams, "legacy and sglang kept the beams of different requests"),
]


@pytest.mark.parametrize("change, message", NOT_ONE_COMPARISON)
def test_summary_refuses_results_that_are_not_one_comparison(change, message):
    """Engines are paired request by request, so their results must come from
    the same scenario, arms and requests."""
    names = ["sglang", "legacy"]
    everything = two_engines()
    for found in everything:
        found.update(solutions=names, baseline="sglang")
    summary.render(everything, names, "sglang")  # one comparison as saved
    change(everything[1])
    with pytest.raises(ValueError, match=message):
        summary.render(everything, names, "sglang")


def test_chart_assigns_colors_in_order_and_never_cycles():
    series = {
        f"e{i}": [(10.0 + i, None, None), (15.0 + i, None, None)] for i in range(8)
    }
    svg = chart.lines("t", "s", [1, 2], [("p", "ms", series)])
    assert 'class="line l7"' in svg and "l8" not in svg
    series["e8"] = series["e0"]  # a ninth engine has no slot of its own
    assert chart.lines("t", "s", [1, 2], [("p", "ms", series)]) is None


def test_chart_styles_define_every_slot_in_light_and_dark():
    light, dark = chart.STYLE.split("@media (prefers-color-scheme: dark)")
    assert chart.SLOTS == 8
    for i in range(chart.SLOTS):
        assert f".l{i} {{" in light and f".l{i} {{" in dark
        assert f".d{i} {{" in light and f".d{i} {{" in dark


def test_chart_ticks_are_clean():
    assert chart.ticks(9.3) == [0, 2, 4, 6, 8, 10]
    assert chart.ticks(43.0)[-1] == 50


def test_charts_make_room_for_their_title_and_subtitle():
    # SVG text doesn't wrap: a long line widens the chart instead of running past
    # its edge, and short ones keep the usual width.
    series = {"e": [(1.0, None, None), (2.0, None, None)]}
    subtitle = (
        "Qwen3-0.6B · prompts of 256 to 2,048 tokens · 256 beams · 3 output tokens"
    )
    title = (
        "SGLang at another commit, with a much longer name: where a request's time goes"
    )

    def width(svg):
        return float(ET.fromstring(svg.split("\n", 1)[1]).get("width"))

    assert width(chart.lines("t", "s", [1, 2], [("p", "ms", series)])) == 504
    wide = chart.lines("t", subtitle, [1, 2], [("p", "ms", series)])
    assert width(wide) - 60 - 24 >= 0.55 * 12 * len(subtitle)  # from x=60, 12 px
    assert width(chart.stacked("t", "s", "ms", "ms", ["x"], [("r", [1.0])])) == 760
    bars = chart.stacked(title, "s", "ms", "ms", ["x"], [("r", [1.0])])
    assert width(bars) - 116 - 24 >= 0.6 * 16 * len(title)  # from x=116, 16 px bold


def test_charts_are_valid_svg_whatever_their_text():
    svg = chart.stacked(
        "a <b> & c", "s", "ms per request", "ms", ["x", "y"], [("r", [1.0, 2.0])]
    )
    root = ET.fromstring(svg.split("\n", 1)[1])
    assert root.get("aria-label") == "a <b> & c"
    assert "r: y 2.0 ms (67%)" in svg and root.find(f"{SVG}style") is not None
