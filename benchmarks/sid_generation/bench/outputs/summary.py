# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""summary.md and its chart, across the engines measured in one invocation,
from their saved results; templates/summary.md.j2 holds its words and tables.

All engines receive identical requests at every concurrency level, so beams are
compared request by request with a baseline (by default the solution named
`sglang`, else the first), at the same concurrency, using the first round of each.
"""

from bench import engines
from bench.common import fail
from bench.config import load_concurrency
from bench.machine import busy_phases
from bench.outputs import chart, template
from bench.outputs.report import (
    PARTS,
    RESAMPLES,
    by_level,
    inflight_view,
    interval,
    length_rows,
    level_rows,
    scope,
)


def parity(baseline, candidate):
    """Compare {request_id: [(tokens, score), ...]} outputs of two engines."""
    top1, overlap, rank, delta = [], [], [], 0.0
    for rid, expected in baseline.items():
        actual = candidate[rid]
        ref_tokens = [tuple(tokens) for tokens, _ in expected]
        got_tokens = [tuple(tokens) for tokens, _ in actual]
        top1.append(ref_tokens[0] == got_tokens[0])
        overlap.append(len(set(ref_tokens) & set(got_tokens)) / len(ref_tokens))
        rank.append(
            sum(a == b for a, b in zip(ref_tokens, got_tokens)) / len(ref_tokens)
        )
        scores = {tuple(tokens): score for tokens, score in actual}
        for tokens, score in expected:
            if tuple(tokens) in scores:
                delta = max(delta, abs(score - scores[tuple(tokens)]))
    n = len(top1)
    return {
        "top1": sum(top1) / n,
        "overlap": sum(overlap) / n,
        "overlap_min": min(overlap),
        "rank": sum(rank) / n,
        "score_delta": delta,
    }


def check_one_comparison(everything, names):
    """The results must belong to one comparison before they are paired request
    by request: the same solutions, baseline, experiment and scenario, the same
    number of requests in every round and concurrency, and first-round beams of
    the same requests."""
    first = everything[0]

    def requests(results):  # {concurrency: [requests of each round]}
        levels = by_level(results["rounds"]).items()
        return {k: [len(each["latency_ms"]) for each in found] for k, found in levels}

    def beams(results):  # {concurrency: the request IDs with beams}
        return {k: sorted(found) for k, found in results["outputs"].items()}

    for name, results in zip(names[1:], everything[1:]):
        for what in ("solutions", "baseline", "experiment", "scenario"):
            if results[what] != first[what]:
                fail(f"{name} and {names[0]} differ in their {what}")
        if requests(results) != requests(first):
            fail(f"{name} and {names[0]} measured different numbers of requests")
        if beams(results) != beams(first):
            fail(f"{name} and {names[0]} kept the beams of different requests")


def change(level, base):
    """(relative change of the mean against the baseline's at the same level,
    low, high): the 95% interval comes from the paired bootstrap, since both
    engines' resamples draw the same requests."""
    ratios = [a / b - 1 for a, b in zip(level["means"], base["means"])]
    return (level["mean"] / base["mean"] - 1, *interval(ratios))


def mark_noise_floor(rows, refresh):
    """Say for each row of one concurrency whether its change against the
    baseline is beyond the noise floor. The floor comes from `refresh`, the arm
    that measures the baseline again in every round. The whole candidate interval
    must clear the largest absolute endpoint of the refresh interval."""
    floor = next((row["change"] for row in rows if row["name"] == refresh), None)
    noise = max(abs(floor[1]), abs(floor[2])) if floor else None
    for row in rows:
        row["beyond_noise"] = None
        if noise is not None and row["change"] and row["name"] != refresh:
            _, low, high = row["change"]
            row["beyond_noise"] = low > noise or high < -noise


def busy_rows(everything, names):
    """[(engine, server process, why)]: the ones that ran next to other work."""
    return [
        (name, phase, why)
        for name, results in zip(names, everything)
        for phase, why in busy_phases(results["machine"]["phases"])
    ]


def level_view(everything, names, baseline, refresh=None):
    """Per concurrency level, each engine's record (report.level_rows) and its
    change against the baseline; with `refresh`, the arm that measures the
    baseline again, also whether each change is beyond the noise floor."""
    per_engine = [level_rows(results) for results in everything]
    base = per_engine[names.index(baseline)]
    levels = []
    for i, baseline_row in enumerate(base):
        rows = []
        for name, engine in zip(names, per_engine):
            row = engine[i]
            compared = None if name == baseline else change(row, baseline_row)
            rows.append({"name": name, **row, "change": compared})
        mark_noise_floor(rows, refresh)
        levels.append({"k": baseline_row["k"], "engines": rows})
    return levels


def length_view(everything):
    """Mean latency per prompt-length bin at each concurrency, one value per
    engine; None with one prompt length. Every engine gets the same prompts,
    so the bins hold the same requests."""
    per_engine = [length_rows(results) for results in everything]
    if per_engine[0] is None:
        return None
    rows = []
    for i, k in enumerate(everything[0]["scenario"].workload.levels):
        for b, first in enumerate(per_engine[0]):
            rows.append(
                {
                    "k": k,
                    "low": first["low"],
                    "high": first["high"],
                    "requests": first["requests"],
                    "means": [engine[b]["means"][i] for engine in per_engine],
                }
            )
    return rows


def package_rows(everything):
    """[(package, [each engine's version])] of the packages whose versions
    differ between the engines, among the packages every engine's server
    reports (each launcher asks for its own list); None: not installed. A
    difference between engines on different packages is not only their code's.
    """
    reported = [results["rounds"][0]["runtime"]["packages"] for results in everything]
    shared = set(reported[0]).intersection(*reported[1:])
    rows = [(package, [found[package] for found in reported]) for package in shared]
    return sorted(row for row in rows if len(set(row[1])) > 1)


def gpu_rows(everything, names):
    """Kernel time per request of each engine's captures; under load, over each
    request's own time in the server."""
    rows = []
    for name, results in zip(names, everything):
        trace, load = results["trace"], results["load"]
        loaded = inflight_view(load["trace"]) if load else None
        rows.append(
            {
                "name": name,
                "single": trace["kernel_ns"] / trace["windows"] / 1e6,
                "idle_share": trace["busy_ns"]["idle"] / trace["window_ns"],
                **{
                    f"load_{key}": loaded[key] if loaded else None
                    for key in ("server", "kernel", "idle")
                },
            }
        )
    return rows


def view(everything, names, baseline):
    """Everything summary.md shows, as plain numbers and names; everything
    holds each engine's saved results, in command-line order."""
    check_one_comparison(everything, names)
    first = everything[0]
    workload = first["scenario"].workload
    ref = everything[names.index(baseline)]
    experiment = first["experiment"]
    refresh = experiment["refresh"] if experiment else None
    agreement = []
    for name, results in zip(names, everything):
        for k in workload.levels:
            found = parity(ref["outputs"][str(k)], results["outputs"][str(k)])
            agreement.append({"name": name, "k": k, **found})
    return {
        "engines": [
            {"name": name, "title": engines.get(results["solution"].engine).title}
            for name, results in zip(names, everything)
        ],
        "baseline": baseline,
        "model": first["model"],
        "dtype": first["rounds"][0]["runtime"]["dtype"],
        "gpu": first["rounds"][0]["gpu"],
        "driver": first["rounds"][0]["driver"],
        "workload": workload,
        "levels": workload.levels,
        "load_concurrency": load_concurrency(first["scenario"]),
        "runs": first["scenario"].runs,
        "catalog": first["catalog"],
        "resamples": RESAMPLES,
        "experiment": experiment,
        "refresh": refresh,
        "busy": busy_rows(everything, names),
        "busy_at_start": first["machine_start"]["busy"],
        "busy_cores": first["machine"]["busy_cores"],
        "results": level_view(everything, names, baseline, refresh),
        "lengths": length_view(everything),
        "gpu_rows": gpu_rows(everything, names),
        "agreement": agreement,
        "versions": [
            {
                "name": name,
                "title": engines.get(results["solution"].engine).title,
                "image": results["manifest"]["image"],
            }
            for name, results in zip(names, everything)
        ],
        "packages": package_rows(everything),
        "model_pin": first["manifest"]["model"],
    }


def load_chart(found):
    """Throughput, mean latency and p99 against concurrency, one line per
    engine; None with one level or more engines than color slots."""
    levels = found["results"]
    if len(levels) < 2:
        return None
    names = [engine["name"] for engine in found["engines"]]

    def series(value):
        return {
            name: [value(level["engines"][i]) for level in levels]
            for i, name in enumerate(names)
        }

    return chart.lines(
        "Throughput and latency by concurrency",
        scope(found),
        found["levels"],
        [
            (
                "Throughput (requests/s)",
                "requests/s",
                series(lambda row: (row["rate"], *row["ci"]["rate"])),
            ),
            (
                "Mean latency (ms)",
                "ms",
                series(lambda row: (row["mean"], *row["ci"]["mean"])),
            ),
            ("p99 latency (ms)", "ms", series(lambda row: (row["p99"], None, None))),
        ],
    )


def length_chart(found):
    """Mean latency against prompt length at the lowest concurrency, one line
    per engine, where length matters most; None with one prompt length or
    more engines than color slots."""
    rows = found["lengths"]
    if not rows:
        return None
    k = found["levels"][0]
    # A bin without requests has no mean: it stays in the table, not in the chart.
    rows = [row for row in rows if row["k"] == k and row["requests"]]
    labels = [f"{row['low']:,}–{row['high']:,}" for row in rows]
    series = {
        engine["name"]: [(row["means"][i], None, None) for row in rows]
        for i, engine in enumerate(found["engines"])
    }
    return chart.lines(
        f"Latency by prompt length at concurrency {k}",
        scope(found),
        labels,
        [("Mean latency (ms)", "ms", series)],
        axis="Prompt tokens",
        where="with {}-token prompts",
    )


def render(everything, names, baseline):
    """{file name: text} of summary.md and its chart."""
    found = view(everything, names, baseline)
    files = {}
    for name, draw in (("load.svg", load_chart), ("lengths.svg", length_chart)):
        svg = draw(found)
        if svg:
            files[name] = svg
    text = template.render("summary.md.j2", **found, charts=files.keys(), parts=PARTS)
    return {"summary.md": text, **files}
