# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SGLang and its forks: public SGLang, beam-search-new and vedantjh2-sglang.
All three run SGLang's own HTTP server in the launcher sglang_server.py,
configured by the solution's server_settings plus what server_args() sets."""

import array
import json
import math
import pickle
import struct
import os
import sys
from pathlib import Path

from bench.common import call, fail
from bench.engines.adapter import Adapter, sum_counters

TRIE_HEAD_FILE = "trie_output_head.safetensors"
SHARED = "SGLANG_BEAM_SHARED_CONTEXT_ATTENTION"
TOPK = "SGLANG_BEAM_TRIE_TOPK_LOGPROB"  # "true": normalize over the codebook only
# The same two switches as renamed on vedantjh2's upstream branch
# (sgl-project/sglang#44349, feat/trie-head-shared-attention).
SHARED_ENABLE = "SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION"
TOPK_OPT = "SGLANG_OPT_BEAM_TRIE_TOPK_LOGPROB"
# That branch loads the trie output head only if config.json sets this key.
TRIE_HEAD_KEY = "beam_trie_output_head"
TRIE_CONFIG = "python/sglang/srt/beam_search/trie_config.py"
# The beam width of the shared-context decode graphs: the names the beam decode
# graph runner reads (lauthu/sglang#12 from 71327b5db9, then up to f213b363e3),
# then b5706db99's (configs/solutions/vedantjh2_sglang_shared_graphs.yaml). With
# mixed widths, only steps whose requests all have it replay them.
SHARED_WIDTHS = (
    "SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH",
    "SGLANG_BEAM_DECODE_GRAPH_WIDTH",
    "SGLANG_BEAM_SHARED_CONTEXT_WIDTH",
)
# Without a trie that runner captures those graphs only with this capacity set
# (upstream's name since sgl-project/sglang#53659, the name from 71327b5db9, then
# the one up to f213b363e3).
GRAPH_MAX_NEW_TOKENS = (
    "SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY",
    "SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH_MAX_NEW_TOKENS",
    "SGLANG_BEAM_DECODE_GRAPH_MAX_NEW_TOKENS",
)
# "2": shared-context decode graphs for any widths, padded to captured row counts;
# "3": also for steps that hold ordinary requests (beam width 1) next to beams.
# The values are levels of beam-width support; 1 (one width per step) has no mode.
GRAPH_LEVEL = "SGLANG_BEAM_DECODE_GRAPH_LEVEL"
# Level 3 runs a step with beam and ordinary requests in a beam graph only up to
# this many requests (the engine's default 64); larger steps take the ordinary path.
MAX_MIXED = "SGLANG_BEAM_DECODE_GRAPH_MAX_MIXED_REQUESTS"
# The settings that replaced the level in lauthu/sglang#13: the beam decode graph
# switch without a fixed width is the old level 2, the mixed-batch switch the old
# level 3, with its request cap under a new name.
GRAPH_SWITCH = "SGLANG_ENABLE_BEAM_DECODE_GRAPH"
MIXED_BATCH = "SGLANG_ENABLE_BEAM_DECODE_GRAPH_MIXED_BATCH"
MAX_MIXED_BATCH = "SGLANG_BEAM_DECODE_GRAPH_MIXED_BATCH_MAX_REQUESTS"
# BENCH_DECODE_GRAPH_SIZES=padded (experiment): capture the decode graph sizes of a
# level 2 or 3 arm in an arm without the level, so a baseline pads ordinary and mixed
# steps to the same row counts (its default list is the multiples of the beam width).
GRAPH_SIZES = "BENCH_DECODE_GRAPH_SIZES"
DENSE = "SGLANG_BEAM_TRIE_DENSE_HEAD"  # "true": the trie masks the dense LM head
# Image recipe of the SGLang dev branches, which images/build.sh builds from source.
FROM_SOURCE = (
    "docker/Dockerfile of the source, target framework_final (images/build.sh)"
)


class SGLangAdapter(Adapter):
    source_label = "an SGLang checkout"
    entry = "python/sglang/srt/entrypoints/http_server.py"
    mount = "/sglang"
    fingerprint: tuple[str, ...] = ("python",)
    sections: tuple[str, ...] = ("server_settings",)
    managed_env = Adapter.managed_env | {"SGLANG_PROFILE_V2"}
    # Set by server_args; a solution must not.
    managed_settings = frozenset(
        """model_path host port dtype random_seed cuda_graph_bs_decode
        cuda_graph_bs_prefill max_running_requests beam_search_constraint_dict""".split()
    )

    def validate(self, solution, scenario):
        settings = solution.server_settings
        managed = sorted(self.managed_settings & settings.keys())
        if managed:
            fail(f"server_settings must not set {managed}: the runner sets them")
        if settings.get("tp_size", 1) != 1:
            fail("server_settings need tp_size 1: phase markers need one process")

    def overlaps_steps(self, solution):
        return not solution.server_settings.get("disable_overlap_schedule", False)

    def server(self, config, port, profile):
        env = self.environment(config, profile)
        env.update(PYTHONPATH="/sglang/python:/benchmark-tools", BENCH_ENGINE=self.name)
        env["SGLANG_PROFILE_V2"] = "0"  # the cudaProfilerApi control path
        argv = [sys.executable, "-m", "bench.engines.sglang_server"]
        return argv + ["--config", "/work/run_config.json", "--port", str(port)], env

    def server_args(self, config, port):
        """Where the model and the port are, and what follows from the scenario.

        One deployment serves every concurrency, so it is sized for the largest,
        top. CUDA graph sizes: k requests in flight decode k * beam_width rows;
        prefill sizes come from prefill_tokens. Request slots: every beam holds
        one, and beam-search-new also keeps the request's own; with too few,
        requests queue or the server fails.
        """
        workload = config.workload
        top = max(workload.levels)
        return {
            "model_path": "/model",
            "host": "127.0.0.1",
            "port": port,
            "dtype": config.scenario.model.dtype,
            "random_seed": workload.seed,
            "cuda_graph_bs_decode": [
                workload.beam_width * k for k in range(1, top + 1)
            ],
            "cuda_graph_bs_prefill": prefill_tokens(workload, top),
            # BENCH_SLOT_HEADROOM (experiment): multiply the request slots; SGLang's
            # prefill admission holds a batch to about half of an exact-fit pool.
            "max_running_requests": int(
                float(os.environ.get("BENCH_SLOT_HEADROOM", "1"))
                * top
                * (workload.beam_width + 1)
            ),
        }

    def admin_headers(self, config):
        # Match ServerArgs' explicit setting, then its environment fallback.
        # Read only the RunConfig, never credentials from the client's environment.
        key = config.solution.server_settings.get("admin_api_key") or (
            config.solution.env.get("SGLANG_ADMIN_API_KEY")
        )
        return {"Authorization": f"Bearer {key}"} if key else None

    def freeze_gc(self, config, port):
        """SGLang freezes its GC after the server warmup. With skip_server_warmup it
        posts /freeze_gc to itself before it listens, the call fails, and the GC
        stays unfrozen (lauthu/sglang#6 fixes this in the server). Full collections
        then stalled 4.4% of replies by ~350 ms in 2,000-beam runs."""
        try:
            call(
                port,
                "POST",
                "/freeze_gc",
                text=True,
                headers=self.admin_headers(config),
            )
        except RuntimeError as exc:
            if "HTTP 404" in str(exc):  # an SGLang without the endpoint
                return False
            raise
        return True

    def profile(self, config, port, start):
        # Native endpoints answer with plain text.
        body = {"activities": ["CUDA_PROFILER"]} if start else None
        call(
            port,
            "POST",
            "/start_profile" if start else "/stop_profile",
            body,
            text=True,
            headers=self.admin_headers(config),
        )

    def payload(self, row, workload):
        width = workload.width_of(row["request_id"])
        params = {
            "n": width,
            "max_new_tokens": workload.output_tokens,
            "ignore_eos": True,
            **self.sampling(workload, width),
        }
        return {
            "input_ids": row["input_ids"],
            "rid": row["request_id"],
            "stream": False,
            "sampling_params": params,
        }

    def sampling(self, workload, width):
        return {}

    def beams(self, response, rid):
        meta = response["meta_info"]
        if meta.get("id") != rid:
            fail(f"response does not belong to {rid}")
        if "beam_results" not in meta:  # an ordinary request: one unscored sequence
            return [(response["output_ids"], 0.0)]
        result = []
        for beam in meta["beam_results"]:
            tokens, mean = beam["output_ids"], float(
                beam["meta_info"]["sequence_score"]
            )
            # SGLang reports mean logprob per generated token; scores here are sums.
            result.append((tokens, mean * len(tokens)))
        return result

    def catalog_status(self, port, runtime):
        return runtime.get("catalog")

    def check_source(self, runtime):
        if not runtime["sglang"].startswith("/sglang/"):
            raise RuntimeError(f"imported {runtime['sglang']}, not the mounted SGLang")

    def graph_usage(self, rounds):
        counts = sum_counters(rounds)
        parts = []
        for phase in ("prefill", "decode"):
            graph, eager = (
                counts[f"forward.{phase}.graph"],
                counts[f"forward.{phase}.eager"],
            )
            parts.append(
                f"{phase}: {graph:,} of {graph + eager:,} forwards as graph replays"
            )
        decodes = counts["forward.decode.graph"] + counts["forward.decode.eager"]
        if counts["forward.decode.rows"]:  # the beams of every request batched
            rows = counts["forward.decode.rows"] / decodes
            each = (
                f"{rows:g} rows each"
                if rows.is_integer()
                else f"{rows:.1f} rows on average"
            )
            parts[-1] += f", {each}"
        if mixed := counts["vedantjh2.mixed_decode"]:
            parts.append(
                f"decode with beam and ordinary requests: "
                f"{counts['vedantjh2.mixed_graph']:,} of {mixed:,} forwards as "
                "beam-graph replays"
            )
        return "; ".join(parts)


class BeamSearchNewAdapter(SGLangAdapter):
    name = "sglang-beam-search-new"
    recipe = FROM_SOURCE
    title = "SGLang beam-search-new"
    features = frozenset({"legacy_beam"})  # the branch's use_beam_search scheduler
    catalog_file = "catalog.pkl"

    def validate(self, solution, scenario):
        super().validate(solution, scenario)
        if not solution.server_settings.get("enable_beam_search"):
            fail("sglang-beam-search-new needs server_settings.enable_beam_search true")
        # The branch turns the overlap scheduler off for beam search; say so.
        if not solution.server_settings.get("disable_overlap_schedule"):
            fail(
                "sglang-beam-search-new needs server_settings.disable_overlap_schedule "
                "true: the branch runs beam search without the overlap scheduler"
            )

    def server_args(self, config, port):
        args = super().server_args(config, port)
        if config.catalog_items is not None:
            args["beam_search_constraint_dict"] = self.catalog_source
        return args

    def convert_catalog(self, paths, model, vocab_size):
        """Pickled token trie read by this branch's prefix-constrained trie."""
        root = {"t": False, "c": {}}
        nodes = 1
        for tokens in sorted(paths):
            node = root
            for token in tokens:
                if token not in node["c"]:
                    node["c"][token] = {"t": False, "c": {}}
                    nodes += 1
                node = node["c"][token]
            node["t"] = True
        lengths = {len(path) for path in paths}
        return pickle.dumps(
            {
                "tree": root,
                "num_sequences": len(paths),
                "num_nodes": nodes,
                "num_edges": nodes - 1,
                "max_depth": max(lengths),
                "min_depth": min(lengths),
            },
            protocol=4,
        )

    def sampling(self, workload, width):
        return {"use_beam_search": True}


class NativeSGLangAdapter(SGLangAdapter):
    """SGLang's native `beam_width` API: public SGLang and the vedantjh2 fork."""

    features = frozenset({"native_beam"})  # BeamCoordinator and BeamGroup
    # beam_width 1 is no beam request in this API; such a request decodes greedily.
    ordinary_at_width_one = True

    def sampling(self, workload, width):
        return {"beam_width": width} if width > 1 else {"temperature": 0.0}

    def check_counters(self, config, counters, requests, runtime):
        # Scores are the mean log-probability times the length only at penalty 1.
        if runtime["length_penalty"] != 1.0:
            raise RuntimeError(
                f"length penalty {runtime['length_penalty']} breaks mean-to-sum score conversion"
            )


class PublicSGLangAdapter(NativeSGLangAdapter):
    name = "sglang"
    recipe = "images/Dockerfile.sglang"
    title = "SGLang (public)"
    catalog_supported = False


class Vedantjh2SGLangAdapter(NativeSGLangAdapter):
    name = "vedantjh2-sglang"
    recipe = FROM_SOURCE
    title = "vedantjh2/sglang (trie-head)"
    features = NativeSGLangAdapter.features | {"trie_head", "shared_context"}
    model_view = True
    catalog_file = TRIE_HEAD_FILE
    # The fork admits widths up to its trie frontier, the smallest count of
    # distinct prefixes after the first (BeamCoordinator.validate_and_init).
    catalog_frontier = "trie"

    def validate(self, solution, scenario):
        super().validate(solution, scenario)
        legacy = {"enable_beam_search", "enable_beam_cascade_attention"}
        legacy &= solution.server_settings.keys()
        if legacy:
            fail(
                f"vedantjh2-sglang uses the native beam_width API; remove {sorted(legacy)}"
            )
        for name in (SHARED, TOPK, DENSE, SHARED_ENABLE, TOPK_OPT):
            if solution.env.get(name, "false") not in ("true", "false"):
                fail(f'{name} must be "true" or "false"')
        if solution.env.get(GRAPH_SIZES, "padded") != "padded":
            fail(f'{GRAPH_SIZES} must be "padded" or unset')
        level = self.graph_level(solution.env)
        if level not in ("0", "2", "3"):
            fail(f'{GRAPH_LEVEL} must be "0", "2" or "3"')
        width = self.shared_width(solution.env)
        # Without a catalog the engine's width-free graphs hold the dense LM head;
        # ordinary requests join a beam graph (level 3) only with the trie head.
        if level != "0" and (
            width is not None
            or not self.shared(solution.env)
            or (level == "3" and scenario.catalog is None)
        ):
            fail(
                f"{GRAPH_LEVEL} {level} replaces {SHARED_WIDTHS[0]} and needs "
                "shared-context attention and, at level 3, a catalog"
            )
        if width is not None and (
            not self.shared(solution.env)
            or width != str(scenario.workload.beam_width)
            or (
                scenario.catalog is None
                and self.graph_max_new_tokens(solution.env)
                != str(scenario.workload.output_tokens)
            )
        ):
            fail(
                f"{SHARED_WIDTHS[0]} captures shared-context decode graphs only with "
                f'{SHARED} "true", the scenario\'s beam width and, without a '
                f"catalog, {GRAPH_MAX_NEW_TOKENS[0]} at the scenario's output tokens"
            )
        if scenario.catalog is None:  # native beam search: no trie output head
            if self.dense_head(solution.env):
                fail(f"{DENSE} needs a catalog: the trie masks the dense LM head")
            return
        if scenario.model.sid_codebooks is None:
            fail(
                "vedantjh2-sglang with a catalog needs model.sid_codebooks in the "
                "scenario: where the SID tokens sit in the vocabulary"
            )
        if scenario.workload.output_tokens != 3:
            fail(
                "vedantjh2-sglang with a catalog needs workload.output_tokens 3: its "
                "trie output head takes exactly three SID codebooks"
            )

    def convert_catalog(self, paths, model, vocab_size):
        layout = model.sid_codebooks
        return trie_output_head(
            paths,
            token_start=layout.token_start,
            codebook_size=layout.codebook_size,
            vocab_size=vocab_size,
        )

    def model_config_overrides(self, source):
        """The trie head opt-in, for a checkout whose trie_config.py declares it."""
        trie_config = Path(source) / TRIE_CONFIG
        declared = trie_config.is_file() and f'"{TRIE_HEAD_KEY}"' in trie_config.read_text()
        return {TRIE_HEAD_KEY: True} if declared else {}

    def shared(self, env):
        return "true" in (env.get(SHARED, "false"), env.get(SHARED_ENABLE, "false"))

    def shared_width(self, env):
        return next((env[name] for name in SHARED_WIDTHS if name in env), None)

    def graph_max_new_tokens(self, env):
        return next((env[name] for name in GRAPH_MAX_NEW_TOKENS if name in env), None)

    def graph_level(self, env):
        """"0", "2" or "3": which batches the arm's shared-context decode graphs
        take, from the level where the commit has it, else from the settings that
        replaced it."""
        if GRAPH_LEVEL in env:
            return env[GRAPH_LEVEL]
        if env.get(MIXED_BATCH, "false") == "true":
            return "3"
        width_free = (
            env.get(GRAPH_SWITCH, "false") == "true"
            and self.shared(env)
            and self.shared_width(env) is None
        )
        return "2" if width_free else "0"

    def shared_graphs(self, env):
        return self.shared_width(env) is not None or self.graph_level(env) != "0"

    def server_args(self, config, port):
        args = super().server_args(config, port)
        env = config.solution.env
        if self.graph_level(env) != "0" or env.get(GRAPH_SIZES) == "padded":
            args["cuda_graph_bs_decode"] = padded_row_counts(
                max(config.workload.levels) * config.workload.beam_width
            )
        return args

    def dense_head(self, env):
        return env.get(DENSE, "false") == "true"

    def codebook_normalized(self, env):
        return "true" in (env.get(TOPK, "false"), env.get(TOPK_OPT, "false"))

    def check_counters(self, config, counters, requests, runtime):
        """Every measured request must take the path that was requested: the
        trie output head exactly when there is a catalog, with the requested
        normalization."""
        decode = counters["forward.decode.graph"] + counters["forward.decode.eager"]
        shared = self.shared(config.solution.env)
        codebook = self.codebook_normalized(config.solution.env)
        problems = []
        try:
            super().check_counters(config, counters, requests, runtime)
        except RuntimeError as exc:
            problems.append(str(exc))
        trie = ("compact_decode", "exact_normalizer", "device_history")
        if config.catalog_items is None:
            if any(counters[f"vedantjh2.{name}"] for name in trie):
                problems.append("the trie output head ran without a catalog")
        elif self.dense_head(config.solution.env):
            if (
                counters["vedantjh2.compact_decode"]
                or counters["vedantjh2.exact_normalizer"]
            ):
                problems.append(
                    f"the compact trie output head ran although {DENSE} is true"
                )
            if counters["vedantjh2.device_history"] != requests:
                problems.append("not every request finalized beams with device history")
        else:
            # Ordinary requests decode on the dense LM head, alone or, below level
            # 3, next to beam requests.
            ordinary = self.ordinary_at_width_one and 1 in (
                config.workload.beam_widths or ()
            )
            if ordinary:
                problems += self.mixed_problems(config, counters)
            elif decode <= 0 or counters["vedantjh2.compact_decode"] != decode:
                problems.append(
                    "not every decode forward used the compact trie output head"
                )
            if codebook and counters["vedantjh2.exact_normalizer"]:
                problems.append(
                    f"the full-vocabulary normalizer ran although {TOPK} is true"
                )
            compact = counters["vedantjh2.compact_decode"] if ordinary else decode
            if not codebook and counters["vedantjh2.exact_normalizer"] != compact:
                problems.append(
                    "not every decode forward kept the full-vocabulary normalizer"
                )
            if counters["vedantjh2.device_history"] != requests:
                problems.append("not every request finalized beams with device history")
        # Under mixed widths, fixed-width graphs serve only steps whose requests
        # all have that width, which a run need not contain.
        width_graphs_optional = (
            self.shared_width(config.solution.env) is not None
            and config.workload.beam_widths
        )
        # Steps of ordinary requests alone replay the ordinary decode graph, and
        # so do steps with beam and ordinary requests below level 3.
        ordinary = self.ordinary_at_width_one and 1 in (
            config.workload.beam_widths or ()
        )
        beam_replays = (
            counters["vedantjh2.beam_graph"]
            if ordinary
            else counters["forward.decode.graph"]
        )
        beam_steps = (
            counters["vedantjh2.beam_decode"]
            - (
                0
                if self.graph_level(config.solution.env) == "3"
                else counters["vedantjh2.mixed_decode"]
            )
            if ordinary
            else 1
        )
        if shared and self.shared_graphs(config.solution.env):
            # b5706db99 replays a graph only for a decode batch whose requests
            # are all at one decode step; other batches decode eagerly.
            if beam_replays <= 0 < beam_steps and not width_graphs_optional:
                problems.append("no decode forward replayed a shared-context CUDA graph")
        elif shared and beam_replays:
            problems.append(
                f"decode forwards replayed CUDA graphs although {SHARED_WIDTHS[0]} is "
                "unset: the engine's default width divides a captured row count; "
                "set it"
            )
        if shared and (
            counters["vedantjh2.shared_attention"] < counters["forward.decode.eager"]
        ):
            problems.append(
                "shared-context attention did not run in every eager decode forward"
            )
        if not shared and counters["vedantjh2.shared_attention"]:
            problems.append("shared-context attention ran although it is disabled")
        if problems:
            raise RuntimeError("vedantjh2-sglang check failed: " + "; ".join(problems))

    def mixed_problems(self, config, counters):
        """With ordinary requests in the workload: every decode forward of beam
        requests alone must use the compact trie output head; so must every one
        with beam and ordinary requests at level 3 (up to its request cap), and
        none below it."""
        problems = []
        mixed = counters["vedantjh2.mixed_decode"]
        compact = counters["vedantjh2.compact_decode"]
        mixed_compact = counters["vedantjh2.mixed_compact"]
        if compact - mixed_compact != counters["vedantjh2.beam_decode"] - mixed:
            problems.append(
                "not every decode forward of beam requests alone used the compact "
                "trie output head"
            )
        env = config.solution.env
        if self.graph_level(env) == "3":
            cap = env.get(MAX_MIXED_BATCH, env.get(MAX_MIXED, "64"))
            fits = max(config.workload.levels) <= int(cap)
            if fits and mixed_compact != mixed:
                problems.append(
                    "not every decode forward with beam and ordinary requests used "
                    f"the compact trie output head at {GRAPH_LEVEL} 3"
                )
        elif mixed_compact:
            problems.append(
                "decode forwards with beam and ordinary requests used the compact "
                f"trie output head below {GRAPH_LEVEL} 3"
            )
        return problems

    def setup_rows(self, solution, catalog):
        if catalog:
            normalizer = (
                "codebook-only"
                if self.codebook_normalized(solution.env)
                else "full-vocabulary"
            )
            head = (
                "dense LM head masked by the trie"
                if self.dense_head(solution.env)
                else "compact trie output head"
            )
            text = f"{head}, {normalizer} normalization and device "
            text += "beam history on every measured request"
        else:
            text = "off: no catalog"
        state = "on" if self.shared(solution.env) else "off"
        if self.shared_width(solution.env) is not None:
            state += f" in CUDA graphs at width {self.shared_width(solution.env)}"
        elif self.graph_level(solution.env) == "3":
            state += (
                " in CUDA graphs for any widths and ordinary requests (padded row "
                "counts)"
            )
        elif self.shared_graphs(solution.env):
            state += " in CUDA graphs for any widths (padded row counts)"
        return [
            (
                "Trie output head (observed)",
                f"{text}; shared-context attention {state}",
            )
        ]


def padded_row_counts(max_rows):
    """Decode graph sizes for any split of rows: SGLang's dense list up to 512, then
    each about 12.5% larger than the last, rounded to 16 rows."""
    sizes = [1, 2, 4, 8, 12, *range(16, 257, 8), *range(272, 513, 16)]
    while sizes[-1] < max_rows:
        sizes.append(-(-sizes[-1] * 9 // 8 // 16) * 16)
    return [s for s in sizes if s < max_rows] + [max_rows]


def trie_output_head(paths, *, token_start, codebook_size, vocab_size):
    """trie_output_head.safetensors for the vedantjh2-sglang trie output head.

    Depth d of a three-token path must lie in codebook range
    [token_start + d * codebook_size, token_start + (d + 1) * codebook_size).
    The file stores range-local codes as three-level CSR int32 indices; the
    fork reads exactly three codebooks.
    """
    if token_start < 0 or codebook_size <= 0:
        raise ValueError("sid_codebooks needs token_start >= 0 and codebook_size > 0")
    if token_start + 3 * codebook_size > vocab_size:
        raise ValueError("sid_codebooks ranges exceed the model vocabulary")
    tree = {}
    for path in paths:
        if len(path) != 3:
            raise ValueError("trie output head paths must have exactly three tokens")
        codes = [
            token - token_start - depth * codebook_size
            for depth, token in enumerate(path)
        ]
        if any(not 0 <= code < codebook_size for code in codes):
            raise ValueError(
                f"token path {path} is outside the model.sid_codebooks ranges"
            )
        tree.setdefault(codes[0], {}).setdefault(codes[1], []).append(codes[2])
    roots, level1, level2 = sorted(tree), [], []
    level1_offsets, level2_offsets = [0], [0]
    for a in roots:
        for b in sorted(tree[a]):
            level1.append(b)
            level2.extend(sorted(tree[a][b]))
            level2_offsets.append(len(level2))
        level1_offsets.append(len(level1))
    arrays = {
        "root_token_ids": roots,
        "level1_offsets": level1_offsets,
        "level1_token_ids": level1,
        "level2_offsets": level2_offsets,
        "level2_token_ids": level2,
    }
    header = {
        "__metadata__": {
            "format_version": "1",
            "token_start": str(token_start),
            "codebook_size": str(codebook_size),
            "num_codebooks": "3",
        }
    }
    payload = bytearray()
    for name, values in arrays.items():
        start = len(payload)
        packed = array.array("i", values)
        if sys.byteorder != "little":
            packed.byteswap()
        payload += packed.tobytes()
        header[name] = {
            "dtype": "I32",
            "shape": [len(values)],
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + bytes(payload)


def prefill_tokens(workload, top):
    """Prefill CUDA graph sizes in tokens for up to `top` requests in flight.

    Fixed lengths: k prompts of context_length for k = 1..top. Variable lengths:
    1.5x steps from min_context_length up to top * context_length, so a batch pads
    by less than 1.5x; SGLang replays a prefill graph only below 2x padding and
    runs the batch eagerly otherwise.
    """
    longest, shortest = workload.context_length, workload.min_context_length
    if shortest is None:
        return [longest * k for k in range(1, top + 1)]
    sizes, size = [], shortest
    while size < top * longest:
        sizes.append(size)
        size = math.ceil(size * 1.5)
    return sizes + [top * longest]
