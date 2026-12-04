# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the patched native vllm serve CLI. The single-GPU uni executor puts
the worker and scheduler in one EngineCore process. A named worker RPC
installs their hooks after GR installs its own, before the first warmup.
"""

import contextlib
import gc
import importlib.metadata
import itertools
import os
from time import perf_counter_ns

from bench.engines.patching import Patch, apply, configuration

MARKS = os.environ.get("BENCH_PROFILE", "0")
_capturing = False
_requests: dict = {}
_scores: dict = {}
_steps: list = []
_open: dict = {}  # (session_id, dispatch_id) -> step until update_from_output
_windows = itertools.count(1)
_decode_replays = 0
_installed: list = []


def take(records):
    result = records.copy()
    records.clear()
    return result


@contextlib.contextmanager
def mark(label):
    if not _capturing:
        yield
        return
    from torch.cuda import nvtx

    handle = nvtx.range_start("bench/" + label)
    try:
        yield
    finally:
        nvtx.range_end(handle)


def time_request(original):
    async def wrapped(serving, request, raw_request):
        rid = request.request_id
        started = perf_counter_ns()
        try:
            with mark(("inflight:" if MARKS == "steps" else "request:") + rid):
                return await original(serving, request, raw_request)
        finally:
            _requests[rid] = [started, perf_counter_ns()]

    return wrapped


def read_scores(original):
    def wrapped(*args, **kwargs):
        results = original(*args, **kwargs)
        for item in results:
            rid = item.request_id.removeprefix("cmpl-")
            _scores[rid] = [beam.cumulative_logprob for beam in item.outputs]
        return results

    return wrapped


def stage_key(stage):
    return stage.session_id, stage.dispatch_id


def schedule(original):
    def wrapped(*args, **kwargs):
        started = perf_counter_ns()
        output = original(*args, **kwargs)
        launched = perf_counter_ns()
        for m in getattr(output, "gr_stage_metadata", {}).values():
            # _generate_request_id prefixes the randomized native session ID
            # with the external completion ID. Each benchmark POST has one prompt.
            rid = m.session_id.partition("-gr-beam-v1-")[0].removeprefix("cmpl-")
            prefill = m.stage_index == 0
            step = {
                "kind": m.kind.value,
                "requests": [rid],
                "rows": 1 if prefill else m.beam_params.beam_width,
                "tokens": m.num_prompt_tokens if prefill else None,
                "scheduled_ns": started,
                "launched_ns": launched,
            }
            if _capturing and MARKS == "steps":
                from torch.cuda import nvtx

                number = next(_windows)
                step["window"] = (number, nvtx.range_start(f"bench/step:{number}"))
            _open[stage_key(m)] = step
        return output

    return wrapped


def finish(original):
    def wrapped(self, scheduler_output, *args, **kwargs):
        result = original(self, scheduler_output, *args, **kwargs)
        ended = perf_counter_ns()
        for m in getattr(scheduler_output, "gr_stage_metadata", {}).values():
            step = _open.pop(stage_key(m))
            if "window" in step:
                from torch.cuda import nvtx

                nvtx.range_end(step.pop("window")[1])
            _steps.append({**step, "finished_ns": ended})
        return result

    return wrapped


def stage_scope(section):
    def hook(original):
        def wrapped(self, *args, **kwargs):
            if not _capturing:
                return original(self, *args, **kwargs)
            if section == "model":
                (m,) = args[0].gr_stage_metadata.values()
            else:
                (entry,) = self.pending[0].entries
                m = entry.metadata
            step = _open[stage_key(m)]
            rid = step["window"][0] if MARKS == "steps" else step["requests"][0]
            label = f"decode_{m.stage_index}" if m.stage_index else "prefill"
            if MARKS == "steps":
                label = m.kind.value
            with mark(f"phase:{rid}:{label}"), mark(f"section:{rid}:{section}"):
                return original(self, *args, **kwargs)

        return wrapped

    return hook


def count_replay(original):
    def wrapped(*args, **kwargs):
        global _decode_replays
        result = original(*args, **kwargs)
        _decode_replays += 1
        return result

    return wrapped


def patches():
    scheduler = "vllm.v1.core.sched.scheduler:Scheduler"
    runner = "vllm_gr.v1.worker.cuda.gpu_beam_stage_runner:GPUBeamStageRunner"
    return [
        Patch(
            "vllm_gr.v1.worker.cuda.beam_decode_graph:BeamDecodeGraph.replay",
            count_replay,
            "count actual decode graph replays",
        ),
        Patch(
            f"{scheduler}.schedule",
            schedule,
            "stage metadata and schedule/launch times",
        ),
        Patch(
            f"{scheduler}.update_from_output",
            finish,
            "time each dispatch through result processing",
        ),
        Patch(
            f"{runner}.execute",
            stage_scope("model"),
            "NVTX model forward by phase",
            profile_only=True,
        ),
        Patch(
            f"{runner}.sample",
            stage_scope("beam_selection"),
            "NVTX beam selection by phase",
            profile_only=True,
        ),
    ]


def http_patches():
    return [
        Patch(
            "vllm_gr.entrypoints.openai.completion_batch_patch:_delegate_completion",
            time_request,
            "handler times and profile request range",
        ),
        Patch(
            "vllm_gr.entrypoints.beam_search.output_processor:BeamSearchOutputProcessor.process_online_outputs",
            read_scores,
            "native cumulative scores in completion choice order",
        ),
    ]


class PilotWorker:
    """Methods added by vLLM's worker_extension_cls, called only between requests."""

    def pilot_install(self):
        _installed.extend(apply(patches(), MARKS != "0"))

    def pilot_runtime(self):
        backend = self.vllm_config.attention_config.backend.name
        return {
            "dtype": str(next(self.get_model().parameters()).dtype).removeprefix(
                "torch."
            ),
            "attention": {"prefill": backend, "decode": backend},
            "overlap": self.vllm_config.scheduler_config.async_scheduling,
            "runner": type(self.model_runner).__name__,
            "counters": {"decode.graph_replays": _decode_replays},
            "steps": take(_steps),
            "patches": [p.target for p in _installed],
        }

    def pilot_freeze_gc(self):
        gc.collect()
        gc.freeze()
        return gc.get_freeze_count() > 0

    def pilot_profile(self, start):
        global _capturing
        import torch

        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            cudart = torch.cuda.cudart()
            code = cudart.cudaProfilerStart() if start else cudart.cudaProfilerStop()
        if int(code) != 0:
            raise RuntimeError(
                f"cudaProfiler{'Start' if start else 'Stop'} returned {code}"
            )
        _capturing = start


def main():
    from fastapi import APIRouter, Request
    from vllm.entrypoints.cli.main import main as serve
    from vllm.entrypoints.openai.completion.api_router import router as completions

    installed = apply(http_patches(), MARKS != "0")

    @contextlib.asynccontextmanager
    async def lifespan(app):
        # Startup fails before accepting traffic if a patch target is missing.
        await app.state.engine_client.collective_rpc("pilot_install")
        yield

    router = APIRouter(lifespan=lifespan)

    @router.get("/pilot/ready")
    async def ready(request: Request):
        await request.app.state.engine_client.check_health()
        return {"ready": True}

    @router.get("/pilot/runtime")
    async def runtime(request: Request):
        (snapshot,) = await request.app.state.engine_client.collective_rpc(
            "pilot_runtime"
        )
        snapshot["patches"].extend(p.target for p in installed)
        return {
            **snapshot,
            "pid": os.getpid(),
            "requests": take(_requests),
            "beam_scores": take(_scores),
            "packages": {
                p: importlib.metadata.version(p) for p in ("vllm-gr", "vllm", "torch")
            },
        }

    @router.post("/pilot/freeze_gc")
    async def freeze_gc(request: Request):
        (worker_frozen,) = await request.app.state.engine_client.collective_rpc(
            "pilot_freeze_gc"
        )
        gc.collect()
        gc.freeze()
        if not (worker_frozen and gc.get_freeze_count()):
            raise RuntimeError("could not freeze both serving processes")
        return {"frozen": True}

    @router.get("/pilot/config")
    async def config(request: Request):
        cfg = request.app.state.engine_client.vllm_config
        # Keep native GR keys at the level where the report compares solution
        # settings, alongside the resolved vLLM configuration.
        settings = {k: v for k, v in vars(cfg).items() if not k.startswith("_")}
        settings.update(cfg.additional_config["vllm_gr"]["gr"])
        return configuration(
            settings, "VllmConfig and resolved gr settings", os.environ
        )

    def capture(start):
        async def control(request: Request):
            global _capturing
            await request.app.state.engine_client.collective_rpc(
                "pilot_profile", args=(start,)
            )
            _capturing = start
            return {"capturing": start}

        return control

    if MARKS != "0":
        for start in (True, False):
            router.add_api_route(
                "/pilot/profile/" + ("start" if start else "stop"),
                capture(start),
                methods=["POST"],
            )
    completions.include_router(router)
    serve()


if __name__ == "__main__":
    from bench.engines import vllm_gr_server

    vllm_gr_server.main()
