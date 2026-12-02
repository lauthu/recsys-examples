# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engines. Each family has an adapter, which tells the runner and the
client how to configure, start, call and check its engines (adapter.py), and
a launcher, which runs the engine's own HTTP server in the container with the
patches it lists (patching.py):

    sglang.py                     SGLang: adapter and launcher
    vllm_gr.py  vllm_gr_server.py vLLM-GR: adapter and launcher
    sid_gr.py  sid_gr_server.py   SID-GR: adapter and launcher

SID-GR's launcher is a file of its own because the engine's start script runs
it as its Python interpreter, and it must import next to nothing: more modules
in that process stalled measured requests.

This package loads no adapter until get() asks for one.
"""

import functools
import importlib

# A solution's `engine` -> "module:adapter class" in this package.
ENGINES = {
    "vllm-gr": "vllm_gr:VllmGrAdapter",
    "sid-gr": "sid_gr:SidGrAdapter",
    "sglang": "sglang:SGLangAdapter",
}


@functools.cache
def get(engine):
    """The adapter of an engine name, as a solution gives it in `engine`; one
    instance per engine, since adapters hold no state."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {', '.join(ENGINES)}")
    module, _, name = ENGINES[engine].partition(":")
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)()
