# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate normalized generated tokens and cumulative log probabilities."""

import math


def check(result, workload, vocab_size, width=None):
    """Beam count, tokens and scores, in descending score order."""
    width = workload.beam_width if width is None else width
    if len(result) != width:
        raise ValueError(f"{len(result)} beams, expected {width}")
    for tokens, score in result:
        if len(tokens) != workload.output_tokens or any(
            type(t) is not int or not 0 <= t < vocab_size for t in tokens
        ):
            raise ValueError(f"invalid beam tokens {tokens}")
        if not math.isfinite(score):
            raise ValueError("non-finite beam score")
    if len({tuple(tokens) for tokens, _ in result}) != len(result):
        raise ValueError("duplicate beams")
    if any(b[1] > a[1] for a, b in zip(result, result[1:])):
        raise ValueError("beams are not sorted by descending score")
