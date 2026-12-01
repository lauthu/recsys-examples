#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The served runs of sgl-project/sglang#53919, by kind: which scenario, which
# arms, how many rounds. README.md lists the commits and GPUs they ran on.
#
# usage: runs.sh OUTPUT_DIR KIND [NAME]      NAME defaults to KIND-01
#   SOURCES must name the checkouts `main` and `pr`; run_ab.sh and make_arms.py
#   explain the rest of the environment.
#
#   mixed     Qwen3-0.6B, requests of 16, 64 and 256 beams, c = 1, 2, 4, 8
#   fixed     Qwen3-0.6B, every request 256 beams, c = 1, 2, 4, 8
#   native    the mixed workload on a model without a trie
#   wide      beams of 500, 1,000 and 2,000; the KV pool at half the GPU (short)
#   off       the PR with its switch off against main (short)
#   ordinary  the mixed workload, each beam request followed by a regular one
#   1p7b      Qwen3-1.7B, one request at a time, 256 beams, 4,096-token prompts
#   30b       Qwen3-30B-A3B, as 1p7b; main only, static memory 0.85 of the GPU
#   smoke     36 requests per concurrency of the mixed workload: does it serve
set -u
OUT=${1:?output dir}; KIND=${2:?kind of run}; NAME=${3:-$KIND-01}
TOOLS=$(cd "$(dirname "$0")" && pwd)
# eager, main's graphs for 256 beams, with split-KV; then the PR: the width set, any widths, stream-K
SIX="eager@main fixed@main fixed_split_kv@main pr_fixed=fixed@pr variable@pr variable_stream_k@pr"
FOUR="eager@main fixed@main variable@pr variable_stream_k@pr"
case $KIND in
  mixed)    rounds=5; scenario=ab_mixed; arms=$FOUR ;;
  fixed)    rounds=5; scenario=ab_fixed; arms=$SIX ;;
  native)   rounds=3; scenario=native_mixed; arms="eager@main native_fixed@main variable@pr variable_stream_k@pr" ;;
  wide)     rounds=1; scenario=smoke_mixed_2k_c2; arms="eager_mem50@main variable_mem50@pr" ;;
  off)      rounds=1; scenario=smoke_mixed; arms="eager@main pr_eager=eager@pr" ;;
  ordinary) rounds=2; scenario=ab_ordinary; arms="eager_padded@main variable@pr variable_stream_k@pr" ;;
  1p7b)     rounds=5; scenario=ab_1p7b_fixed_ctx4096_c1; arms=$SIX ;;
  30b)      rounds=5; scenario=ab_30b_a3b_fixed_ctx4096_c1
            arms="eager=eager_mem85@main fixed=fixed_mem85@main fixed_split_kv=fixed_split_kv_mem85@main" ;;
  smoke)    rounds=1; scenario=smoke_mixed; arms=$FOUR ;;
  *) echo "unknown kind of run: $KIND" >&2; exit 2 ;;
esac
load() { echo "load $(cut -d' ' -f1-3 /proc/loadavg)"; }
echo "## $(date '+%F %T') $NAME start (${ROUNDS:-$rounds} rounds); $(load)"
ROUNDS=${ROUNDS:-$rounds} bash "$TOOLS/run_ab.sh" "$OUT" "$NAME" $scenario $arms
rc=$?
echo "## $(date '+%F %T') $NAME end, exit=$rc; $(load)"
exit $rc
