#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# One A/B run: a fresh server per arm and round, the arms alternating from
# round to round; the scenario fixes the requests per concurrency. Keeps the
# server logs.
#
# usage: run_ab.sh OUTPUT_DIR NAME SCENARIO ARM[=SOLUTION]@SOURCE ...
#   make_arms.py explains the arms and SOURCES, MODELS_DIR, CATALOG, IMAGE, HARNESS.
#   environment:
#     GPU          the GPU's UUID or index (required)
#     SERVER_CPUS  CPUs for the server (default 4-6,20-22: three cores and their siblings)
#     CLIENT_CPUS  CPU for the client (default 7)
#     OWN_CPU      CPU for the benchmark's own process (default 23)
#     LOGS_CPU     CPU for the copy of the server logs (default 8)
#     ROUNDS       rounds (default 5)
#   The GPU and those CPUs must have nothing else to do, and the machine should
#   be quiet: work on other cores has moved these latencies by several percent.
set -u
OUT=${1:?output dir}; NAME=${2:?run name}; SCENARIO=${3:?scenario}; shift 3
TOOLS=$(cd "$(dirname "$0")" && pwd)
export GPU=${GPU:?the GPU to run on}
export SERVER_CPUS=${SERVER_CPUS:-4-6,20-22} CLIENT_CPUS=${CLIENT_CPUS:-7} OWN_CPU=${OWN_CPU:-23}
export PYTHON_BIN=${PYTHON_BIN:-/usr/bin/python3}
mkdir -p "$OUT"
echo "$(date '+%F %T') start $NAME" >> "$OUT/runs.log"
$PYTHON_BIN "$TOOLS/make_arms.py" "$SCENARIO" "$OUT/$NAME-arms.json" "$@" || exit 2
taskset -c ${LOGS_CPU:-8} $PYTHON_BIN "$TOOLS/keep_server_logs.py" "$OUT/$NAME" "$OUT/$NAME.server-logs" $$ &
$PYTHON_BIN "$TOOLS/run_arms.py" "$OUT/$NAME-arms.json" "$OUT/$NAME" --rounds "${ROUNDS:-5}" > "$OUT/$NAME.log" 2>&1
rc=$?
echo "$(date '+%F %T') end $NAME exit=$rc" >> "$OUT/runs.log"
exit $rc
