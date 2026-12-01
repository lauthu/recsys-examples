#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The tables of a finished run, as Markdown on standard output: latency per arm,
# paired changes against one or two reference arms, returned beams against
# them, and how the decode batches ran.
#
# usage: tables.sh RUN_DIR REFERENCE SECOND_REFERENCE ARM...
#   REFERENCE         the arm the first tables compare against
#   ARM...            the other arms
#   SECOND_REFERENCE  one of ARM...: a second table of paired changes against
#                     it ("-" for none)
# Run it between served runs: the bootstrap takes some seconds of CPU.
set -u
dir=${1:?run dir}; reference=${2:?reference arm}; second=${3:?second reference arm, or -}; shift 3
TOOLS=$(cd "$(dirname "$0")" && pwd)
py() { ${PYTHON_BIN:-python3} "$@"; }
# compare_arms.py prints several tables; this keeps the one of paired changes.
paired() { awk '/^Paired change/ {on = 1} on && /^$/ && seen {exit} on {print} on && /^\| ---/ {seen = 1}'; }
others=()
for arm in "$@"; do [ "$arm" != "$second" ] && others+=("$arm"); done
py "$TOOLS/compare_arms.py" "$dir" "$reference" "$@"
if [ "$second" != "-" ]; then
  echo; py "$TOOLS/compare_arms.py" "$dir" "$second" "${others[@]}" | paired; echo
fi
echo
py "$TOOLS/compare_outputs.py" "$dir" "$reference" "$@"
if [ "$second" != "-" ]; then
  echo; py "$TOOLS/compare_outputs.py" "$dir" "$second" "${others[@]}"
fi
echo
py "$TOOLS/decode_batches.py" "$dir" "$reference" "$@"
