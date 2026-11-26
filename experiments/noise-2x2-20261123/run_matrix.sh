#!/usr/bin/env bash
# 2x2 noise matrix runner. Usage: run_matrix.sh EXCERPT COND
# EXCERPT: M or D   COND: clean | babble10 | babble5
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
EX=$1; COND=$2
IN="$ROOT/transcripts/noise-2x2/$EX-$COND.wav"
OUT="$ROOT/transcripts/noise-2x2/dec"
mkdir -p "$OUT"
cd "$ROOT"
uv run --project experiments/demo-20261118 python experiments/ultra-mlx-20261118/decode.py \
  selcukkubur/parakeet-ultra-mlx "$IN" "$OUT/$EX-$COND-ultra.json"
uv run --project experiments/fluid-mlx-20261122 python experiments/fluid-mlx-20261122/decode.py \
  --input "$IN" --output "$OUT/$EX-$COND-fluid.json"
