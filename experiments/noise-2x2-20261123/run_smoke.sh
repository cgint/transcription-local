#!/usr/bin/env bash
# 20 s smoke decodes: raw + isolated through both pinned decoders (separate processes).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
B="$ROOT/transcripts/noise-2x2"
cd "$ROOT"
uv run --project experiments/demo-20261118 python experiments/ultra-mlx-20261118/decode.py \
  selcukkubur/parakeet-ultra-mlx "$B/20s-raw.wav" "$B/dec/20s-raw-ultra.json"
uv run --project experiments/demo-20261118 python experiments/ultra-mlx-20261118/decode.py \
  selcukkubur/parakeet-ultra-mlx "$B/20s-inworld.wav" "$B/dec/20s-inworld-ultra.json"
uv run --project experiments/fluid-mlx-20261122 python experiments/fluid-mlx-20261122/decode.py \
  --input "$B/20s-raw.wav" --output "$B/dec/20s-raw-fluid.json"
uv run --project experiments/fluid-mlx-20261122 python experiments/fluid-mlx-20261122/decode.py \
  --input "$B/20s-inworld.wav" --output "$B/dec/20s-inworld-fluid.json"
