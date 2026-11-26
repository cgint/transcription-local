#!/usr/bin/env bash
# Run Trelis/voice-isolator (native x86-64 Linux) in Docker linux/amd64 on the Mac. Audio stays local.
# Usage: isolate.sh IN.wav OUT.wav   (16 kHz mono; weights in models/trelis-voice-isolator, gated download)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
IN=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); OUTD=$(cd "$(dirname "$2")" && pwd); OUT=$(basename "$2")
docker run --rm --platform linux/amd64 -v "$ROOT/models/trelis-voice-isolator:/m:ro" -v "$(dirname "$IN"):/in:ro" -v "$OUTD:/out" \
  ghcr.io/astral-sh/uv:python3.11-bookworm-slim \
  uv run -q --no-project --with numpy==2.4.4 --with soundfile==0.13.1 python /m/enhance.py "/in/$(basename "$IN")" "/out/$OUT"
