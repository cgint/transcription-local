#!/usr/bin/env bash
# scripts/init.sh — One-command setup, self-test, and launch helper for transcription-local.
#
# Usage:
#   ./scripts/init.sh            # check prerequisites + sync isolated uv env
#   ./scripts/init.sh test       # run unit tests (no model downloads needed)
#   ./scripts/init.sh live [...] # start the Live Speaker Lanes server (extra args passed through)
#   ./scripts/init.sh vad        # download optional Silero VAD model (2 MB, MIT) for pause-rule turns

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE_DIR="$REPO_ROOT/experiments/live-20261116"
CMD="${1:-setup}"
shift || true

info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

check_prereqs() {
    command -v uv >/dev/null 2>&1 || die "uv is required. Install: https://docs.astral.sh/uv/getting-started/installation/"
    if ! command -v ffmpeg >/dev/null 2>&1; then
        warn "ffmpeg not found (optional for live mic, required for audio file/demo conversion: brew install ffmpeg)"
    fi
    if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
        warn "Live MLX prototype targets Apple Silicon (macOS arm64). Detected $(uname -s)/$(uname -m). See docs/docker-vps-gap-analysis.md for x86 CPU."
    fi
}

do_setup() {
    check_prereqs
    info "Syncing isolated Python environment in experiments/live-20261116 (uv sync)..."
    (cd "$LIVE_DIR" && uv sync)
    info "Setup complete."
    cat <<EOF

Next steps:
  1. Run unit tests (no model download):
       ./scripts/init.sh test
  2. Start Live Speaker Lanes (downloads Parakeet Ultra + Nemotron-3-Diarization on first run):
       ./scripts/init.sh live
     Then open: http://127.0.0.1:8770
  3. Optional: download Silero VAD (2 MB) for pause-rule paragraph formatting:
       ./scripts/init.sh vad
EOF
}

do_test() {
    check_prereqs
    info "Running Live Speaker Lanes unit tests..."
    (cd "$LIVE_DIR" && uv run --group dev python -m pytest -q -p no:cacheprovider)
    info "Running CLI wrapper tests..."
    (cd "$REPO_ROOT" && bash tests/test_transcribe.sh)
}

do_vad() {
    mkdir -p "$LIVE_DIR/models"
    info "Downloading silero_vad.onnx (MIT, ~2 MB) into experiments/live-20261116/models/..."
    curl -fsSL -o "$LIVE_DIR/models/silero_vad.onnx" \
        https://huggingface.co/cloud0day3/kuroko/resolve/main/onnx/silero_vad.onnx
    info "Saved $LIVE_DIR/models/silero_vad.onnx"
}

do_live() {
    check_prereqs
    if [[ ! -d "$LIVE_DIR/.venv" ]]; then
        do_setup
    fi
    info "Starting Live Speaker Lanes on http://127.0.0.1:8770 (Ctrl-C to stop)..."
    cd "$LIVE_DIR"
    exec uv run python server.py "$@"
}

case "$CMD" in
    setup|init) do_setup ;;
    test)       do_test ;;
    vad)        do_vad ;;
    live)       do_live "$@" ;;
    -h|--help|help)
        sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
        ;;
    *)
        die "Unknown command: $CMD (expected: setup | test | vad | live | help)"
        ;;
esac
