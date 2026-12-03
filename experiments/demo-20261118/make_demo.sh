#!/usr/bin/env bash
# Any recording (+ optional start/end, + optional names file) -> offline HTML demo page + MP4.
# Uses the extracted `diarscribe` CLI (https://github.com/cgint/diarscribe, ~/dev/diarscribe) for ASR + diarization.
# Usage: make_demo.sh INPUT START END OUTDIR [names.json]
#   INPUT  any audio/video file ffmpeg can read      START/END  seconds or [h:]m:s ("0" / "-" = whole file / to the end)
#   OUTDIR gets: audio.m4a diarscribe.json demo.json demo.html demo.mp4
# Env: TITLE="..." page title (default "Speaker demo"); VIDEO=0 skips the MP4; FPS=25;
#      ASR=ultra|v3 speech-to-text model (default ultra);
#      CONTEXT=300 seconds of extra audio around the excerpt for diarization (0 = excerpt only);
#      DIARSCRIBE_DIR=~/dev/diarscribe (used if `diarscribe` is not on PATH)
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,8p' "$0"; exit 2; }
IN=$1; START=$2; END=$3; OUT=$4; NAMES=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH="$PATH:/opt/homebrew/bin"   # ffmpeg/ffprobe (macOS bash 3.2 + Homebrew)
FF=ffmpeg
RUN() { uv run --project "$HERE" python "$@"; }
mkdir -p "$OUT"
T0=$(date +%s)
CUT=(-ss "$START"); [ "$START" = "0" ] || [ "$START" = "-" ] && CUT=()
[ "$END" = "-" ] || [ "$END" = "" ] || CUT+=(-to "$END")
# 1) AAC audio for the HTML page + MP4
"$FF" -loglevel error -y ${CUT[@]+"${CUT[@]}"} -i "$IN" -vn -ac 1 -c:a aac -b:a 64k "$OUT/audio.m4a"
# 2) ASR + diarization via standalone `diarscribe` CLI -> diarscribe.json -> demo.json
DIAR_ARGS=("$IN" -f json -o "$OUT/diarscribe.json" --overwrite --asr "${ASR:-ultra}")
[ "$START" = "0" ] || [ "$START" = "-" ] || DIAR_ARGS+=(--start "$START")
[ "$END" = "-" ] || [ "$END" = "" ] || DIAR_ARGS+=(--end "$END")
[ -n "${CONTEXT:-}" ] && DIAR_ARGS+=(--context "$CONTEXT")
[ -n "$NAMES" ] && DIAR_ARGS+=(--names "$NAMES")
if command -v diarscribe >/dev/null 2>&1; then
  diarscribe "${DIAR_ARGS[@]}"
else
  uv run --project "${DIARSCRIBE_DIR:-$HOME/dev/diarscribe}" diarscribe "${DIAR_ARGS[@]}"
fi
PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" RUN -c 'import json, pathlib, sys; from demo_core import to_demo_json
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
out = to_demo_json(d, title=sys.argv[3], source=sys.argv[4], start=sys.argv[5], end=sys.argv[6])
pathlib.Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")' \
  "$OUT/diarscribe.json" "$OUT/demo.json" "${TITLE:-Speaker demo}" "$(basename "$IN")" "$START" "$END"
# 3) page
RUN "$HERE/build_page.py" "$OUT/demo.json" "$OUT/audio.m4a" "$OUT/demo.html" --title "${TITLE:-Speaker demo}"
# 4) video
if [ "${VIDEO:-1}" != "0" ]; then
  RUN "$HERE/render_video.py" "$OUT/demo.html" "$OUT/audio.m4a" "$OUT/demo.mp4" --fps "${FPS:-25}"
fi
echo "done in $(( $(date +%s) - T0 )) s -> $OUT"
