#!/usr/bin/env bash
# Any recording (+ optional start/end, + optional names file) -> offline HTML demo page + MP4.
# Usage: make_demo.sh INPUT START END OUTDIR [names.json]
#   INPUT  any audio/video file ffmpeg can read      START/END  seconds or [h:]m:s ("0" / "-" = whole file / to the end)
#   OUTDIR gets: cut.wav audio.m4a demo.json demo.html demo.mp4 (+ shot.png)
# Env: TITLE="..." page title (default "Speaker demo"); VIDEO=0 skips the MP4; FPS=25;
#      ASR=ultra|v3 speech-to-text model (default ultra);
#      CONTEXT=300 seconds of extra audio around the excerpt for diarization (0 = excerpt only)
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,7p' "$0"; exit 2; }
IN=$1; START=$2; END=$3; OUT=$4; NAMES=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH="$PATH:/opt/homebrew/bin"   # ffmpeg/ffprobe (macOS bash 3.2 + Homebrew)
FF=ffmpeg
RUN() { uv run --project "$HERE" python "$@"; }
mkdir -p "$OUT"
T0=$(date +%s)
CUT=(-ss "$START"); [ "$START" = "0" ] || [ "$START" = "-" ] && CUT=()
[ "$END" = "-" ] || [ "$END" = "" ] || CUT+=(-to "$END")
# 1) cut once from the original: 16 kHz mono wav for the models, AAC m4a (page + video audio)
"$FF" -loglevel error -y ${CUT[@]+"${CUT[@]}"} -i "$IN" -vn -ac 1 -ar 16000 "$OUT/cut.wav"
"$FF" -loglevel error -y ${CUT[@]+"${CUT[@]}"} -i "$IN" -vn -ac 1 -c:a aac -b:a 64k "$OUT/audio.m4a"
# 2) ASR + diarization -> demo.json
RUN "$HERE/analyse.py" "$OUT/cut.wav" "$OUT/demo.json" ${NAMES:+--names "$NAMES"} --input "$IN" --context "${CONTEXT:-300}" --asr "${ASR:-ultra}" --source "$(basename "$IN")" --start "$START" --end "$END" --title "${TITLE:-Speaker demo}"
# 3) page
RUN "$HERE/build_page.py" "$OUT/demo.json" "$OUT/audio.m4a" "$OUT/demo.html" --title "${TITLE:-Speaker demo}"
# 4) video
if [ "${VIDEO:-1}" != "0" ]; then
  RUN "$HERE/render_video.py" "$OUT/demo.html" "$OUT/audio.m4a" "$OUT/demo.mp4" --fps "${FPS:-25}"
fi
echo "done in $(( $(date +%s) - T0 )) s -> $OUT"
