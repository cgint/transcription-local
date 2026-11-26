#!/bin/sh
# Sequential run matrix (MLX path; one heavy job at a time). Private outputs: transcripts/test-ot-rumble-*.json
# Usage: ./run_all.sh   (log: scratch/rumble-runs.log)
set -e
R="uv run python run_asr.py"
run() { echo "=== $* | gpu jobs: $(pgrep -fl 'mlx_lm|llama-server|eval_llm' | wc -l)"; $R "$@" 2>&1 | grep -v -i warn | tail -1; }
for X in "M 5100 5280" "D 630 720"; do
  set -- $X
  for L in German auto; do
    run --tag $1-$L-c30 --start $2 --end $3 --chunk 30 --language $L
    run --tag $1-$L-single --start $2 --end $3 --chunk 0 --language $L --max-tokens 2048
  done
  run --tag $1-German-c30-filler --start $2 --end $3 --chunk 30 --language German --filler
  run --tag $1-German-c30-nodigits --start $2 --end $3 --chunk 30 --language German --nodigits
done
run --tag full-German-c30 --chunk 30 --language German
run --tag full-auto-c30 --chunk 30 --language auto
