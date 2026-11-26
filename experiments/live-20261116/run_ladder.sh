#!/bin/sh
# usage: run_ladder.sh HF_MODEL LABEL  — serves the model on :8780, runs M,D,E1-E6 in both contexts, stops the server.
M="$1"; L="$2"
mlx_lm.server --model "$M" --port 8780 --host 127.0.0.1 > ../../agent/scratch/llm-$L.log 2>&1 &
PID=$!
until curl -s localhost:8780/v1/models >/dev/null 2>&1; do sleep 2; done
./run_llm_eval.sh "$M" "$L" M,D,E1,E2,E3,E4,E5,E6
kill $PID
