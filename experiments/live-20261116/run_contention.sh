#!/bin/sh
# Live text delay on M at real-time pace: 2 baseline runs vs. 1 run with the 9B corrector load (one LLM call per 10 s) on the same GPU.
W=../../transcripts/mlx4-slices/full-16k.wav
O=../../agent/scratch
uv run python server.py --port 8791 > $O/server-live.log 2>&1 &
SP=$!
until grep -q ready $O/server-live.log; do sleep 2; done
for i in 1 2; do uv run python sim_client.py $W 5100 5280 --speed 1 --port 8791 > $O/contention-base-$i.json; done
mlx_lm.server --model mlx-community/Qwen3.5-9B-4bit --port 8780 --host 127.0.0.1 > $O/llm-contention.log 2>&1 &
LP=$!
until curl -s localhost:8780/v1/models >/dev/null 2>&1; do sleep 2; done
uv run python eval_llm.py --model mlx-community/Qwen3.5-9B-4bit --label contention --context none --excerpts M --pace > $O/contention-eval.out 2>&1 &
EP=$!
uv run python sim_client.py $W 5100 5280 --speed 1 --port 8791 > $O/contention-llm.json
wait $EP
kill $LP $SP
echo contention-finished
