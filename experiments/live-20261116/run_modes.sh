#!/bin/sh
# before/after: stream the meeting excerpt to the server per spec (one server at a time; MLX).
# spec: MODE or MODE+flush or MODE+flush0.5  (MODE = off|pause|kuroko)
T=../../transcripts
for spec in "$@"; do
  m=${spec%%+*}; F=""
  case "$spec" in *+flush) F="--flush";; *+flush*) F="--flush ${spec#*+flush}";; esac
  uv run python server.py --port 8771 --turns $m $F > $T/test-ot-kuroko-server-$spec.log 2>&1 &
  until grep -q "^ready" $T/test-ot-kuroko-server-$spec.log 2>/dev/null; do sleep 2; done
  uv run python sim_client.py $T/mlx4-slices/full-16k.wav 5100 5280 --port 8771 --out $T/test-ot-kuroko-$spec.md > $T/test-ot-kuroko-$spec.stats.json 2>&1
  pkill -f "server.py --port 8771"; sleep 3
done
