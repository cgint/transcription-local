#!/bin/sh
# stream saved sessions through the server in a mode; mode label = $1 (off|pause|kuroko), extra server args after
T=../../transcripts
M=$1; shift
uv run python server.py --port 8771 --turns $M "$@" > $T/test-ot-kuroko-server-sess-$M.log 2>&1 &
until grep -q "^ready" $T/test-ot-kuroko-server-sess-$M.log 2>/dev/null; do sleep 2; done
for s in 170919 172345 171334 171218 172911 170614 175114; do
  uv run python sim_client.py $T/live-sessions/live-20261116-$s.wav 0 100 --port 8771 --speed 2 --out $T/test-ot-kuroko-sess-$M-$s.md > /dev/null 2>&1
done
pkill -f "server.py --port 8771"
