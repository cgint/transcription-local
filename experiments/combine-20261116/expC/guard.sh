#!/bin/bash
# Run a command; kill its process tree if total RSS exceeds LIMIT_GIB (default 40).
LIMIT_KB=$(( ${LIMIT_GIB:-40} * 1024 * 1024 ))
"$@" & PID=$!
while kill -0 $PID 2>/dev/null; do
  RSS=$(ps -o rss= -g $(ps -o pgid= -p $PID | tr -d ' ') 2>/dev/null | awk '{s+=$1} END {print s+0}')
  if [ "$RSS" -gt "$LIMIT_KB" ]; then echo "GUARD: RSS ${RSS} KB > limit, killing" >&2; kill -TERM $PID; sleep 2; kill -KILL $PID 2>/dev/null; exit 99; fi
  sleep 2
done
wait $PID
