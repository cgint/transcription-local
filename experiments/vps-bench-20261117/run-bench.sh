#!/bin/sh
# Benchmark container on the VPS (run from /root/tl-bench). 2 vCPUs, 3 GiB hard cap,
# no published ports, audio read-only. The /sys overlay makes the runtime see 2 CPUs
# (it sizes its thread pool from the host core count) — measurement-only workaround.
# Usage: ./run-bench.sh <nemo-speech args...>   e.g. bench diarize /audio/x.wav --model /models/...gguf
CPUSET=${CPUSET:-2,3}
printf "0-1\n" > /root/tl-bench/cpu-online-2
exec docker run --rm --cpuset-cpus "$CPUSET" --memory=3g --memory-swap=3g \
  -e NEMO_SPEECH_MODEL_DIR=/models -e OMP_NUM_THREADS=2 \
  -v /root/tl-bench/models:/models \
  -v /root/tl-bench/rt/nemo-speech-0.3.0-linux-x86_64-cpu:/opt/ns:ro \
  -v /root/tl-bench/audio:/audio:ro -v /root/tl-bench/out:/out \
  -v /root/tl-bench/cpu-online-2:/sys/devices/system/cpu/online:ro \
  tl-bench:local /opt/ns/bin/nemo-speech "$@"
