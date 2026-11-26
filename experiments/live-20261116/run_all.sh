#!/bin/sh
# run one variant over every dataset that has a cached diarization (stage 2 of eval_turns.py)
V=$1
for f in ../../transcripts/test-ot-turns-cache/*.npz; do
  n=$(basename $f .npz); case $n in *.*) continue;; esac
  uv run python eval_turns.py run $n $V
done
