#!/bin/sh
# usage: run_llm_eval.sh MODEL LABEL EXCERPTS   (LLM server must be running on :8780; both context conditions)
M="$1"; L="$2"; X="$3"
for c in none context/terms-repo.txt; do
  uv run python eval_llm.py --model "$M" --label "$L" --context "$c" --excerpts "$X" 2>&1 | tr -s ' ' | tr '\n' ' '; echo
done
