#!/bin/sh
# CTC head (all excerpts + full meeting), Transformers/MPS cross-check on the excerpts, language histogram re-run. Log: scratch/rumble-runs2.log
run() { echo "=== $* | gpu jobs: $(pgrep -fl 'mlx_lm|llama-server|eval_llm' | wc -l)"; "$@" 2>&1 | grep -v -i warn | tail -1; }
run uv run python run_ctc.py --tag M-c30 --start 5100 --end 5280 --chunk 30
run uv run python run_ctc.py --tag full-c30 --chunk 30
run uv run python run_asr.py --backend torch --tag M-German-c30-torch --start 5100 --end 5280 --chunk 30 --language German
run uv run python run_asr.py --backend torch --tag D-German-c30-torch --start 630 --end 720 --chunk 30 --language German
run uv run python run_asr.py --tag M-auto-c30 --start 5100 --end 5280 --chunk 30 --language auto
run uv run python run_asr.py --tag M-auto-single --start 5100 --end 5280 --chunk 0 --language auto --max-tokens 2048
