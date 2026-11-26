# Rumble-2-Flash (Reson8) — local test, 2026-11-18

Question: is [Reson8/Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash) (0.5B, Apache-2.0, Qwen3-ASR architecture)
a better text source than Parakeet for our German/English (Austrian) meetings? Results and verdict: `docs/local-speech-models.md` §1.7
(numbers: `results.json`, statistics only). **Short answer: ties Parakeet v3 (+0.3…0.55 pp, CI includes 0), is 1.4–1.6 pp worse than Parakeet Ultra (CI excludes 0) → not adopted.**

Private data stays in `transcripts/test-ot-rumble-*` (gitignored): per-chunk hypotheses, CTC/aligner words, `…-examples.md`.
Model weights in `models/rumble-2-flash` (HF snapshot) and `models/rumble-2-flash-mlx` (remapped) — gitignored. **Removed 2026-11-18** after the decision not to adopt; rerun the download/convert commands below to reproduce.

## Environment (isolated, uv)

`pyproject.toml`: pinned `mlx==0.32.4` + `mlx-audio` @ `92decb75…` (as `experiments/live-20261116`), `torch` 2.15, `transformers` 5.23.
`uv sync` from this directory. Nothing is installed globally. vLLM was not tried.

## Runtimes

| Runtime | Result |
|---|---|
| (a) pinned mlx-audio, HF weights as-is | `load_model` succeeds **silently** but **0 / 457 weight keys match** (HF v5 names `model.audio_tower…`, `model.language_model…`, `model.multi_modal_projector…` vs `audio_tower…`, `model…`, `audio_tower.proj1/2`) → random weights, garbage output (`a_native.py`). |
| (a') mlx-audio + `convert_mlx.py` key remap | **Works**: 457 / 457 keys, sane German output. Prompt token ids identical to the HF chat template for all option combos (`parity.py`); EOS ids 99562/99564 resolved from the tokenizer. |
| (b) Transformers 5.23 + torch on MPS (bf16, `AutoModelForMultimodalLM`) | **Works out of the box**; word-level difference to (a') 0–7 % on three 30 s chunks, WER on both excerpts within 0.5 pp. |

## Reproduce

```bash
cd experiments/rumble-20261118
uv sync
uv run python -c "from huggingface_hub import snapshot_download as s; s('Reson8/Rumble-2-Flash', local_dir='../../models/rumble-2-flash')"
uv run python convert_mlx.py ../../models/rumble-2-flash ../../models/rumble-2-flash-mlx
uv run python a_native.py ../../models/rumble-2-flash ../../transcripts/mlx4-slices/full-16k.wav 630      # shows 0/457 matched
uv run python parity.py ../../models/rumble-2-flash ../../models/rumble-2-flash-mlx                        # prompt ids == HF template
uv run python run_v3.py                       # Parakeet v3 on the two excerpts (baseline in this env)
./run_all.sh                                  # excerpt matrix + full meeting (MLX), ~10 min; log in scratch/
./run_batch2.sh                               # CTC head, Transformers/MPS cross-check
uv run python run_asr.py --tag full-German-c30-filler --chunk 30 --language German --filler
uv run python run_align.py full-German-c30    # forced aligner on Rumble's text (downloads Qwen3-ForcedAligner-0.6B-8bit)
uv run python collect_results.py              # -> results.json
uv run python examples.py full-auto-c30 v3      # PRIVATE examples -> transcripts/test-ot-rumble-examples-v3.md (or `ultra`)
uv run pytest -q
```

## Method (comparable to earlier numbers)

- Audio `transcripts/mlx4-slices/full-16k.wav` (16 kHz mono, 91.6 min). Reference = Gemini transcript (`GEMINI_REF`, model output, not human truth).
- Normalisation, `wer_counts`, block bootstrap: `experiments/combine-20261116/combine.py` (fillers dropped from hypothesis and reference).
- Excerpt reference spans M = 85:00–88:00 (440 words), D = 10:30–12:00 (257 words): `experiments/live-20261116/gemini_span.py`
  (span derived via alignment to the full-file Parakeet v3 timeline → **slightly favours v3**).
- Chunking: ~30 s windows, cut at the quietest 100 ms within ±2 s of each boundary (`rumble.split_chunks`); `--chunk 0` = single pass.
- Baselines: **Parakeet v3** = full-file token timeline `test-ot-combine-spkref-parakeetv3-tokens.json` (full meeting and excerpt windows);
  **Parakeet Ultra** = Hex transcript `P_PATH` of `run_b1.py` (NOT v3 — an earlier version of this README mislabelled it);
  v3 on the excerpt as a standalone clip (mlx-audio, 120 s chunks / 15 s overlap — as `demo-20261118/analyse.py`; equals the `demo.json` words on D).
- **Baseline noise:** on M the same v3 model scores 29.6 / 30.7 / 31.8 / 33.0 / 36.6 % depending on chunking or cut. The documented
  "offline v3 35.4 %" was not reproduced exactly. Excerpt differences of a few pp are therefore noise; the full meeting (13,066 ref words) decides.

## Files

`rumble.py` runners (MLX / Torch) + chunking · `run_asr.py` · `run_ctc.py` (CTC head, uses Reson8's `ctc_head.py` from the model dir, read before use)
· `run_align.py` (forced aligner) · `score*.py`, `collect_results.py`, `examples.py` · `test_rumble.py`.
