# Fluid Speech Pro in MLX (2026-11-22)

**Result:** the official Fluid Speech Pro MLX 8-bit weights (snapshot `aeb1d4e`, loaded via the repo's own strict `fluid_speech_mlx.load(bits=8, clean_mode=False)`) **tie Parakeet Ultra** on the 91.6-min meeting — a statistical tie, not an improvement. **Not adopted.**

Fluid Speech Pro (FluidVoice) is a 0.63B FastConformer-TDT built on Parakeet TDT v3 and Moondream Parakeet Ultra; 25 European languages incl. German; CC-BY-4.0. The extra Conformer block between subsampling and the first Conformer layer is present in the official MLX export (it is omitted by Transformers/GGUF exports — do not benchmark an incomplete export as Fluid Speech Pro).

| Full meeting vs Gemini (13,066 ref words) | WER | S / D / I | vs Ultra MLX (paired 50-block) | vs v3 |
|---|---|---|---|---|
| Fluid Speech Pro MLX 8-bit (official) | 27.17 % | 1,668 / 739 / 1,143 | Δ **−0.23 pp**, 95% CI [−0.70, +0.24] (25/20/5) — **tie** | −1.32 pp, CI [−2.85, +0.27] |
| Ultra MLX `selcukkubur/parakeet-ultra-mlx` | 27.40 % | 1,684 / 701 / 1,195 | — | — |
| Ultra (Hex transcript) | 27.41 % | 1,690 / 716 / 1,175 | — | — |
| Parakeet v3 (full-file tokens) | 28.49 % | 1,705 / 1,031 / 986 | — | — |

- Same as Ultra (CI around 0). Per-ref-word Ultra is 22 ahead (254 Ultra-only vs 232 Fluid-only right); Fluid's edge is insertions only (−52) with +38 more deletions and 52 vs 43 deletion runs ≥3 words.
- Dialect preserved (normalized `eh` 31 vs 32, `halt` 30 vs 32, `gell` 4 vs 4 vs Ultra MLX). Word-start timestamps equivalent (12,529 matched words: median 0 ms, p95 80 ms, mean −3.2 ms, 99.60 % within 200 ms); seams equivalent (26 vs 23 gaps >2 s; 6 vs 8 adjacent dups).
- 20-s determinism passed (same text + tokens, monotonic timestamps in 0–20.5 s).
- Speed/memory: load 0.56 s, decode 43.05 s (RTF 0.0078, **1.79× slower** than Ultra MLX's 24.1 s), peak RSS 1,645 MB, MLX peak 3,169 MB.
- Live server uses offline 10-s windows (not `transcribe_stream`), so offline-only does not strictly rule out live; but Fluid requires `parakeet-mlx` + the vendored `fluid_speech_mlx.py` (no Hex GGUF / `mlx-audio` drop-in).
- The pre-registered blind-listening tie-breaker was **eligible** (upper CI +0.24 ≤ +0.30 pp) and **deliberately skipped** as a cost/benefit stop: a ≤0.7 pp tie does not justify a second runtime. Noise remains untested locally. Revisit only for a real noisy-speech need or a drop-in export with the extra block.

**Repo & loader:** `FluidVoice-Labs/fluid-speech-pro-mlx`, snapshot `aeb1d4e43487586b15d86c0a1dd4511e1cf6b7a0`; official `load` (no custom model class, no `strict=False`).

**Commands** (isolated uv env, `experiments/fluid-mlx-20261122/`):

```sh
# Stage 1 — 20-s determinism (two runs of the shared 20-s clip, whole-file, 8-bit)
uv run decode.py -i transcripts/test-ot-meeting-20s.wav -o transcripts/test-ot-fluid-20s-run1.json
uv run decode.py -i transcripts/test-ot-meeting-20s.wav -o transcripts/test-ot-fluid-20s-run2.json

# Stage 2 — full 91.6-min meeting, 120-s / 15-s-overlap chunks, 8-bit
uv run decode.py -i transcripts/mlx4-slices/full-16k.wav -o transcripts/test-ot-fluid-mlx-8bit-full.json --chunk 120.0 --overlap 15.0

# Diagnostics → results.json (numeric/aggregate only, zero transcript words)
uv run analyze.py
```

Outputs are private (`transcripts/test-ot-fluid-mlx-*`). Scoring method and reference as §1.7 / `experiments/rumble-20261118` (50-block paired bootstrap, seed 20261116).
