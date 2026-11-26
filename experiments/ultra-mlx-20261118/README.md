# Parakeet Ultra in MLX (2026-11-18)

**Result:** community MLX ports of Parakeet Ultra load with the *same* mlx-audio Parakeet loader as v3 (pinned env, mlx-audio @ 92decb7). They give token timestamps and reach Hex-Ultra accuracy on the 91-min meeting.

| Full meeting vs Gemini (13,066 ref words) | WER | vs Hex Ultra | vs Parakeet v3 | 91 min decode |
|---|---|---|---|---|
| `selcukkubur/parakeet-ultra-mlx` | 27.40 % | −0.01 pp, CI95 [−0.5, +0.5] | −1.09 pp, CI95 [−2.6, +0.6] | 24 s |
| `beshkenadze/parakeet-ultra-mlx-fp16` | 27.36 % | −0.05 pp, CI95 [−0.6, +0.5] | −1.13 pp, CI95 [−2.6, +0.4] | 36 s |
| Parakeet Ultra (Hex transcript) | 27.4 % | — | — | — |
| Parakeet v3 (full-file tokens) | 28.5 % | — | — | — |

- Same as Hex Ultra (CI around 0). Better than v3 by about 1.1 pp on this meeting, but the CI includes 0, so that is not proven on one meeting. Vendor benchmarks also favour Ultra (FLEURS 25 languages 9.55 % vs 11.62 %).
- Same chunking as the v3 baseline (120 s / 15 s overlap); scoring method as `experiments/rumble-20261118` (50-block paired bootstrap).
- Third-party conversions (safetensors, no code); upstream `moondream/parakeet-ultra`, CC-BY-4.0.

```sh
uv run --project experiments/demo-20261118 python experiments/ultra-mlx-20261118/decode.py selcukkubur/parakeet-ultra-mlx transcripts/mlx4-slices/full-16k.wav transcripts/test-ot-ultra-mlx-selcukkubur-full.json
uv run --project experiments/rumble-20261118 python experiments/ultra-mlx-20261118/score.py transcripts/test-ot-ultra-mlx-selcukkubur-full.json
```
Outputs are private (`transcripts/test-ot-ultra-mlx-*`).
