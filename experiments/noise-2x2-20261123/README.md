# Noise 2x2 stress test (2026-11-23)

Offline 2x2 noise matrix: **Raw vs Inworld-isolated** x **Parakeet Ultra MLX vs
Fluid 8-bit**, on two meeting excerpts at Clean, +10 dB babble, +5 dB babble,
scored against the Gemini reference spans.

**Question.** Does the Inworld voice isolator (`inworld/voice-isolator`,
offline 64M checkpoint, 48 kHz, MPS/fp32) help speech-to-text under
competing-speech babble, or does it delete foreground words (Trelis failed
this by dropping 28.5 % of real meeting words)?

## Setup

- **Isolator:** `inworld-voice-isolation==1.0.0` (Apache-2.0, not gated),
  offline checkpoint `voice-isolator-v1` (`denoiser.safetensors`, pinned
  sha256 by the package), `device="mps"`, `precision="fp32"`. Runs natively on
  the Mac (no Docker, no emulation). Isolation RTF 0.13-0.28.
- **Excerpts (from `transcripts/mlx4-slices/full-16k.wav`, 16 kHz mono):**
  M = 85:00-88:00 (180 s, 440 Gemini ref words), D = 10:30-12:00 (90 s, 257).
- **Babble:** competing speech from earlier in the same meeting
  (0:00-8:00 region; per-excerpt window seeded `20261123`, first 5 s dropped),
  RMS-calibrated to exactly +10 / +5 dB SNR in foreground-active windows,
  peak-normalized to -1 dBFS. Deterministic: `make_babble.py` reproduces the
  clips byte-for-byte.
- **Decoders (pinned, separate processes):** Ultra MLX
  (`experiments/ultra-mlx-20261118/decode.py`, `selcukkubur/parakeet-ultra-mlx`,
  via `experiments/demo-20261118` env; 120 s chunks / 15 s overlap) and
  Fluid 8-bit (`experiments/fluid-mlx-20261122/decode.py`, official MLX loader,
  bits=8, via its own env).
- **Scoring:** `combine.norm_tokens` / `combine.wer_counts` (casefold,
  punctuation out, fillers dropped), WER against the Gemini span
  (`gemini_span.py` method; ref spans in the private dir). Reference is model
  output, not truth.

## Results

WER % against the Gemini span (S/D/I in `results.json`):

| cell | M clean | M +10 dB | M +5 dB | D clean | D +10 dB | D +5 dB |
|---|---|---|---|---|---|---|
| Raw -> Ultra | 30.9 | 51.1 | 65.7 | 33.9 | 62.3 | 75.5 |
| Raw -> Fluid 8-bit | 31.1 | 49.6 | 69.8 | 32.7 | 54.5 | 72.8 |
| Inworld -> Ultra | 31.4 | 44.1 | 64.6 | 34.2 | 49.8 | 67.7 |
| Inworld -> Fluid 8-bit | 32.7 | 47.3 | 64.6 | 33.9 | 47.1 | 63.8 |

Foreground deletion (D % of ref words missing), and Inworld's effect:

| cell | M clean | M +10 | M +5 | D clean | D +10 | D +5 |
|---|---|---|---|---|---|---|
| Raw -> Ultra | 6.4 | 11.6 | 15.9 | 10.5 | 15.6 | 13.6 |
| Inworld -> Ultra | 5.2 | 9.3 | 11.8 | 11.3 | 14.8 | 14.0 |

- Inworld keeps clean-speech retention essentially intact: 20 s clip, Ultra
  word count 52 -> 53, only 1 raw word dropped (1.9 %), WER isolated-vs-raw
  5.8 %. Far from Trelis's 28.5 % deletion, but meeting excerpts show a small
  real cost (e.g. M clean 5.2 % vs 6.4 % D, D clean 11.3 % vs 10.5 % — a few
  words each).
- **Babble +10 dB: Inworld helps.** WER down 7.0 pp (Ultra) / 2.3 pp (Fluid)
  on M, 12.5 / 7.4 pp on D; deletion down ~1-4 pp. It is attenuating the
  competing speech.
- **Babble +5 dB: Inworld barely helps** (Ultra 1.1 / 7.8 pp; Fluid 5.2 / 9.0
  pp) — the babble is close enough to the foreground that isolation removes
  some foreground too.
- Inworld -> Fluid 8-bit is the best noisy cell (M +5 dB 64.6, D +5 dB 63.8);
  the ASR choice matters more than the isolator at +5 dB.
- RTF (M4 Max): Ultra 0.004, Fluid 8-bit 0.008-0.011, Inworld isolator
  0.13-0.28 (MPS, fp32; first clip after model load is slower).

## Verdict (for the lanes question)

Inworld isolation is **not a clean win as ASR input**: it helps at +10 dB
SNR but costs foreground words at +5 dB and on clean meeting speech, and its
RMS output sits ~1 dB below the input (it does not restore level). Consistent
with the docs' "background signal, never ASR input" caveat — the useful mode
is the per-word attenuation signal (isolated vs raw dB per word), not feeding
the isolated audio to the ASR. One meeting, synthetic babble from the same
recording (similar voice register as the foreground), 2 excerpts -> indication,
not a measurement.

## Files

- `make_babble.py` — deterministic clip builder (seed 20261123).
- `run_isolator.py` — isolator batch (MPS), timing -> private `isolator.json`.
- `run_matrix.sh EX COND` — one cell through both pinned decoders.
- `run_smoke.sh` — 20 s clean-speech retention decodes.
- `smoke.py` / `score.py` — scorers (combine normalisation/WER).
- `results.json` — all 24 cells + smoke + isolator timing (numeric only).
- Private outputs (gitignored, `transcripts/noise-2x2/`): clips, isolator
  outputs, decode JSONs, ref spans.

Not committed yet (per task rules).
