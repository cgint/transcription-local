# MLX 4-bit EA Long-Meeting Speaker-Attribution Test

Date: 2026-11-14
Machine: local Apple M4 Max (16-core, **128 GiB** unified memory — `sysctl hw.memsize` = 137,438,953,472 bytes)
Project: `project/scratch/mlx4-meeting-20261114`
Test audio: `sample-meeting.m4a` (SHA-256 `e27c0c35b2df259785333d2b204465432f1326f6230195529fc0c098bd689f81`, 87,956,139 samples @ 16 kHz = 91.62 min)

## Executive summary

**The MLX 4-bit test completed: 30.5 minutes reached EOS in one request; 91 minutes looped.** Shorter requests plus recovery cover the full input timeline. [Experimental transcript](../transcripts/test-ot-mlx4-meeting-combined-validated-91m.md); [selected interval manifest](../transcripts/test-ot-mlx4-meeting-coverage-manifest.json). “Validated” means artifact integrity, not transcription or speaker accuracy. A subsequent [speaker cross-check](mlx4-speaker-crosscheck.md) quantifies model-to-model agreement and its limitations.

- **Model**: `nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit` rev `c47153ca2ce4024d43e216b81e6db4f67b886545` (EA checkpoint — evaluation license, not a general-release model).
- **Runtime**: `mlx-audio` @ git `92decb7577878ef8e9274c1a7e33084760be03aa`, MLX 0.32.4, uv-isolated environment. **Device: `Device(gpu, 0)` (Metal)** — verified via `mx.metal.is_available() == True` and `mx.default_device()`.
- **Coverage**: Full 91-min meeting covered by a 5-min M4A grid (19 intervals) + PCM sample-accurate recovery of failed intervals. The 4575.0–4612.5 s segment required `repetition_penalty=1.1` to reach EOS (loops without penalty at all granularities). **No coverage gap remains.**
- **30.5-min contiguous test**: EOS observed, 5,026 words (whitespace-split, includes speaker tags), 7,629 generated tokens, 132.4 s wall-clock (includes encoding + prefill + decode), 18.58 GiB peak RSS, 21.24 GiB MLX peak. Speaker-tag consistency across the 30.5 min is **unverified** (EOS reached, but no cross-check against a reference).
- **Full 91-min single call**: loop detected at word 2,569; **3,933 non-EOS tokens observed** by the wrapper before the stream was interrupted. The model's internal `n_generated_tokens` counter reads 0 because the stream was interrupted before the counter could be read — this is a missing-counter artifact, not "0 tokens generated."
- **Memory**: Peak RSS 18.3–19.2 GiB (4-bit model, Metal device). Supervisor: 120 GiB RSS ceiling (guardrail, not hardware size), never breached.
- **License**: EA evaluation checkpoint. The checkpoint's license terms were **not independently verified** in this test; see `provenance.md` for what was recorded.

## Grid test (M4A-decoded 5-min intervals)

19 intervals × 5 min (last = 1.6 min), `max_tokens=8192`. Code version: `infer_mlx4.py` with EOS wrapper + live trigram loop detection; `context_guard` was added mid-run (absent in early intervals, present in later ones).

| Interval | Status | Words* | Gen (s)** | Peak RSS (GiB) |
|---|---|---|---|---|
| 0–300 s | success (EOS) | 926 | 12.7 | 18.29 |
| 300–600 s | success (EOS) | 961 | 14.0 | 18.31 |
| 600–900 s | success (EOS) | 917 | 14.5 | 18.29 |
| 900–1200 s | success (EOS) | 1,019 | 16.2 | 18.29 |
| 1200–1500 s | success (EOS) | 943 | 16.8 | 18.30 |
| 1500–1800 s | success (EOS) | 837 | 17.5 | 18.29 |
| 1800–2100 s | **LOOP** (trigram 0.39) | 395 | 23.8 | 18.31 |
| 2100–2400 s | success (EOS) | 826 | 75.5 | 18.29 |
| 2400–2700 s | success (EOS) | 923 | 33.9 | 18.31 |
| 2700–3000 s | success (EOS) | 761 | 24.1 | 18.29 |
| 3000–3300 s | success (EOS) | 873 | 23.7 | 18.31 |
| 3300–3600 s | success (EOS) | 822 | 21.6 | 18.29 |
| 3600–3900 s | success (EOS) | 747 | 20.0 | 18.29 |
| 3900–4200 s | **TRUNCATED** (8,192-token cap) | 183 | 107.6 | 18.31 |
| 4200–4500 s | success (EOS) | 786 | 21.1 | 18.31 |
| 4500–4800 s | **LOOP** (8-gram ×225) | 525 | 14.1 | 18.29 |
| 4800–5100 s | success (EOS) | 948 | 25.0 | 18.29 |
| 5100–5400 s | success (EOS) | 889 | 22.9 | 18.31 |
| 5400–5497 s | success (EOS) | 265 | 6.7 | 18.26 |

\* Words = `len(text.split())` — **includes `<spk:N>` speaker tags** as tokens. Not a count of spoken words.
\*\* Gen (s) = wall-clock time from just before `model.generate()` to stream completion. **Includes audio encoding, prefill, and all decode steps** — not a pure decode throughput.

**16/19 success.** All 16 EOS intervals have `count_cross_check.agrees == true` (model count == wrapper-observed non-EOS count). The 3 non-success intervals have `agrees == false` with model count = 0 (stream interrupted before the model's counter could be read; the wrapper's observed count is the authoritative value).

**Code-version note**: `context_guard` is absent in intervals 0–12 (added mid-run), present in intervals 13–18. The early intervals' lack of context guard does not invalidate their EOS results — the guard is a preflight/actual safety check, not part of the generation.

## Recovery (PCM sample-accurate sub-slices)

Failed grid intervals selected **from `ledger.jsonl` metadata** (not hardcoded). Sub-slices carved from the BF16 canonical PCM (`full_16k.wav`, 87,956,139 samples, verified match). All runs use `max_tokens=8192`.

### 1800–2100 s (grid loop) → 150 s × 2: both success

| Sub-slice | Words | Gen (s) |
|---|---|---|
| 1800–1950 s | 401 | 9.5 |
| 1950–2100 s | 376 | 7.9 |

### 3900–4200 s (grid cap hit) → 150 s × 2: both success

| Sub-slice | Words | Gen (s) |
|---|---|---|
| 3900–4050 s | 442 | 8.8 |
| 4050–4200 s | 443 | 8.3 |

### 4500–4800 s (grid loop) → progressive granularity + repetition penalty

| Sub-slice | Granularity | rp | Status | Words | Gen (s) |
|---|---|---|---|---|---|
| 4500–4650 s | 150 s | — | **LOOP** | 513 | 6.8 |
| 4650–4800 s | 150 s | — | **LOOP** | 513 | 7.2 |
| 4500–4575 s | 75 s | — | success (EOS) | 236 | 3.4 |
| 4575–4650 s | 75 s | — | **LOOP** | 277 | 3.5 |
| 4650–4725 s | 75 s | — | success (EOS) | 213 | 3.2 |
| 4725–4800 s | 75 s | — | success (EOS) | 162 | 2.8 |
| 4575–4612.5 s | 37.5 s | — | **LOOP** | 284 | 3.4 |
| 4612.5–4650 s | 37.5 s | — | success (EOS) | 93 | 1.6 |
| **4575–4612.5 s** | **37.5 s** | **1.1** | **success (EOS)** | **122** | **1.9** |
| 4575–4612.5 s | 37.5 s | 1.2 | success (EOS) | 113 | 1.7 |

**The 4575.0–4612.5 s segment loops without repetition penalty** (at 150 s, 75 s, and 37.5 s). With native `repetition_penalty=1.1` (context size 64), the model reaches EOS with 122 words and no detected loop. Word density (3.25 words/s) is consistent with neighboring windows (2.5–3.15 words/s). The original loop produced 284 "words" (7.6 words/s) — repetition inflation.

**Coverage**: With `repetition_penalty=1.1`, the full 4500–4800 s interval is covered (4500–4575, 4575–4612.5, 4612.5–4650, 4650–4800). **No coverage gap remains.** The rp=1.1 output is a different transcription from the no-penalty runs (different token choices due to the penalty); it is not claimed to be identical to what a no-loop run would have produced.

**Incident note (mislabeled runs, preserved)**: The original `targeted_mlx4.py` (first version) hardcoded `(4200.0, 4500.0, "a72000000-b76800000")` — the wrong time range for that label. Two runs were executed with labels claiming to cover the 4500–4800 s interval but whose metadata `start_s`/`end_s` show 4200–4350 s and 4350–4500 s. Those runs are **preserved as-is** (not rewritten); their labels are misleading. The corrected runs (this section) use the actual time range in the label. The 4200–4500 s region is *also* a successful grid interval (interval 4200–4500 s succeeded with EOS in the grid), so those two extra runs are redundant coverage of an already-covered region.

## 30.5-min contiguous test (BF16 part-2 region)

Single inference call on the 1832.4195625–3664.839125 s region (30.54 min), `max_tokens=16384`.

| Metric | Value |
|---|---|
| Words (whitespace-split, includes tags) | 5,026 |
| Generated tokens (model + wrapper agree) | 7,629 |
| Finish | EOS (token 11, `count_cross_check.agrees == true`) |
| Wall-clock (encoding + prefill + decode) | 132.4 s |
| Peak RSS | 18.58 GiB |
| MLX peak memory | 21.24 GiB |
| Speaker tags (model-emitted, chunk-local) | `spk:0` (69), `spk:1` (43), `spk:2` (90) |
| Context | actual prompt 22,974 tokens; total 39,358 < 262,144 |

**EOS was observed. Speaker-tag correctness across the 30.5 min is unverified** — no human-labelled reference exists to check whether the same real speaker is consistently tagged. A later [model-to-model cross-check](mlx4-speaker-crosscheck.md) compares this run with selected shorter leaves; it does not establish accuracy. The model emitted 3 distinct tags, but whether those 3 tags correspond to 3 real speakers (or are an artifact) is not established by this test.

## Full 91-min single call

Single inference call on the entire 87,956,139-sample recording, `max_tokens=16384`.

| Metric | Value |
|---|---|
| Words (whitespace-split, includes tags) | 2,569 (at loop stop) |
| **Observed non-EOS tokens (wrapper)** | **3,933** |
| Model `n_generated_tokens` | 0 (missing-counter artifact: stream interrupted by loop detector before the model's internal counter was read) |
| Finish | **LOOP** (trigram 0.38, 8-gram ×225) |
| Wall-clock (encoding + prefill + decode, until loop stop) | 226.9 s |
| Peak RSS | 19.23 GiB |
| MLX peak memory | 24.56 GiB |
| Speaker tags (model-emitted, chunk-local) | `spk:0` (38), `spk:1` (11), `spk:3` (33) |
| Context | actual prompt 68,784 tokens; total 85,168 < 262,144 |
| `count_cross_check.agrees` | false (model count 0 ≠ observed 3,933 — expected for stream interruption) |

The model produced coherent output for a portion of the recording, then entered a degenerate repetition loop that the live trigram detector caught. **3,933 tokens were observed before the stop.** The 91-min recording was NOT completed in a single call.

A 32,768-token retry is **not justified**: the failure was a genuine loop (repetitive text), not a cap hit. The context guard confirms the prompt (68,784) + max_tokens (16,384) = 85,168, well under the 262,144 limit — the model produced repetitive output (loop), not a context-length exhaustion. The root cause (model quality vs. runtime numerics) is not determined by this test.

## Memory and performance

- **4-bit model peak RSS**: 18.3–19.2 GiB (Metal device `Device(gpu, 0)`).
- **MLX peak memory**: 21.2 GiB (30-min), 24.6 GiB (91-min attempt). This is the MLX allocator's view (weights + KV cache), higher than RSS.
- **Wall-clock includes**: audio encoding (WAV → mel features → audio tokens), prefill (prompt processing), and all decode steps. It is **not** a pure decode throughput. For the 30-min run: 7,629 tokens in 132.4 s wall-clock ≈ 57.6 tokens/s wall-clock (including encoding + prefill overhead).
- **Supervisor**: 120 GiB RSS ceiling (guardrail), 20 GiB swap limit, disk/pressure guards. No breaches. System memory free percentage stayed 78–93% throughout.

## Honest limitations

1. **EA evaluation checkpoint**: The model is an EA (evaluation access) checkpoint. Its license terms were recorded in `provenance.md` but **not independently verified** against a legal source. Do not assume it is free for any particular use.
2. **No cross-chunk speaker identity**: Speaker tags are local to each chunk/inference call. The 91-min grid has 19 separate tag spaces. No cross-chunk identity matching was performed.
3. **No completeness claim for the 91-min single call**: It looped at word 2,569 (3,933 observed tokens). The meeting was NOT fully transcribed in one call.
4. **Repetition penalty tested for one segment**: 4575.0–4612.5 s looped in the tested unpenalized requests; `repetition_penalty=1.1` produced EOS without detected repetition. The penalty can also suppress legitimate repetitions or alter attribution; this is not proof of accuracy. The rp=1.1 transcription differs from what a no-penalty no-loop run would produce (different token choices). The evidence proves the *output* loops without penalty; the root cause (model quality vs. runtime numerics) is not determined by this test.
5. **Speaker-attribution quality unverified**: The model emits `<spk:N>` tags, but the mapping to real speaker identities is not verified. The number of distinct tags observed (2–3) does not confirm the number of real speakers in the recording.
6. **Word count includes tags**: `word_count = len(text.split())` counts `<spk:N>` as words. Spoken-word count would be lower.
7. **M4A vs PCM decode paths**: The grid used M4A-decoded slices (libav resample); the recovery and 30/91-min tests used the BF16 canonical PCM (sample-accurate). The two decode paths may differ slightly at boundaries.
8. **`context_guard` absent in early grid intervals**: Added mid-run. Does not invalidate EOS results (guard is a safety check, not part of generation).
9. **Model `n_generated_tokens` = 0 on interrupted streams**: When the loop detector stops the stream, the model's internal counter is not read. The wrapper's `observed_n_non_eos` is the authoritative count.

## Fresh smoke test (20 s, validated)

Label: `test-ot-mlx4-meeting-smoke20s-v2`
- 63 words (includes tags), 82 generated tokens, EOS, `agrees: true`
- `context_guard.actual_ok: true` (actual prompt 318 + 8192 = 8510 < 262144)
- Device: `Device(gpu, 0)`, gen_s: 1.0 s
- This run uses the current code (with context guard and corrected cross-check). The old smoke (`test-ot-mlx4-meeting-smoke-20s`) has `agrees: false` (82==82 but old code compared against `n_yielded` instead of `n_non_eos`) and `context_guard: {}` — preserved as an artifact of the earlier code version.

## Provenance

See `provenance.md` in this project for:
- HF model revision and SHA256 manifest verification.
- `mlx-audio` git revision and `MLX` version.
- Input audio SHA-256.
- Environment lock (`uv.lock`).
- License statement (EA evaluation checkpoint — terms not independently verified).
- Supervisor guard configuration.

## Files

- `drive_mlx4.py` — grid driver (19 × 5-min intervals).
- `infer_mlx4.py` — inference child (EOS tracking, loop detection, context guard, memory counters, repetition_penalty, WAV path+hash in metadata, `n_generated_tokens=null` on interrupted streams).
- `finish_detect.py` — EOS observation wrapper.
- `supervisor.py` — fail-closed resource monitor.
- `targeted_mlx4.py` — recovery (metadata-driven interval selection from `ledger.jsonl`) + 30-min + 91-min targeted driver (no-clobber: skips on success/completed/loop/truncated).
- `paths.py` — path configuration.
- `test_finish_detect.py`, `test_harness.py`, `test_rep_monitor.py`, `test_context_guard.py` — 42 model-free tests (all pass).
- `test_exporter.py` — 37 model-free tests for the exporter (all pass).
- **Scoped test command**: `uv run --project . python -m pytest test_exporter.py test_context_guard.py test_finish_detect.py test_harness.py test_rep_monitor.py -q -p no:cacheprovider` (79 tests). Full `pytest` collection pulls upstream `mlx-audio` TTS/realtime deps (fastapi/uvicorn/requests) that are not installed; do NOT install extras.
- `ledger.jsonl` — grid results (19 entries).
- `ledger-targeted.jsonl` — recovery + 30-min + 91-min + experiment results.
- `provenance.md` — license, model revision, input hash, environment.
- `mlx4-meeting-d2.d2` / `mlx4-meeting-d2.svg` — process diagram (in scratch project; copy in `docs/`).
- `transcripts/test-ot-mlx4-meeting-pcm-exp-rp1p1-*` — repetition_penalty=1.1 experiment on 4575–4612.5 s.
- `transcripts/test-ot-mlx4-meeting-pcm-exp-rp1p2-*` — repetition_penalty=1.2 experiment on 4575–4612.5 s.
- `exporter.py` — repeatable combined-transcript exporter (model-free validation, namespaced tags, tail-clip audit). 25 tests in `test_exporter.py`.
- `coverage-manifest.json` — 19 intervals, 25 leaves (16 grid + 9 recovery), 0 gaps.
- `transcripts/test-ot-mlx4-meeting-combined-validated-91m.md` — validated combined transcript (25 leaves, 15,041 words excl. tags, namespaced `<spk:{leaf}:N>`, 0 raw tags, tail-clip documented).
- `transcripts/test-ot-mlx4-meeting-coverage-manifest.json` — stats-only coverage manifest copy.
- `transcripts/test-ot-mlx4-meeting-combined-91m.md` — version 1 (unvalidated, raw `<spk:N>` tags, 15,931 words incl. tags; preserved, NOT modified).
