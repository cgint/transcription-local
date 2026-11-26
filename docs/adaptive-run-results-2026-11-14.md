# Adaptive 5-minute grid run — results (2026-11-14)

Stats-only summary. No private audio text is stored in this file.
Full transcript (private, gitignored): `transcripts/test-ot-meeting-nemotron30b-bf16-speakers-adaptive-combined.md`
Process diagram: `docs/adaptive-runner.d2` / `docs/adaptive-runner.svg`

## Run

- **Date**: 2026-11-14, 12:06–13:22 CET (76 min wall)
- **Input**: the 91-minute meeting recording (private audio, gitignored), 87,956,139 samples (5497.26 s, 16 kHz mono)
- **Model**: Nemotron 3.5 Transcribe 30B-A4B BF16, local Apple M4 Max (MPS)
- **Driver**: `project/scratch/meeting-speakers-20261111/adaptive_run.py` (new)
- **Supervisor**: unchanged `supervisor.py` + `infer_part.py` (120 GiB RSS ceiling, single child at a time, RSS/swap/pressure/disk guards)
- **Resume**: pilot (0–300 s) adopted from prior EOS run; interval 2 (300–600 s) resumed from prior transcript (no re-inference)
- **Halt policy**: resource breach or preflight failure → HALT, persist state, exit 2, no retry

## Coverage

| | |
|---|---|
| Base intervals | 19 (18 × 300 s + 1 × 97.26 s) |
| Successful | **19 / 19 (100 %)** |
| Splits (superseded) | 0 — no loops, no non-EOS finishes at any depth |
| Unresolved gaps | **0 s** |
| Halted | 0 |
| Text count | 15,512 whitespace-separated words excluding speaker tags; metadata count 16,733 includes 1,221 speaker tags |

## Per-interval stats (all 19 intervals; pilot stats from adopted meta)

| words | min | median | max |
|---|---|---|---|
| | 287 | 912 | 1,133 |
| wpm | 152.4 | 182.4 | 226.6 |

- Pilot (0–300 s): 939 words, 187.8 wpm (adopted from prior run's meta).
- No low-density (< 40 metadata tokens/min) intervals occurred. These counts include speaker tags. The earlier part-1 density concern is not proof of omissions; smaller chunks produced more text, which also does not prove accuracy.
- 2048-token cap was never hit: all 19 intervals finished with EOS.
  **The split-cap is not yet needed** — it exists and is test-covered, but
  no evidence of a cap hit occurred.

## Resource envelope (unchanged supervisor)

- Peak child RSS: **101.0 GiB** (max over 17 supervised runs) — under the
  120 GiB ceiling
- Swap delta, memory-pressure, disk guards: all held (supervisor logged
  `reason: null` on every run)
- One inference child at a time; no parallelism

## Speaker-tag observation (chunk-local only — NOT a diarization claim)

- Tags are model-emitted, local to each chunk; combined transcript
  namespaces them (`spk:<chunk>:<n>`) so no cross-chunk identity is implied.
- Most 5-min intervals show **2 distinct tags**; a few show 3. Tag counts
  vary by interval (e.g. 34/34/5, 52/44/10). **No cross-chunk matching was
  performed or is implied** — this is not diarization, and no claim about
  how many speakers were in the meeting is made here.

## Seam classification (measured, from `seam_notes.json`)

- 18 interior seams × 2 endpoints = 36 seam observations, classified from
  PCM energy (quietest point in ±6 s window of the sample boundary,
  compared to local min):
  - **35 mid-energy** endpoint observations, 0 silence → the boundary
    energy at most 5-minute cuts is materially above the local minimum;
    this indicates boundary-word uncertainty, not proof that speech was
    active at the exact cut sample
  - 1 unmeasurable (pilot's end seam, adopted before seam measurement)
- No seams were nudged; the grid stays on exact 300 s boundaries. Word
  uncertainty at joins is documented in the combined transcript.

## Honest limitations

- **No human accuracy validation.** All content is unverified model output.
  WER/CER unknown; speaker counts unknown.
- **No word timestamps.** The model is untimed; only interval-level
  (input-sample) boundaries exist.
- **Seam uncertainty**: mid-energy endpoint observations indicate the
  boundary word may be split or mis-attributed at joins; energy alone
  does not prove speech was active at the exact cut sample.
- **Prior-run reuse**: interval 2 was resumed from a prior transcript
  (same model, same slice) — its stats come from that prior run, not this
  one. Pilot was adopted from its prior meta.
- **Word-count reconciliation**: `infer_part.py` sets `word_count = len(text.split())`, including standalone speaker tags. The 16,733 metadata count includes exactly 1,221 speaker markers; removing markers yields 15,512 whitespace-separated words. Metadata-based per-interval rates above are not spoken-word rates. Independent verification re-counted the actual transcript bodies.

## Artifacts

| Path | What |
|---|---|
| `transcripts/test-ot-...-speakers-adaptive-combined.md` | Combined transcript (private) |
| `transcripts/test-ot-...-speakers-adaptive-*.md` (×18) | Per-interval transcripts (private; +1 pilot) |
| `project/scratch/meeting-speakers-20261111/ledger.jsonl` | Append-only coverage ledger (stats) |
| `project/scratch/meeting-speakers-20261111/seam_notes.json` | Measured seam classifications |
| `project/scratch/meeting-speakers-20261111/logs/adaptive.run.log` | Driver log |
| `docs/adaptive-runner.d2` / `.svg` | Process diagram |

## Independent verification

Executed successfully in the existing isolated environment:

```bash
project/scratch/meeting-speakers-20261111/.venv/bin/python project/scratch/meeting-speakers-20261111/verify_delivery.py
project/scratch/meeting-speakers-20261111/.venv/bin/python -m pytest project/scratch/meeting-speakers-20261111 -q
```

The audit verifies 19 contiguous input ranges covering all 87,956,139 samples, EOS and no detected loops in each selected metadata file, and exact preservation of each transcript body with namespaced tags. It counts 15,512 words excluding 1,221 speaker markers. This does **not** establish speech completeness or speaker accuracy. The 115 harness tests pass; no `precommit.sh` exists in this repository.

## Code (new, all in `project/scratch/meeting-speakers-20261111/`)

- `adaptive_plan.py` — grid, split recursion, coverage accounting, stats
- `seam.py` — seam classification (silence / mid-energy / unmeasurable)
- `adaptive_run.py` — driver (BFS, adopt/resume, ledger, HALT)
- `combine_adaptive.py` — combined transcript exporter
- Tests: 115 passing (seam, plan, run, exporter); independent `verify_delivery.py` passes.
