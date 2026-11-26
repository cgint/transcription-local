# ISA — local speaker-attributed meeting transcription (goal 2)

Scope of this ISA: the two-stream diarization design (revised 2026-11-14).
Goal 1 (local STT alternative) is satisfied operationally by Parakeet Ultra in
Hex (user-confirmed live use); this ISA does not re-scope it.
Status: **proposed** — research/planning only, no implementation approved.

## Ideal state

After a local meeting ends, a fully local pipeline on the M4 Max turns the
recording into **one speaker-attributed transcript**: every utterance carries
a speaker label that is consistent across the whole meeting, and the text
quality is at least that of the trusted full-recording Parakeet run.
Live bare text during the meeting comes from the existing Hex/Parakeet
stream. In a second phase, best-effort live speaker labels follow the
discussion in near-real-time; they are explicitly tentative until the
offline transcript exists.

## Constraints

- C1 Fully local, offline: no audio or transcript goes to a third party. Hardware the user controls (the Mac, the user's own VPS) counts as local (user, 2026-11-16).
- C2 macOS / Apple M4 Max 128 GB; isolated uv-managed Python environments only.
- C3 Private audio and transcripts stay gitignored; no secrets in artifacts.
- C4 Shared hosts (dgx-hosts/rtx-host) only with agreed scope.
- C5 Resource ceiling: pipeline runs stay under the agreed supervisor limits
  (pattern: 120 GiB child-tree RSS ceiling, single child at a time).
- C6 Existing private transcripts and 30B run artifacts are never overwritten.

## Ideal state criteria

| ID | Criterion (atomic) | Falsifying evidence |
|---|---|---|
| ISC-01 | The diarization model (`nvidia/Nemotron-3-Diarization`) can infer on MPS: a 1-min multi-speaker clip yields a non-empty, plausible turn list locally, offline | Model fails to load/infer on MPS (e.g. CUDA-only path), or emits no turns — STOP signal; re-plan (different model or DGX host, per C4) |
| ISC-02 | Diarization of the full 91-min recording covers all speech: no contiguous ≥5 s interval with audible speech lies outside every turn | Union of turns (vs. audio energy / alignment) leaves such a gap |
| ISC-03 | Labels are globally consistent: the same person keeps one label across the whole recording (and different people get different labels) | Human spot-check finds the same person under two labels, or two people under one, in the offline transcript |
| ISC-04 | Speaker count matches reality (the meeting has 3 speakers; more only if the recording actually contains more) | Human spot-check: label count ≠ actual speaking people |
| ISC-05 | Every word in the final transcript sits inside exactly one speaker-labeled interval (no unattributed, no double-attributed words) | Mechanical check over the final artifact finds a word outside all intervals or under two labels |
| ISC-06 | Alignment did not corrupt text: no clipped or hallucinated words at speaker-run boundaries; word-level content stays within Parakeet full-run quality | Human sample of 10 random boundaries shows a clipped/garbled seam word; or word-diff vs. the full Parakeet transcript shows systematic divergence beyond normal inter-model variance |
| ISC-07 | Final transcript is human-accepted as usable (quality bar is the user's, set per open decision O1) | User rejects the artifact after spot-check |
| ISC-08 | (Phase 2, deferred) During a meeting, live speaker tags follow the discussion with bounded latency and are marked tentative | Tag for a visible turn is absent or arrives after the offline transcript would already be possible; or tags are presented without the tentative marker |

## Forbidden outcomes (anti-criteria)

- F1 Audio or transcript content uploaded to any cloud service.
- F2 A speaker-identity claim presented without the human spot-check of ISC-03/04.
- F3 Overwriting or mutating existing private transcripts or 30B artifacts (C6).
- F4 Accessing or disrupting the shared DGX/RTX hosts without agreed scope (C4).
- F5 Slicing audio into raw per-turn fragments and re-transcribing without first passing the boundary test of ISC-06 on a small clip.

## Open user decisions

- O1 **Quality bar**: what human spot-check depth counts as "usable" (ISC-07)?
- O2 **Phase 2 in scope?**: is best-effort NRT live tagging part of the ideal state, or is after-the-fact attribution sufficient?
- O3 **Fallback host**: if ISC-01 fails on MPS, is running offline diarization on a shared DGX Spark acceptable?
- O4 **Alignment method**: speaker-run re-transcription vs. forced alignment of the full Parakeet transcript — decide after the small-clip test (ISC-06 gate).

## Verification mapping

| ISC | Probe / instrument (to be built during Phase 1) |
|---|---|
| ISC-01 | One-shot MPS inference on a 1-min multi-speaker test clip; output inspected |
| ISC-02 | Turn-union vs. PCM energy over the recording (extend existing seam/energy tooling in `project/scratch/meeting-speakers-20261111/`) |
| ISC-03 / ISC-04 / ISC-07 | Named human spot-check sessions (manual), recorded as attestations with timestamp |
| ISC-05 | Mechanical audit script over the final artifact (pattern: `verify_delivery.py`) |
| ISC-06 | Random boundary sample + word-diff vs. full Parakeet transcript (extend `agent/scratch/compare-adaptive-20261114.py` method) |
| ISC-08 | Phase-2 design probe; not designed until Phase 1 criteria hold |

## Notes

- Phase order is load-bearing: offline (ISC-01…07) before NRT (ISC-08) —
  NRT work starts only after the offline path is verified.
- User direction (2026-11-16, not yet reflected in the criteria above):
  speaker tags come from MLX 4-bit 30B, transferred to Parakeet words by
  text alignment (no timestamps). Real-time use is a key target: Parakeet
  gives fast, reliable live text (German/English auto-detected); speaker
  labels follow as best-effort, lagging. In pure post-processing the
  combination may be unnecessary (30B text + tags alone may suffice).
  Tested 2026-11-16 (`docs/combine-experiment.md`): combining is better on
  words (WER −4 pp vs 30B MLX alone); algorithmic ALIGN preferred over LLM.
  Experiment C (2026-11-16): Nemotron-3-Diarization runs on MPS (ISC-01 met:
  91 min in 39 s, 1.4 GiB); user check 12/12 clips correct, 3 speakers
  (evidence for ISC-03/04 on one meeting). See `docs/combine-experiment.md`.
- Update (user, 2026-11-18): use only with consenting participants, so audio may be kept. The following no-audio note is an option only.
- User direction (2026-11-18): the target setting may forbid persisting audio (Austrian law, user's reading). If so, the offline criteria (ISC-02…07) only apply where audio may be kept (consent). Otherwise quality after the meeting comes from text-only post-processing (LLM overlays with provenance), not from re-decoding.
- Candidate simplification under evaluation: Multitalker Parakeet Streaming
  0.6B (consumes external diarization output) for the Phase 2 leg.
- Sources: `PROJECT_OVERVIEW.md` (strategy loop), `docs/local-speech-models.md`
  (model facts), `docs/quality-comparison.md` (agreement baseline).
