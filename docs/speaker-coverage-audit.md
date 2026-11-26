# Speaker coverage audit — 30B speaker part 1 (stats only)

Date: 2026-11-14 (rev. 2: unsupported inferences removed). Method-only
document; no transcript content, names, or utterances are quoted here or in
the JSON output. Inter-model comparison only — the reference is a Gemini
model output, **not human ground truth**. No WER/DER or accuracy claim is
made.

**Verdict (top line): OMISSION AUDIT — INCONCLUSIVE. EOS is insufficient
evidence for full interval coverage.** Repetition (loop) is excluded;
omission is neither established nor excluded.

Method flow diagram (rendered, no deps):
`docs/speaker-coverage-audit-method.svg`
(source: `project/scratch/coverage-audit/method.d2`).

## Subject

- **A**: `transcripts/test-ot-meeting-nemotron30b-bf16-speakers-part1.md` —
  Nemotron 3.5 Transcribe 30B-A4B BF16 (MPS, speaker-attributed prompt),
  interval **0 – 1832.42 s** of the 5,497.26 s recording, `finish=eos`,
  `truncated=false`, 4,709/16,384 generated tokens (meta:
  `…-part1-meta.json`).
- **P**: `transcripts/sample-meeting_transcript.md`
  — local Parakeet Ultra Q8 full transcript (5 × 1,000 s chunks + 1 ×
  1,497.26 s tail, no timestamps).
- **G**: Gemini reference transcript of the same recording (private path
  recorded in the JSON; no timestamps).
- Recording duration (metadata): M4A `afinfo` estimated duration
  **5,497.17 s** vs recorded total 5,497.26 s (Δ 0.089 s) — consistent.

## Method (reproducible)

`project/scratch/coverage-audit/speaker_coverage_audit.py` (stdlib only, no
deps, no uv init, no model runs, no audio decode — `afinfo` metadata read
only):

1. Normalize each transcript: lowercase, non-alphanumeric → space, collapse
   whitespace. For A: strip the markdown header and all `<spk:N>` tags
   before tokenization (168 tags; word stream 3,046 tokens; meta
   `word_count=3195` is the run's own tokenizer figure and is reported, not
   used, for comparisons).
2. Coverage: `difflib.SequenceMatcher(autojunk=False)` opcodes against P and
   G: matched tokens, max contiguous run, tokens inside runs ≥5 and ≥50.
3. Repetition: trigram repeat rate; max 8-gram occurrence count.
4. Tag density: tag word-positions → 10 equal windows of A's word stream.
5. Timestamp scan of all three files (regex) + duration check of the M4A.
6. Rate check: A words/min over its interval vs P and G words/min over the
   full recording, and P's per-chunk rates.
7. `selftest` subcommand: 16 assertion-based metric tests (norm, part
   split, opcode coverage incl. ≥5/≥50 thresholds, trigram rate on
   clean/loop/partial inputs, 8-gram counts, density windows, timestamp
   detector, afinfo duration parsing). All passing.

Detailed private results (stats only, gitignored via `test-ot-*`):
`transcripts/test-ot-speaker-coverage-audit.json`.

## Verified stats

| metric | A (part1) | P (full) | G (full) |
|---|---|---|---|
| words (normalized) | 3,046 | 13,544 | 13,228 |
| words/min | 99.7 | 147.8 | 144.4 |
| trigram repeat rate | 0.080 | 0.066 | 0.069 |
| max 8-gram count | 5 | 2 | — |
| timestamps | none | none | none |

- P per-chunk words/min: 156.6 / 153.1 / 139.3 / 140.6 / 144.9 / 78.1. The
  6th chunk (1,497.26 s) has a low rate; **why it is low is unverified**
  (less speech, silence, or transcription behavior — indistinguishable
  without audio).
- A vs P coverage: 53.5 % of A inside contiguous runs ≥5; max run **49**
  words; 0 tokens in runs ≥50.
- A vs G coverage: 55.5 % of A inside contiguous runs ≥5; max run **35**
  words; 0 tokens in runs ≥50.
- A's ≥5-run positions (token-fraction of A's output): matches appear from
  0.0 to 0.98 of A (full list in JSON:
  `a_run_ge5_positions_frac_of_a`). **These are word-fractions of A, not
  time positions.**
- Tag density per 10 % window of A: 0.007–0.086 tags/word — no density
  spike (part-2 loop: 0.5/word in windows 3–10).
- The only Parakeet chunk seam inside A's interval is at 1,000 s. No
  token-level gap is observable at that position — but without timestamps
  the seam cannot be located in A at all, so this is an absence of
  evidence, not a verification that the boundary behaves normally.

## Conclusion

**Repetition: excluded.** A's trigram rate (0.080) and max 8-gram (5) are
at reference level; the part-2 degeneration (0.98 / 3,023) is not present.

**Omission: not ruled out, not established.** A's 0.67–0.69× word-rate
ratio vs the references is a proportional estimate (linear time→word
assumption, no timestamps) and is a **warning**, not evidence of normal
model divergence: lower rate could be interior omission, more silence in
the interval, or model-level differences. Distributed word-fraction matches
do not establish distribution across *time* and do not rule out an
unaligned interior omission.

**EOS: insufficient.** EOS at 4,709/16,384 tokens means the model stopped
voluntarily before the cap; it cannot distinguish "transcribed everything
in the interval" from "ran out of confident speech." **EOS does not
support a full-coverage claim.**

## Alignment uncertainty (recorded)

- **First position: anchorable.** A starts at 0 s = recording start; P part 1
  and G also start at recording start.
- **Last position: not anchorable.** A's end (1,832.42 s) falls inside P
  part 2 (1,000–2,000 s chunk) and inside G's undivided stream.
- **Interior spans: no time mapping.** No transcript carries per-word or
  per-segment timestamps (verified by scan), so no word of A can be mapped
  to a second-level offset; the difflib run positions above are linear
  token-fraction proxies, not times. Unaligned interior spans cannot be
  located in the references beyond the reported contiguous runs.

## Boundaries

- No model runs, no audio decode, no MPS usage (`afinfo` metadata read only).
- No file owned by another worker was edited (PROJECT_OVERVIEW.md,
  docs/quality-comparison.md, runner scripts untouched).
- Reference is model output; all figures are inter-model agreement, not
  accuracy, WER, or DER.
