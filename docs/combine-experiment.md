# Combine experiment — Parakeet words + 30B MLX speaker tags

Status (2026-11-16): **done. Recommended pipeline (human-checked):
Parakeet Ultra words + Parakeet v3 timestamps + Nemotron-3-Diarization.**

**Human check (user, 2026-11-16):** 3 speakers correctly separated and named
(names in private `transcripts/test-ot-combine-spotcheck-c-answers.md`);
Nemotron-3-Diarization's speaker timeline correct in **12 / 12** clips
(10–15 s each, ~2.5 min audio), including fast ping-pong turns and
overlapping speech; in all 4 clips where sherpa disagreed, Nemotron was right.
Limits: one meeting, 15 clips; word-level labels pick one speaker per word
(overlaps resolved by max overlap). Decision rules were fixed *before* the
respective results were computed. Human listening remains the final check.

## Diagram

![Combine experiment flow](./combine-experiment.svg)

## Verdict

**Combining is better on outcome:** better words; speaker attribution
holds up where it is actually tested.

- **Speakers (independent reference, no Nemotron inside):** the real test is
  the 912 reference words only B recognises — their labels come purely from
  the transfer. They are speaker-correct 61.8 % (B1) / 63.1 % (B3), vs 58.4 %
  for the 461 words only A recognises (auto-count reference: 63.7 % / 66.5 %
  vs 63.0 %). Net: B gains ~560 speaker-correct words, loses ~270.
  On words both recognise the labels are identical by construction
  (70.81 % vs 70.77 %) — that comparison cannot fail and is not evidence.
- **Words + speaker right:** B1 62.8 % vs A 60.5 %, CI [+1.6, +2.9] pp —
  mostly the word gain, and biased toward B (reference words from Parakeet v3).
- **Combining wins on words.** B1 (Parakeet words + MLX tags) beats MLX alone:
  WER 27.4 % vs 31.4 % against the Gemini reference, difference 4.0 pp,
  95 % CI [2.5, 5.8] pp. B is better in 37 of 50 reference blocks.
  Independently replicated (Berta, separate code, slightly different normalization): WER 31.43 % vs 27.41 %, CI [2.4, 5.8].
- **Speaker tags survive the transfer:** 98.3 % of Parakeet words get a label
  directly, 96.2 % round-trip agreement. Cost: 139 of 727 MLX speaker turns
  vanish — 97 % of them ≤ 5 words (short interjections Parakeet does not
  transcribe; 273 words total).
- **ALIGN: algorithmic (B1) beats LLM.** Free-text LLM (B2) changed words in
  8 / 25 chunks → fails. Constrained LLM (B3, speaker per sentence) is
  usable but not better (95.3 % round-trip, coarser turns) and ~3,000× slower than B1.
- **Absolute speaker accuracy is uncertain:** ~70 % agreement with an
  independent model reference measures both systems' errors *and* the
  reference's. Listening sheet prepared (9 items, ~15 min) as the final check.

## Question

Does combining Parakeet Ultra words with the speaker tags of Nemotron 3.5
Transcribe 30B (MLX 4-bit) give a better **outcome** — a better
speaker-attributed transcript — than the 30B MLX output alone?

## Systems

| ID | Words | Speaker tags | ALIGN step |
|---|---|---|---|
| A | 30B MLX 4-bit | 30B MLX 4-bit | — (native) |
| B1 | Parakeet Ultra | transferred from A | algorithmic: optimal word-level Levenshtein alignment |
| B2 | Parakeet Ultra | transferred from A | LLM-based (local Qwen3.6-27B GGUF via `llama-server`), per 30B leaf; leaf spans in Parakeet text cut by the B1 alignment |

ALIGN is an explicit pipeline step (user, 2026-11-16) and is compared as such.

## Inputs (private, gitignored; same recording, SHA-256 `e27c0c35…89f81`)

- A: `transcripts/test-ot-mlx4-meeting-combined-validated-91m.md` (25 leaves, tags `<spk:{leaf}:N>`, chunk-local)
- Parakeet: `transcripts/sample-meeting_transcript.md`
- Reference R (user-chosen): Gemini transcript (private path in `compare.py`). **Model output, not human ground truth.**

## Normalization (all metrics)

Drop markdown header/metadata lines and `--- part N ---`; strip `<spk:…>`
tags (keep them as per-word labels); casefold; non-word chars → space;
split on whitespace; drop fillers `{äh, ähm, ähh, öh, öhm, hm, hmm, mhm, mh}`
from hypotheses **and** reference.

## Metrics

1. **Word outcome** — WER of A and of B (=Parakeet words) vs R, with
   S/D/I counts. Paired comparison: R split into 50 equal blocks, errors
   attributed per block via the alignment, bootstrap (10,000 resamples,
   seed 20261116) 95% CI of `WER_A − WER_B`.
2. **Speaker transfer fidelity** (B vs A; ground truth = A's tags)
   - direct coverage: share of B words whose label comes from an aligned A word (rest gap-filled);
   - round-trip agreement: B labels transferred back onto A words vs A's original labels;
   - leaf order: B's leaf sequence is monotonic (no leaf appears again after a later leaf);
   - turn count: speaker changes in B vs A.
   - For B2 additionally: **word preservation** — LLM output with tags stripped must equal the Parakeet span word for word; failures counted, not repaired silently.
3. **Synthetic known-truth test** (unit tests): labelled text, perturbed with
   substitutions / deletions / insertions / filler removal; transfer must
   recover labels at a stated rate.

## Decision rule (fixed before results)

- **B better than A** if `WER_B < WER_A` with the 95% CI of the difference
  excluding 0, **and** round-trip agreement ≥ 95 %, **and** direct coverage
  ≥ 90 %, **and** (B2 only) word preservation = 100 % of leaves.
- **A better** if `WER_A < WER_B` with CI excluding 0.
- Otherwise **no measurable difference** in word outcome.
- B1 vs B2: the one with higher round-trip agreement wins; ties → B1
  (simpler, deterministic).

## Known biases / limits

- R is Gemini output: errors shared with one system favor it. R is
  verbatim (repetitions, some fillers); Parakeet writes cleaner text → bias
  **against** B in WER. Filler removal reduces, does not remove, this bias.
- Speaker **correctness** is not measured: B inherits A's speaker
  decisions, so speaker accuracy is equal by construction minus transfer
  loss. Real speaker accuracy needs a human spot-check (prepared at the end).
- Tags stay chunk-local (per 30B leaf) in A and B; cross-chunk identity is
  out of scope here.

## Speaker outcome (added 2026-11-16, rule fixed before speaker results)

Independent speaker reference **R_spk** (no Nemotron involved): Parakeet TDT
v3 (mlx-audio) word timestamps; each word gets the speaker of the
max-overlap segment from sherpa-onnx diarization (pyannote segmentation 3.0
+ WeSpeaker ResNet34 embeddings, clustering to 3 speakers; auto-count run as
a sanity check). Model output, not human truth.

Per reference word: exact word match by the hypothesis (Levenshtein
alignment), then speaker correct under the best one-to-one mapping of the
hypothesis' chunk-local labels to reference speakers, **per 30B chunk**
(optimistic, same for A and B).

- **Speaker accuracy (fair):** on reference words matched by **both** A and B.
- **Outcome (word + speaker):** share of reference words that are matched
  **and** speaker-correct. Biased toward B (reference words come from a
  Parakeet model) — reported, not used alone.
- Paired block bootstrap (50 blocks, 10,000, seed 20261116) for differences.

Rule: B **not worse on speakers** if the CI of speaker-accuracy difference
(B − A) includes 0 or is > 0; **worse** if it is < 0. Overall verdict
"combining better on outcome" requires: B better on words (Gemini, above)
**and** B not worse on speakers.

## Experiment C — global speakers (spec fixed 2026-11-16, before results)

Goal: one speaker label per person for the **whole** meeting, words stay
Parakeet Ultra. No 30B.

Pipeline per system: Parakeet Ultra words ← timestamps transferred from
Parakeet v3 (mlx-audio) by the B1 word alignment (gap words interpolated) →
speaker = diarization segment with max overlap at the word's time.

| ID | Diarizer (whole file, one pass) | Family |
|---|---|---|
| C-sherpa | sherpa-onnx pyannote-seg-3.0 + WeSpeaker, 3 clusters | segmentation + embedding clustering |
| C-nemo | Nemotron-3-Diarization (mlx-audio, offline preset) | end-to-end Sortformer (same diarizer that feeds the 30B tags) |
| B1 | 30B MLX tags (chunk-local) | baseline |

Metrics:
1. Timestamp transfer: share of Ultra words timed directly from an aligned v3 word.
2. **Cross-family agreement** C-sherpa vs C-nemo per word under **one global**
   one-to-one label mapping (two different families agreeing = evidence; shared errors less likely).
3. Agreement of each C with B1 (per-chunk mapping, as B1 is chunk-local).
4. Speaker count and talk-time shares (the meeting has 3 people, per ISA).

Rule: C **viable** if metric 2 ≥ 85 % **and** both C systems find 3 main
speakers (≥ 5 % of words each). Human listening stays the accuracy check;
the spot-check sheet is regenerated with global labels.

### Experiment C results

**Rule outcome: not met** — cross-family agreement 60.1 % (< 85 %).
A follow-up acoustic check attributes the disagreement to **sherpa**, so
**C-nemo is the candidate pipeline** (pending listening).

| | C-sherpa | C-nemo |
|---|---|---|
| Diarizer runtime (91 min) | 260 s (CPU) | **38.6 s**, peak RSS **1.4 GiB** (Metal) |
| Speakers (≥ 5 % words) | 3: 63.7 / 18.7 / 17.5 % | 3: 43.7 / 41.8 / 14.5 % (+1 negligible) |
| Words with no overlapping segment (filled) | 395 | 463 |
| Agreement with B1 30B tags (per-chunk mapping) | 68.3 % | **92.0 %** |
| Same-voice check: segments nearest own centroid | 70 / 78 / 92 % | **95 / 95 / 100 %** |
| Closest pair of speaker centroids (cosine) | **0.984** (one voice split in two) | 0.921 |

- Timestamps: 93.9 % of Parakeet Ultra words timed directly from v3.
- Acoustic check: WeSpeaker embeddings (sherpa's own model, so if anything
  biased toward sherpa) of up to 60 segments ≥ 2 s per speaker. sherpa's
  forced 3 clusters split one voice (centroid cosine 0.984) and therefore
  merged two others into a 64 % cluster.
- C-nemo ≈ 30B tags in speaker decisions (92 %; same diarizer family), but
  **global** labels, no 30B, ~2 min end-to-end.
- **Nemotron-3-Diarization runs fine on this Mac** — the earlier memory
  problems were the 30B model, never the 100M diarizer.
- Consequence for the speaker reference above: R_spk (sherpa) is flawed;
  re-scored against Nemotron (not independent of the 30B → favours A):
  common words A 95.3 % vs B1 95.3 %; transfer-only words B1 86.1 %,
  B3 89.2 % vs A-only words A 89.9 %; words + speaker B1 84.8 % vs A
  82.0 %, CI [+2.2, +3.5] pp. Combining still wins on outcome.
- **Human check: 12/12 clips correct** (see Status). Review tool:
  `expC/review_player.py` (clip audio + speaker timeline, self-contained HTML).
- Listening sheet with global labels and exact times:
  `transcripts/test-ot-combine-spotcheck-c.md` (private; 15 items: who is
  S1–S3, 8 speaker changes, 4 Nemotron-vs-sherpa disagreements).

## Experiment L — live simulation (spec fixed 2026-11-16, before results)

The recording is fed in 0.16 s chunks through Nemotron-3-Diarization's
streaming mode (presets `low` ≈ 1.0 s and `ultra_low` ≈ 0.3 s buffer).
Reference: the offline labels (human-checked 12/12). Words: Parakeet Ultra
with v3 timestamps (live ASR itself is not simulated; assumed +0.3 s).

Metrics: word-level agreement with offline (one global live→offline label
mapping, i.e. labels must stay stable for the whole meeting), agreement per
10-min block, label delay after word end, compute real-time factor.

Rule: live **usable** if agreement ≥ 90 %, no 10-min block < 80 %, and
label delay p95 ≤ 2 s.

### Experiment L results — **usable** (both presets pass)

| Preset | Agreement with offline | Weakest 10-min block | Label delay median / p95 | Compute (91 min) |
|---|---|---|---|---|
| `low` (~1 s) | **97.0 %** | 97.0 % | 0.80 / 1.12 s | 140 s (38× real time) |
| `ultra_low` (~0.3 s) | **96.7 %** | 94.8 % | 0.32 / 0.44 s | 389 s (14× real time) |

- Live speaker IDs equal the offline IDs (identity mapping): the speaker
  cache keeps one label per person for the whole 91 min, no swaps.
- 244 words get no live label (counted as wrong above).
- Not simulated: live ASR (Parakeet streaming) — text delay assumed +0.3 s;
  self-introduction → name mapping (needs a recording with introductions).
- Playback page (private, gitignored): `transcripts/test-ot-live-viz.html`,
  built by `expC/live_viz.py START END [names.json]` — speaker lanes, words in
  speaker colour, offline vs live modes, "being attributed…" line for words
  whose live label has not arrived yet.

## Reproduce

Code and tests: `experiments/combine-20261116/` (tracked; see `experiments/README.md`),
run with `uv run --no-project --with rapidfuzz==3.14.6 --with pytest …`.
Commands: see Results → Reproduce.

## Results

### Word outcome vs Gemini reference (fillers removed; 13,066 ref words)

| System | WER | S / D / I |
|---|---|---|
| A — 30B MLX 4-bit alone | **31.4 %** | 1,843 / 269 / 1,997 |
| B — Parakeet words (B1/B2/B3 share them) | **27.4 %** | 1,690 / 716 / 1,175 |
| 30B BF16 alone (extra baseline) | 35.5 % | — |

- Diff A − B = 4.0 pp, paired block bootstrap 95 % CI [2.46, 5.85] pp.
- Robust: fillers kept A 33.2 % vs B 28.1 %; substitutions only A 14.1 % vs B 12.9 %.
- Where A loses: 1,997 extra words vs reference; 952 of them in 52 runs of
  ≥ 5 words, **599 of those in the loop-recovery chunks at ~75–80 min**
  (repetition-penalty region) → likely repetition / invented text (unverified).
- Where B loses: more deletions (716 vs 269) — Parakeet omits short
  interjections and repetitions (Gemini is verbatim → bias against B).

### Speaker transfer (ground truth = A's tags)

| | B1 algorithmic | B2 LLM free text | B3 LLM per sentence |
|---|---|---|---|
| Word preservation | 100 % (by design) | **17 / 25 chunks** ✗ | 100 % (by design) |
| Round-trip agreement | **96.2 %** | 87.1 % | 95.3 % |
| Speaker changes (A: 726) | 478 | 421 | 349 |
| Agreement with B1 labels | — | 89.0 % | 98.1 % |
| Runtime | 0.3 s | 58 min | 16 min |

- Synthetic known-truth test (12 % substitutions, 8 % deletions, 5 % insertions):
  B1 recovers ≥ 97 % of labels (unit test).
- Caveat: round-trip uses the same alignment method as B1 → favors B1;
  B1 vs B3 is a near-tie, B1 wins on simplicity and determinism.
- Same transfer with BF16 tags: 98.4 % direct coverage, 94.5 % round-trip
  (would miss the 95 % threshold — the headline result is for MLX 4-bit tags).

### Speaker outcome vs independent reference R_spk

Reference: 12,882 timed Parakeet-v3 words with a speaker (3 clusters:
964 s / 2,811 s / 900 s of speech). Diarization 260 s, Parakeet v3 38 s.

| | A (MLX alone) | B1 (Parakeet + tags) | B3 (LLM per sentence) |
|---|---|---|---|
| Ref words exactly matched | 86.0 % | 89.5 % | 89.5 % |
| Speaker accuracy, common words (10,632) | 70.81 % | 70.77 % | 70.69 % |
| Words + speaker right (outcome) | 60.5 % | **62.8 %** | 62.8 % |

- **Transfer test (non-tautological):** reference words matched only by B
  (912): speaker-correct B1 61.8 %, B3 63.1 %; words matched only by A (461):
  A 58.4 %. Auto-count reference: B1 63.7 %, B3 66.5 %, A 63.0 %.
- CI (B1 − A): speaker common [−0.11, +0.01] pp (near-tautological: B copies
  A's labels on common words); outcome [+1.61, +2.94] pp.
- CI (B3 − A): speaker common [−0.42, +0.15] pp; outcome [+1.53, +3.06] pp.
- Sanity run with automatic speaker count (14 clusters, 4 large):
  speaker common A 68.35 % vs B1 68.33 %, CI [−0.61, +0.48] pp;
  outcome B1 − A CI [+1.34, +3.11] pp — same conclusion.
- Bias: reference words come from Parakeet v3 → "words + speaker" favours B;
  the speaker-only comparison on common words is free of that bias.
- Mapping per 30B chunk is optimistic for both; tags are chunk-local.

### Decision (rules fixed beforehand)

- Speaker rule: B1 CI includes 0 → **not worse on speakers** ✔ (B3 too).
  Reviewers flagged this test as low-power (near-tautological); the
  transfer test above is the substantive evidence and points the same way.
- Overall: B better on words ✔ and not worse on speakers ✔ →
  **combining better on outcome.**


- B1: WER_B < WER_A, CI excludes 0 ✔; round-trip 96.2 % ≥ 95 % ✔;
  coverage 98.3 % ≥ 90 % ✔ → **B1 better than A**.
- B2: word preservation 17/25 < 100 % → **fails**.
- B3 (exploratory, added after B2 interim results; outside the fixed rule): round-trip ≥ 95 %, preservation by design;
  round-trip lower than B1 → B1 preferred.

### Review and replication

- Adversarial review (3 independent Sonnet reviewers: code, numbers,
  validity): no bug, no fatal flaw, all numbers reproduce. Fixed: bootstrap
  upper-percentile off-by-one (CIs unchanged at reported precision), test
  count, BF16 threshold note; added the non-tautological transfer test.

- Carl (w1:p13, review): adopted — separate word/speaker axes, filler and
  BF16 robustness, pinned LLM settings, normalization assertion (caught one
  stray `---` line). Open by design: speaker correctness needs a human.
- Berta (w1:p1, independent code in `experiments/combine-20261116/indep-berta/`): WER A 31.43 %, B 27.41 %,
  CI [2.43, 5.82] pp, coverage 98.30 %, round-trip 96.39 %, turns 726 → 478.

### Next

1. Listen: `transcripts/test-ot-combine-spotcheck.md` (private) — 6 speaker
   changes + 3 MLX-only stretches at ~76–79 min. Fills the speaker-correctness gap.
2. Make labels global across chunks (tags restart per chunk) — e.g. standalone
   Nemotron-3-Diarization via mlx-audio (code present in the pinned env; inference never run)
   or overlapping chunks.
3. Real-time variant: same B1 transfer on rolling windows.

### Reproduce (from `experiments/combine-20261116/`)

```sh
uv run --no-project --with rapidfuzz==3.14.6 --with pytest python -m pytest -q -p no:cacheprovider . spkref indep-berta  # 28 tests
uv run --no-project --with rapidfuzz==3.14.6 python run_b1.py      # B1 + metrics, <1 s
# B2/B3 need: llama-server -m <Qwen3.6-27B-UD-Q4_K_XL.gguf> --port 8765 -c 16384 -ngl 99 --jinja
uv run --no-project --with rapidfuzz==3.14.6 python run_b2.py      # cached raw outputs in transcripts/test-ot-combine-b2-raw/
uv run --no-project --with rapidfuzz==3.14.6 python run_b3.py
# speaker reference + scoring (T = ../../transcripts; models: experiments/README.md)
ffmpeg -i ../../sample-meeting.m4a -ac 1 -ar 16000 ../../transcripts/mlx4-slices/full-16k.wav
uv run --project ../mlx4-meeting-20261114 python spkref/parakeet_v3_ts.py ../../transcripts/mlx4-slices/full-16k.wav ../../transcripts/test-ot-combine-spkref-parakeetv3-tokens.json
(cd spkref && uv run --no-project --with sherpa-onnx==2.0.1 --with numpy python sherpa_diar.py ../../../transcripts/mlx4-slices/full-16k.wav ../../../transcripts/test-ot-combine-spkref-sherpa-n3.json n3)   # also: auto
(cd spkref && uv run --no-project --with rapidfuzz==3.14.6 python run_speaker.py n3)   # also: auto
```

Speaker models (sherpa-onnx GitHub releases): pyannote segmentation 3.0
`model.onnx` SHA-256 `220ad67c…e1079`; WeSpeaker ResNet34-LM `emb.onnx`
SHA-256 `e9848563…39012`. Parakeet v3: `mlx-community/parakeet-tdt-0.6b-v3`.

LLM settings: temperature 0, seed 20261116, top_p 1, thinking off.
Outputs (private, gitignored): `transcripts/test-ot-combine-b{1,2,3}-*.md`.
Code is tracked in `experiments/combine-20261116/` (copied from gitignored scratch on 2026-11-16).
