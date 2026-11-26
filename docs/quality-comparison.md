# Quality comparison — local transcript vs. Gemini reference transcript

Date: 2026-11-11 (revised after independent local verification). Method-only
document; meeting content is not quoted here or in this analysis. All
transcript figures are model outputs, not human-checked references.

## Three-way agreement vs. Gemini, full 91 min (2026-11-16)

Question: is Parakeet's text better than the 30B's? **Not established** —
agreement only, no accuracy.

| Model | Words | Fillers (äh/ähm/hm/mhm) | Gemini words matched (any run) | in runs 5+ |
|---|---|---|---|---|
| Gemini (reference) | 13,227 | 143 | — | — |
| Parakeet Ultra Q8 | 13,544 | 0 | 81.0% | 66.5% |
| 30B BF16 (adaptive, tags stripped) | 16,972 | 388 | 83.2% | 65.9% |
| 30B MLX 4-bit (validated, tags stripped) | 15,390 | 397 | 83.9% | 67.6% |

Parakeet vs. 30B BF16: 67.8% (any run), 54.2% (runs 5+) of 30B words.

- All three agree with Gemini about equally; none stands out.
- Style differs: Parakeet omits fillers; 30B is verbatim.
- 30B BF16 has ~3,400 more words than Parakeet; fillers explain ~400.
  Remainder is unexplained (missed speech in Parakeet, 30B repetition, or
  30B hallucination) — undecided.
- Word counts include a few header/metadata lines of the 30B files (minor).
- Method: same normalization as below, `<spk:…>` tags and `#` lines removed,
  `difflib.SequenceMatcher(autojunk=False)`.
- Decision path: human-score ~10 Parakeet/30B disagreement spots (incl. the
  30B extra-word stretches). Parakeet clearly better → Parakeet words + 30B
  tags; equal → 30B alone may suffice offline, Parakeet stays live text.

## 30B clip result (2026-11-11)

Nemotron 3.5 Transcribe 30B BF16 produced two byte-identical transcripts of the 20-second clip on MPS. The local Parakeet and 30B transcripts and the matching Gemini passage convey the same main question, but differ in wording, fillers and the end of the passage. In particular, the 30B output differs materially from the other two at the end. This is not a correctness verdict: no human-verified reference is available, and the 30B has not been tested on the full meeting. A separate local speech tool reported no speech detected, so it provided no tie-breaker.

Private, gitignored copies for listening and comparison: `transcripts/test-ot-meeting-20s.wav`, `transcripts/test-ot-meeting-20s-nemotron-30b-bf16.md`, and `transcripts/test-ot-meeting-20s-parakeet-ultra.md`. The original Gemini output is in the private meeting directory identified in the project context.

## Speaker-attributed 30B clip (2026-11-11)

The same 20-second clip (`transcripts/test-ot-meeting-20s.wav`, byte-identical to the
segment used in the runs above) was re-transcribed by the 30B BF16 on MPS using the
model card's **official speaker-attributed chat prompt** (`README` 1269-1305), offline
(`local_files_only`). Output: `transcripts/test-ot-meeting-20s-nemotron-30b-speakers.md`
(gitignored, private).

The model emitted speaker tags in the prompted format: **3 tags across 2 distinct labels**
(`<spk:0>` twice, `<spk:1>` once), i.e. 3 speaker turns. This is **60 words / 84 tokens**
versus the ~58 words / 80 tokens of the plain (unprompted-for-speakers) 30B clip run.

**Limitation — tags do not prove diarization.** The tags appear because the prompt asked
for them; emitting `<spk:0>` then `<spk:1>` shows the model followed the format, not that it
correctly separated speakers. There is no human reference and no listening available, so
neither the speaker *boundaries* nor the *identity* of any speaker is verified, and no
diarization or identity-accuracy claim is made. Diarization remains a separate, later goal.

## Inputs

- **Local**: `transcripts/sample-meeting_transcript.md`,
  produced by `bin/transcribe` (Hex runtime, Parakeet Ultra Q8, Metal) on the
  repo M4A (34,504,491 bytes, SHA256
  `e27c0c35b2df259785333d2b204465432f1326f6230195529fc0c098bd689f81`, 5,497 s).
- **Reference**: a Gemini-generated transcript of the same recording, produced
  by `~/.local/bin/audio_transcription.py` (the user's existing CLI, which
  uploads audio to the Gemini Files API and transcribes with a Gemini model).
  Stored at a private path outside this repository. Both M4A copies were
  independently verified byte-identical (same SHA256), so the source-audio
  match is confirmed. The reference is a Gemini model output, **not a
  human-checked transcript**.

## Status: accuracy UNKNOWN

There is no human reference transcript. The reference is a Gemini model
output; the local transcript is a Parakeet Ultra model output. All figures
below are **inter-model agreement only** — neither transcript is verified
correct, and the agreement metrics cannot distinguish shared errors from
shared accuracy. No WER or error rate for either transcript can be derived
from this comparison.

Agreement and accuracy are distinct. A second model (Gemini) can make
agreement computable (you can diff two outputs), but it is **not** ground
truth: a model that shares the first model's errors will agree with it while
both remain wrong. Accuracy requires a human reference, not a second model.

## Coverage and agreement (cautious, not a completeness claim)

Word counts after normalization (lowercase, punctuation stripped, part
separators removed): local 13,544, reference 13,227.

- Longest common contiguous run of normalized tokens: 84.
- Fraction of reference tokens appearing in local substrings of 5+ tokens:
  ~67%.
- Fraction of reference tokens appearing in local substrings of 50+ tokens:
  ~1%.

These are agreement figures only. The low long-span agreement is **not**
attributed to any specific cause — there is no evidence here that spelling or
segmentation divergence is responsible. The figures do not show that no
content was missed or duplicated by either model.

## Reproducible method (no scratch-code dependency)

All metrics are produced by `agent/scratch/compare.py` and can be reproduced
with standard tools. The exact algorithm:

1. **Hash both M4A copies** and confirm they are byte-identical.
2. **Normalize** each transcript: strip the leading `## Transcript` header and
   every `--- part N ---` separator, lowercase, replace all non-alphanumeric
   characters (except spaces) with spaces, collapse whitespace, split on
   whitespace.
3. **Compute the longest contiguous overlap** with
   `difflib.SequenceMatcher(None, local_words, reference_words,
   autojunk=False).get_opcodes()`, taking the size of the longest `equal`
   opcode.
4. **Compute the 5+ and 50+ token coverage**: for every `equal` opcode of size
   ≥ 5 (resp. ≥ 50), add its size; divide by the reference word count. This is
   the fraction of reference tokens that fall inside a contiguous match of at
   least 5 (resp. 50) tokens.
5. **Seam and tail windows**: extract 20-second 16 kHz mono WAV windows at each
   chunk seam (offsets 990, 1990, 2990, 3990, 4990) and at the tail (offset
   5480), then transcribe **each window separately** with the same local model.
   Compare each window's output to the corresponding text in the full local
   transcript. Because the window transcriptions and the full transcript come
   from the same engine, a systematic misrecognition or omission in that model
   would not be visible. **Seam and tail completeness therefore remain
   unverified without an independent audio reference.**

No custom alignment script is required beyond `difflib`; the checklist and
boundary-context outputs of `compare.py` are diagnostic aids, not the
agreement metrics.

## Independent local verification of the 20-s test segment

The 20-second segment at offset 2500 s of the recording
(`agent/scratch/final-test-FC1Vii/segment.wav`, 16 kHz mono, SHA256
`fd52762184f1be31687137ec2ea0b294addcf95e052d14c1b44d87d86f7ddd44`) was
independently re-transcribed on this machine by two different local models,
using the local Hex runtime (`hex transcribe --model <id> --json <file>`).
Both models load their weights from local GGUF files on this machine; no audio
or text was uploaded, and no cloud model was used. The Hex app was confirmed
running (`hex status`); the model used is the one configured locally
(`parakeet_ultra`, per `~/Library/Application Support/hex/settings.json`
`transcription.model` and the `*` marker in `hex model list`).

- **Parakeet Ultra (Moondream)**, re-run independently: 53 words. The output is
  verbatim-identical to the pre-existing `segment_transcript.md`
  (53 words, same text), confirming the segment transcription is **stable and
  reproducible** on the same model, not a one-off anomaly.
- **Nemotron 3.5 ASR 0.6B** (independent local model, different architecture
  and training data): 5 words. The output is verbatim-identical to the
  pre-existing `nemotron_transcript.txt` (5 words, same text), confirming that
  model's output is likewise stable.

The 5-word Nemotron output is a **strict contiguous substring** of the 53-word
Parakeet output: it matches a run of 5 consecutive normalized tokens inside
the 53-word Parakeet output. This is a measured substring relationship, not a
claim that Nemotron is "missing" content — with no human reference or audio
listening, a shared misrecognition (both models producing the same 5-word
span of a longer utterance) cannot be ruled out, and neither model's output
is established correct.

Time-mapping note: the full-file Parakeet transcript has **no timestamps or
word/segment timings** (verified: the transcript contains only part-separator
lines and bare text; `hex transcribe` outputs no per-word or per-segment
offsets), so a position in the full transcript cannot be mapped to a time
offset. The earlier claim that the 232 words of the part-3 region "correspond
to the same 20-second offset" as the isolated segment is therefore
**retracted** — no time mapping is asserted. What can be said, without
temporal support, is only this: the 53-word isolated-segment output is a
contiguous span within the part-3 full-transcript text (verified by
`difflib` on normalized words), so it does not correspond to a different or
duplicated region of that text. Whether the 53-word isolated-segment output
and the part-3 full-transcript span describe the same audio, or different
audio, is not resolvable without timestamps, listening, or a human reference.

Because the Parakeet segment output and the Parakeet full-transcript window
come from the same engine, a systematic omission or misrecognition in that
model in this region would not be visible to this comparison. The Nemotron
result is a weaker cross-check (independent architecture, but a smaller model
and a different training distribution), and it still is not ground truth.
**Accuracy of the segment's 53 words — whether they are all real, none
spurious, and correctly rendered — remains unknown** without human listening
or a human reference transcript.

## What remains unverified

- That neither transcript dropped or duplicated speech at any seam or at the
  tail.
- That either transcript's rendering of any specific term, figure, or name is
  correct.
- Seam and tail completeness, independent of the local model.
- Whether the segment contains 53 words of real speech (making the 5-word
  Nemotron output a truncation) or fewer (making part of the 53-word Parakeet
  output spurious). The 53-vs-5-word repeatability across two independent
  runs of the same model (Parakeet) and of the other model (Nemotron) only
  shows that each model is deterministic across two runs on this segment on
  this machine with this configuration — it does **not** prove truncation,
  spurious output, or any accuracy property.
- The time correspondence between the isolated 20-s segment output and any
  position in the full Parakeet transcript, which cannot be established
  because the full transcript carries no timestamps and `hex transcribe`
  emits no per-word or per-segment offsets — only a "wider text context"
  (contiguous span) relationship is asserted, not a temporal one.

## Blocker: no audio listening available to this agent

The only audio tooling available to this agent is `afplay` (macOS system
player), which plays audio to this machine's output devices. This agent has no
hearing: playing audio back produces no perception of content it can
transcribe or compare against. No microphone capture loop is configured, and
no human is present to listen on the user's behalf. A third (or fourth) ASR
model does not resolve this, because every model output is itself unverified —
a model that shares the first model's errors agrees with it while both remain
wrong. No accuracy figure, "correct" or "incorrect" verdict, or completeness
claim for any transcript, seam, or the segment is made in this document on the
strength of any additional model output.

## Adaptive 30B transcript — inter-model agreement (2026-11-14)

Same method (normalize + difflib opcodes, runs of 5+/50+ tokens). 30B = combined
adaptive transcript with speaker tags and structural lines stripped.

| pair | words | coverage ≥5 | coverage ≥50 | longest run |
|---|---|---|---|---|
| 30B vs Gemini | 15,694 / 13,227 | 0.659 | 0.021 | 66 |
| 30B vs Parakeet | 15,694 / 13,544 | 0.679 | 0.012 | 65 |
| Gemini vs Parakeet | 13,227 / 13,544 | 0.649 | 0.010 | 84 |

30B produces more words (~15.7k) and has more disagreement regions (83 vs
Gemini, 70 vs Parakeet, ≥8 words each) than Gemini vs Parakeet (45). Pattern
in examples: the 30B text is often more verbose/rambling, paraphrases short
utterances, and mangles names/numbers more (e.g. `test 3,5` rendered as
`matthäus 3 5` / `q roto` / `test drei fünf` by different models). This is
inter-model agreement only — no accuracy verdict. Script: `agent/scratch/compare-adaptive-20261114.py`
(stats: `agent/scratch/compare-adaptive-results.json`); approximate audio times
for the largest disagreement regions are derivable from the 30B chunk grid
(word position → 5-min chunk → linear estimate within chunk).

## 30B speaker-attribution long-form test — partial results (2026-11-11 evening)

Nemotron 3.5 Transcribe 30B-A4B BF16, MPS, speaker-attributed prompt, the full
91-min meeting processed as exactly 3 equal time ranges of 1,832.42 s each
(boundaries 0 / d/3 / 2d/3 / d), after a supervised 5-min pilot gate. Outputs
(gitignored, private): `transcripts/test-ot-meeting-nemotron30b-bf16-speakers-
{pilot,part1,part2}.md` + `-meta.json`. No meeting content is quoted here; all
figures are statistics on model output.

| segment | finish | tokens | words | labels (counts) | verdict |
|---|---|---|---|---|---|
| pilot 0–300 s | eos | 1,363/4,096 | 939 | spk:0 ×28, spk:1 ×27 | clean |
| part 1 0–1832.42 s | eos | 4,709/16,384 | 3,195 | spk:0 ×56, spk:1 ×39, spk:3 ×73 | clean |
| part 2 1832.42–3664.84 s | **max_tokens** | 16,384/16,384 | 6,946 | spk:0 ×37, spk:1 ×3,068 | **degenerate repetition** |
| part 3 3664.84–5497.26 s | — | — | — | — | not processed (pending replan) |

Speaker labels are model-emitted and **local to each segment**: `<spk:N>` in
part 2 has no guaranteed identity relation to `<spk:N>` in part 1 (part 1 used
spk:3, the pilot never did). No cross-part identity matching was performed or
is claimed.

### Part 2 repetition, quantified (statistics only)

- Tag density per 10% output window: 0.085 → 0.385 → **0.500, 0.500, … 0.500**
  (windows 3–10), i.e. a rigid one-tag-per-word loop from ~20% of the output
  to the end.
- Trigram repeat rate: **98.0%** (part 1 control: 8.2%; a healthy text of this
  kind sits near the control's level).
- Single most-repeated 8-word phrase: **3,023 occurrences** (second: 3,022) —
  one loop phrase fills the bulk of the 16,384 tokens.
- Control (part 1): tag density ≤0.13/word in every window, max 8-gram count 5.
- The model output has no timestamps. Repetition is evident in the generated
  text, but the amount and location of audio accurately covered are unknown.
- Resource cause is **excluded**: the supervisor saw no breach in 1,385 samples
  (peak child-tree RSS 100.8 GiB < 105 GiB ceiling; system free ≥37%; swap
  delta 0.11 GiB). The failure is a generation-mode collapse, not OOM.

### Same-region comparison: not feasible (stated as such)

- The in-repo full transcript (`…sample-meeting_transcript.md`)
  is a **local Parakeet Ultra** output (Hex runtime), 13,398 words for the
  whole recording (≈146 words/min), with no per-utterance timestamps.
- The Gemini reference lives at a private path outside this repository, also
  without usable per-region alignment.
- Parakeet's speaker-test outputs exist only for the 20-s sample.
- Therefore no same-region (1832–3665 s) Gemini/Parakeet-vs-30B comparison can
  be made with available artifacts; only global rates are comparable, and
  rates differ by content, so no quality conclusion is drawn from them.

### Environment notes (affect interpretation)

- `mamba_ssm` / `causal_conv1d` optimized kernels were not installed, so the
  run used the reference PyTorch fallback; measured generation of 5.3–5.5
  tokens/s includes that slowdown. The user requires isolated uv environments.
- `transformers` 5.23.0.dev0 (git main), torch 2.15.0, isolated uv venv
  (pin evidence: `project/scratch/meeting-speakers-20261111/dependency-
evidence.txt`, from dist-info metadata; `uv lock`/`uv tree` unusable because
  `uv init` added the scratch dir to the parent workspace at
  `..`; removing this unintended edit requires user approval).
- Model load: 42–49 s cold; peak RSS ~100 GiB is the CPU-resident weights
  during load (freed after the move to MPS); during generation the MPS-side
  usage is visible mainly as system-wide memory pressure (free never below
  30% across all runs), not as child-process RSS.

### Replan options (proposed only — nothing implemented without approval)

1. **Re-chunk part 2 into ~10-min slices** (4 × ~544 s, `max_new_tokens=8192`),
   verify each slice with the repetition statistics above before proceeding;
   then process part 3 the same way.
2. **Shorter global chunks** (10–15 min) for the whole recording — uniformly
   safer, more parts (~6–9), ~50 s model reload each.
3. **Generation-setting investigation** (e.g. repetition penalty / sampling
   parameters) — changes the comparison setup vs. the model card's recipe;
   lower confidence, higher distortion risk.

Status: **PARTIAL** — pilot + part 1 complete and clean; part 2 truncated by a
repetition loop (output kept, flagged `truncated: true`); part 3 pending user
replan decision.

## Part 2 slice retry — attempted 2026-11-11, halted after slice 1 (2026-11-11
## night)

The user approved re-running the second original 1,832.42 s range as three
equal ~610.8 s slices (`max_new_tokens=8192` each), sequentially, with added
model-free repetition monitoring and a stop-on-loop cutoff, plus a repetition
analysis of each raw output. The first slice was launched three times; all
three attempts failed before any audio content was transcribed, for two
different technical reasons (neither is the model's original repetition
problem). The chain halted per the stop conditions; no slice has produced a
usable transcript, part 3 was not run, and the slice retry is abandoned until
the user approves a next step.

**Attempt 1 (supervised, full harness):** the model generated 35 tokens in 15
s and the run ended `finish=other` (no EOS, no token cap). Statistics from the
meta: `n_prompt_tokens=7695` (expected ~22,966, as in the original part2 run
over the same audio). The repetition monitor correctly requested a stop at
generated token 614 of a 4-token cycle (monitor stats: trigram repeat 0.855,
max-8gram 28; the generated text itself showed no 8-gram above 1), but the
underlying fault made the text unusable: only 34 prompt tokens had reached the
model, so it was transcribing effectively silence.

**Root cause (verified in-process):** a code regression in the retry harness.
The original pipeline called `model.generate(**inputs)`, passing the audio
feature tensors (`input_features`, masks, attention) as generate kwargs. In
this transformers build those kwargs are not consumed by
`prepare_inputs_for_generation`; with them present, the model saw a 34-token
prompt. Passing only `input_ids` — with the audio features entering via the
KV/cache path — restores the real prompt (verified in-process on the same
slice WAV: prompt length 7,695 and 8 non-EOS generated tokens from real
speech). This empirically confirms the model receives the audio through the
cache path, consistent with the proven pilot/part1 runs.

**Attempt 2 (regression "fix" applied):** the fix was applied the wrong way —
audio features were dropped from the call entirely. The run ended `eos` after
2 generated tokens; the repetition monitor and the post-run analyzer flagged
this empty output as a loop (density-based thresholds are meaningless on a
2-token output), and the stop-on-loop gate halted the chain exactly as
designed. No faulty or empty output was presented as complete; both incident
outputs and their metadata are preserved privately under gitignored
`transcripts/incident-slice1-audio-dropped/` and `transcripts/incident-
slice1-empty/` (SHA-256 recorded, see below).

**Attempt 3 (verified in-process, NOT relaunched):** before any further
launch, the corrected call (`generate(**{**inputs, "max_new_tokens": 8})` —
full inputs including audio features, exactly the original pipeline's calling
convention) was tested in-process on the same slice WAV: prompt 7,695 tokens,
8 generated tokens, non-EOS, real speech. The user then directed a stop; the
chain was not relaunched. The correct fix for `infer_part.py` is to restore
`model.generate(**inputs, ...)` (all keys as returned by
`apply_transcription_request`) while keeping the new repetition monitoring;
this is a one-line revert to the proven calling convention plus the already-
tested monitor wiring — **not applied** (no code change without approval).

### Slice-retry outcome (statistics only)

| attempt | prompt tokens | generated | finish | loop gate | outcome |
|---|---|---|---|---|---|
| slice1, attempt 1 | 7,695 (audio dropped) | 35 | other | requested stop at 614 | invalid: silence transcript |
| slice1, attempt 2 | 7,695 (audio dropped) | 2 | eos | loop flag on empty output | invalid: empty output |
| slice1, attempt 3 | — in-process verify only — | 8 | — | — | prompt/audio path verified; no relaunch (user stop) |

- Supervisor across attempts: no breach (peak child-tree RSS ≤102.7 GiB <
  105 GiB ceiling; system free ≥37%; swap delta ≤3.14 GiB; disk ≥38.4 GiB).
- Original part1/part2 outputs untouched: part2 meta remains settled
  `truncated`/`max_tokens`; no settled file was overwritten.
- Raw slice1 outputs were preserved (private, gitignored), never edited:
  `transcripts/incident-slice1-audio-dropped/` (attempt 1, incl. its 10.18-min
  slice WAV, SHA-256 `d9679429f52f…`) and `transcripts/incident-slice1-empty/`
  (attempt 2).
- Model-free test suite: 49/49 passing (28 supervisor/pipeline, 13 rep-
  monitor, 8 slice-driver); the repetition monitor and stop-on-loop gates
  worked exactly as designed in both incidents.

### Open items requiring user decision

1. **Re-launch the slice chain** with the one-line calling-convention fix
   (`generate(**inputs)` — full inputs, proven convention) plus the existing
   monitoring. No other code changes; preflight guards unchanged.
2. **Investigate whether a loop at the very start of a slice is real**: the
   original part2 degenerated after a healthy prefix; a slice that loops from
   token ~600 may indicate the repetition tendency is content-dependent at
   the 1832 s region regardless of chunk size. Decision needed on whether to
   accept a loop-flagged slice as a valid negative result and move on, or
   treat it as a hard stop.
3. **Whether to still process part 3** under the same approved logic if/when
   slices succeed.

Status: **PARTIAL / HALTED** — no slice transcript produced; root cause of
both incidents identified and verified in-process; awaiting user decision.

## Part 2 slice retry — resumed and re-halted at the RSS ceiling (2026-11-11
## late night)

The user approved the calling-convention fix and a relaunch of the three
approved part2 slices (part 3 only if all pass). The fix was applied to
`infer_part.py` (`gen_inputs = dict(inputs)` — all processor inputs passed to
`generate()`, exactly the proven pilot/part1 convention) and is now protected
by a model-free AST regression test that fails on the buggy `input_ids`-only
pattern (mutation-verified: it fails when the bug is re-introduced, passes
after revert). Full suite: 51/51 model-free tests passing.

The relaunched supervised chain **stopped at the resource guard after 16 s**,
before any generation: the supervisor killed the child at sample 8 because
child-process-tree RSS reached **105.17 GiB, breaching the 105.0 GiB ceiling**
(`rc=-15`, SIGTERM, runlog confirms no transcript/meta was written and no
content was generated). This happened during model loading/weight movement
(the load path transiently holds ~100 GiB of CPU-resident weights; earlier
settled runs peaked at 100.8–103.6 GiB). No threshold was raised or disabled,
no retry was made, per the user's stop directive.

Key facts for the next decision:

- **The earlier "loop detected" on slice1 was a harness artifact, not a model
  failure.** Attempts 1–2 produced 35 and 2 tokens from a 34-token effective
  prompt (audio never reached the model); the "loop" flags came from the
  monitor/analyzer acting on outputs of a broken call, not from model
  repetition. No genuine model repetition has been observed on the slice.
- The RSS ceiling has been borderline from the start: observed peaks were
  62.2 (pilot, 5 min), 93.4 (part1), 100.8 (part2), 102.7/103.6 (slice
  incident metas), 105.17 (this launch, killed). The 105 GiB ceiling was set
  as an approved hard safeguard against a 128 GiB machine; the same model now
  brushes it during load. Options include raising the ceiling, reducing load-
  time RSS (e.g. sequential weight streaming), or abandoning the 30B speaker
  run — each changes the approved guard setup and needs user approval.
- The fix itself is verified correct in-process (prompt 7,695 tokens + 8 non-
  EOS tokens from real speech with full inputs on this slice WAV) and by the
  regression test; the remaining blocker is purely the resource guard.
- All prior artifacts are preserved: original part1/part2 outputs untouched
  (part2 settled `truncated`/`max_tokens`); incident archives intact and
  gitignored (`transcripts/incident-slice1-audio-dropped/`, `transcripts/
  incident-slice1-empty/`); no new transcript or meta was published by the
  killed launch.

Status: **HALTED at the resource guard** — no slice output; the model/retry
approach is verified sound; awaiting user decision on the RSS ceiling /
loading strategy before any further model run.

## Part 2 slice retry — 120 GiB ceiling approved and test resumed (2026-11-11)

The user approved raising the process-tree RSS ceiling to **120 GiB** and
retrying. Implemented in the harness (no other safeguards changed):

- `run_pipeline.py` GATES `rss_ceiling_gib`: 105.0 → **120.0**
- `supervisor.py` default `rss_free_frac`: 0.85 → **0.9375** (= 120/128), so
  the `min(85%-of-physical, explicit ceiling)` formula yields **exactly
  120 GiB** (the old 85% bound = 108.8 GiB would have clamped the explicit
  ceiling back down)
- Independent safeguards UNCHANGED: system memory-pressure warning (<15%
  free) / critical (<5% free) both still stop the run, swap-delta limit
  20 GiB, disk-free minimum 20 GiB, preflight launch gate (>=40% system free
  before launch, disk >=20 GiB), fail-closed monitor, no MPS safeguard
  touched.
- Model-free threshold tests added and passing (56/56 full suite, incl.
  `test_effective_ceiling_exactly_120_gib_logic`, boundary tests at
  119.5/120.5/121 GiB, and a test that all four independent safeguards still
  fire with RSS far below the ceiling).

Run status: resumed — part2 re-run as three equal ~610.8 s slices
(`max_new_tokens=8192` each), then original part3 if all three slices
complete without repetition/truncation. Local speaker labels only, no
cross-slice matching. No retry after a genuine repetition or guard breach.

**Update (2026-11-14, 11:45):** Resumed run (drive 7, after a harness
false-stop fix, see `transcripts/incident-slice1-false-stop-20261114/`)
reached **genuine repetition on part2-slice2**: live monitor stop at
generated token 2,603, confirmed by the post-run analyzer on the real
output (trigram 0.642, max-8gram 33, tag density 0.332, `loop_detected`).
Per the approved stop conditions the chain halted: **part2-slice1
completed clean (eos, no loop); slice2 looped (no retry); slice3 and
part3 not run.** Status: **HALTED at genuine repetition — by design, not
failure.**

| slice | tokens | finish | loop gate | outcome |
|---|---|---|---|---|
| part2-slice1 (1832.4–2443.2 s) | 2,659 | eos | none (analyzer: trigram 0.018, 8-gram 1, density 0.094) | **complete** |
| part2-slice2 (2443.2–3054.0 s) | 2,603 | other (monitor stop @2603) | analyzer: trigram 0.642, 8-gram 33, density 0.332 | **looped — halted, no retry** |
| part2-slice3 | — | — | — | not run (chain halted) |
| part3 | — | — | — | not run (condition "all slices clean" not met) |

Supervisors: no resource breach on any run (peak child-tree RSS
71.4/88.7 GiB < 120 GiB ceiling; system free ≥33%; swap delta ≤5.23 GiB
< 20; disk ≥67.6 GiB > 20).

Harness note: drive 6 (first post-ceiling launch) settled slice1 at 35
tokens with `finish=other`; root-caused as a `_RepStop` overcount bug
(fed the cumulative prefix each step; 630 = 35·36/2 tokens consumed),
NOT model degeneration. Fixed (tail-only feeding), regression-tested
model-free (61/61 suite), archived with evidence, then relaunched as
drive 7. All prior artifacts preserved untouched.
