# Local Speech Models — Research Notes

Date: 2026-11-11 (revised after review)
Status: Research artifact — verified against primary sources. Marked **unknown** where evidence is absent. No WER speculation; only measured numbers from cited sources.

## 1. Model identity: correct names, distinct models

These are separate models with distinct licenses, capabilities, and runtimes. Do not conflate them.

| Model | Publisher | Architecture | Languages | Diarization | License |
|---|---|---|---|---|---|
| **Parakeet TDT 0.6B v3** | NVIDIA | FastConformer + TDT transducer | 25 European | None (timestamps only) | CC-BY-4.0 |
| **Parakeet Ultra** | Moondream (post-trained v3) | Same as v3 + VAD head | 25 European | None (timestamps only) | CC-BY-4.0 |
| **Nemotron 3.5 ASR Streaming 0.6B** | NVIDIA | Cache-aware FastConformer-RNNT | 32 supported locales (40 in tokenizer) | None (ASR only) | openmdw-1.1 |
| **Nemotron 3 Diarization** | NVIDIA | Sortformer-derived | Language-agnostic | Yes (up to 8 speakers) | openmdw-1.1 |
| **Multitalker Parakeet Streaming 0.6B v1** | NVIDIA | FastConformer-RNNT + speaker kernels | English-oriented | Requires external diarizer | nvidia-open-model-license |
| **Nemotron 3.5 Transcribe 30B-A4B** | NVIDIA | 34B total / ~4.3B active SLM | 40 (card text) | Speaker-attributed transcription (card text) | openmdw-1.1 |

### 1.1 Nemotron 3.5 ASR Streaming 0.6B

- HF ID: `nvidia/nemotron-3.5-asr-streaming-0.6b`.
- 600M parameters, cache-aware FastConformer-RNNT.
- 32 supported language-locales (19 transcription-ready + 13 broad-coverage). Tokenizer recognizes 40; 8 are adaptation-ready and need fine-tuning.
- German (de-DE) is in the supported list. FLEURS de WER (Q8_0, transcribe.cpp measurement): **10.33%**.
- Punctuation, capitalization, language prompting, optional automatic language detection.
- Offline path (1.12 s) and chunked streaming (runtime-selectable) both supported.
- No practical per-call length limit per the transcribe.cpp model doc (`max_audio_ms == 0`; the encoder's positional encoding is recomputed per call and the RNN-T transducer has no decoder context window). Practical limits on very long recordings are untested.
- transcribe.cpp supports this model (Metal, CUDA, Vulkan, CPU backends). GGUF formats: F32, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M.
- License: `openmdw-1.1`.
- Sources: [HF API](https://huggingface.co/api/models/nvidia/nemotron-3.5-asr-streaming-0.6b), [transcribe.cpp model doc](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/nemotron-3.5-asr-streaming-0.6b.md), [transcribe.cpp README](https://github.com/handy-computer/transcribe.cpp).

### 1.2 Parakeet TDT 0.6B v3 (NVIDIA)

- HF ID: `nvidia/parakeet-tdt-0.6b-v3`. 600M parameters.
- 25 European languages: Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, Ukrainian.
- Punctuation, capitalization, timestamps. Offline model. Not streaming.
- License: CC-BY-4.0.
- Source: [HF model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3).

### 1.3 Parakeet Ultra (Moondream)

- HF ID: `moondream/parakeet-ultra`.
- Moondream's post-trained derivative of NVIDIA Parakeet TDT 0.6B v3.
- Same architecture, tokenizer, frontend, size, languages as v3. Drop-in GGUF replacement.
- Moondream addition: small voice-activity head for long-audio segmentation (≤ 30 s segments). This VAD is **not** present in v3.
- Not a streaming model. No translation.
- WER (English, 7 test sets): 5.80% (v3: 6.26%).
- WER (FLEURS, 25 languages): 9.55% (v3: 11.62%, Redux: 10.56%).
- WER (TED-LIUM 3, 11 talks): 1.94% (v3: 2.71%, Redux: 2.51%).
- License: CC-BY-4.0.
- Runtime: Moondream Photon (Python) uses upstream weights (not GGUF). Moondream blog documents MPS for Redux and CUDA for Ultra; **Ultra on MPS is not documented**.
- transcribe.cpp supports Parakeet Ultra GGUF (F32, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M). WER 1.80% on LibriSpeech test-clean (C++ F32, matches Moondream Photon reference).
- **MLX with timestamps (tested 2026-11-18):** the community ports `selcukkubur/parakeet-ultra-mlx` and `beshkenadze/parakeet-ultra-mlx-fp16` load in our pinned mlx-audio with the v3 loader and give token timestamps. Full meeting vs Gemini: 27.4 %, the same as Hex Ultra and 1.1 pp better than v3 (CI includes 0). 91 min decode in 24 s. See `experiments/ultra-mlx-20261118/README.md`.
- Sources: [Moondream blog post](https://moondream.ai/blog/introducing-parakeet-redux-and-ultra), [transcribe.cpp model doc](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/parakeet-ultra.md), [Hex THIRD_PARTY_NOTICES](https://github.com/anomalyco/hex/blob/dev/THIRD_PARTY_NOTICES.md).

### 1.4 Nemotron 3 Diarization

- HF ID: `nvidia/Nemotron-3-Diarization`.
- 100M parameters, Sortformer-derived. Up to 8 speakers. Streaming and offline.
- Pipeline tag: `voice-activity-detection` (outputs speaker activity, not words).
- License: `openmdw-1.1`.
- Library: NeMo.
- Sources: [HF model card](https://huggingface.co/nvidia/Nemotron-3-Diarization), [HF API](https://huggingface.co/api/models/nvidia/Nemotron-3-Diarization).

### 1.5 Multitalker Parakeet Streaming 0.6B v1

- HF ID: `nvidia/multitalker-parakeet-streaming-0.6b-v1`.
- 600M parameters, FastConformer-RNNT.
- Streaming multitalker ASR. Takes diarization outputs as **external information** (not bundled).
- Speaker kernels injected into Fast-Conformer encoder for speaker adaptation.
- English-oriented (training datasets: AMI, Fisher, NOTSOFAR1, MMLPC, VoxPopuli, Common Voice, etc.). No explicit language list in model card tags.
- License: `nvidia-open-model-license`.
- DIHARD III eval DER: 13.24% (1–4 speakers, with overlap, collar 0.0 s).
- Sources: [HF model card](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1), [HF API](https://huggingface.co/api/models/nvidia/multitalker-parakeet-streaming-0.6b-v1).

### 1.6 Nemotron 3.5 Transcribe 30B-A4B

- HF ID: `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`.
- 34B total / ~4.3B active parameters. Offline.
- Card states **40 languages** (metadata language list has 40 codes; the card's language support matrix confirms both German (de) and English (en) with multispeaker ASR supported).
- Card text: "NVIDIA developed this Speech-Augmented Language Model (SALM) for multilingual transcription, speech translation, contextual transcription, **speaker-attributed transcription**, rich transcription, timestamp prediction, language identification, and audio question answering."
- Speaker-attributed transcription is a built-in capability: the card documents a prompt pattern ("Put speaker tags `<spk:0>` `<spk:1>` … on the transcription") and reports a Multi-speaker ASR mean cpWER of 15.80 on AMI, CALLHOME, Mixer 6, and NOTSOFAR-1 full sessions.
- Base model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.
- Checkpoints: BF16, FP8, NVFP4.
- Deployment: 1× H100 80 GB (per card).
- License: `openmdw-1.1`.
- Apple Silicon test (2026-11-11): local BF16 checkpoint ran twice on MPS with Transformers in an isolated uv environment on a 128 GiB Mac; the 20-second outputs were byte-identical. The second generation took 13.18 s excluding load; sampled process RSS peaked at 83.5 GiB and the process-reported high-water mark was 96.9 GiB. The first run's monitor failed; the repeat used a corrected supervisor. Long-form operation and accuracy remain unverified.
- Sources: [HF API](https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), [30B model card README](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B).

### 1.7 Rumble-2-Flash (Reson8) — tested 2026-11-18: **ties Parakeet v3, worse than Parakeet Ultra**

- [Model card](https://huggingface.co/Reson8/Rumble-2-Flash), Apache-2.0, published 2026-10-14. 0.5B, `Qwen3ASRForConditionalGeneration`
  (audio encoder + 14-layer Qwen3 decoder, vocab 99,630), 45 languages incl. German, ~1 GB bf16.
- Options (chat-template control tokens): `language`, `filler` (default off), `verbatim` (on), `digits` (on). No word timestamps from the decoder.
- **Vendor numbers (not measured by us):** Open ASR Leaderboard v1.16.1, English avg 6.60 % WER (AMI 9.24 %); German FLEURS 4.77 %,
  Common Voice 6.28 %. Claimed strengths: accents, crosstalk, phone calls, noise.
- Code, commands and method: `experiments/rumble-20261118/` (README, `results.json`). Private outputs in `transcripts/test-ot-rumble-*`.

**Runtimes on this Mac (M4 Max)**

| Runtime | Result |
|---|---|
| Pinned mlx-audio (`qwen3_asr`), weights as downloaded | Loads **silently** with **0 / 457 keys matched** (HF v5 key names differ) → random weights, garbage. No error is raised. |
| Pinned mlx-audio + key remap (`convert_mlx.py`) | **Works** (457 / 457). Prompt ids identical to the HF template; EOS resolved correctly; never hit the token cap. |
| Transformers 5.23 + torch 2.15, MPS, bf16 | **Works unchanged** (`AutoModelForMultimodalLM`); within 0.5 pp WER of the MLX path (bf16 numerics). |
| vLLM | not tried |

**Accuracy vs the Gemini reference** (fillers dropped, same normalisation/alignment as the Parakeet numbers; reference is model output)

| Test | Parakeet v3 | Rumble-2-Flash |
|---|---|---|
| **Full meeting, 91.6 min, 13,066 ref words**, 30 s chunks | Ultra (Hex) **27.4 %** · v3 **28.5 %** | forced German **29.0 %**, auto **28.8 %** (German detected in 183/183 chunks) |
| Paired difference vs v3 (50-block bootstrap) | — | +0.55 pp, CI95 [−1.3, +2.6] (German); +0.30 pp [−1.4, +2.0] (auto) → **tie** (Rumble better in 19–20 blocks, v3 in 26–28) |
| Paired difference vs Ultra | — | +1.6 pp, CI95 [+0.8, +2.6] (German); +1.4 pp [+0.6, +2.3] (auto) → **Ultra significantly better** (Rumble better in 15–17 blocks, Ultra in 29–31) |
| Full meeting, fillers kept in ref and hyp (`filler=true` for Rumble) | Ultra 28.1 % · v3 29.3 % | 29.5 % |
| Excerpt M 85:00–88:00 (440 words) | 29.6 % (standalone clip) · 36.6 % (full-file window) · documented offline 35.4 %, Ultra 29.9 %, live 32.9–35.9 % | 35.2 % (de, 30 s) · 37.7 % (auto) · 33.9 % (single 180 s pass) · 36.8 % (10 s windows) |
| Excerpt D 10:30–12:00 (257 words) | 33.9 % (clip = `demo.json` words) · 35.8 % (full-file window) | 35.8 % (de, 30 s) · 36.2 % (auto) · 38.1 % (single 90 s pass) · 34.2 % (10 s windows) |

- Excerpts have ±3 pp run-to-run/config noise (the same v3 model spans 29.6–36.6 % on M depending on chunking); only the full-meeting
  comparison is significant. The documented v3 35.4 % on M was **not** reproduced exactly. The excerpt reference spans are derived from the v3 timeline (slight bias towards v3).
- Auto vs forced German: no meaningful difference (full: 28.8 vs 29.0 %). `filler=true`: no gain. `digits=false`: neutral on M (34.1 %), worse on D (38.9 %). Default settings are fine.
- Long single passes can drop words (excerpt D: 53 deletions vs 30 with 30 s chunks; M: no effect) → keep inputs ≤ 30 s.
- Error profile on the full meeting (S / D / I): Rumble 1842 / 730 / 1223; v3 1705 / 1031 / 986; Ultra 1690 / 716 / 1175. Rumble substitutes more but
  deletes far fewer words than v3 (v3 drops short utterances and utterance tails).
- Per reference word vs v3: Rumble right where v3 is wrong in 926 cases, the reverse in 748 (both right 9,582, both wrong 1,810) — Rumble matches
  more reference words (80.4 % vs 79.1 %) but its extra insertions cost the same in WER. Versus Ultra: 657 / 809.
  Rumble gets more short back-channels ("ja": 35 vs 8 cases vs v3), utterance tails, and spellings that follow written convention (product names, "noch mal")
  where v3 spells phonetically. v3/Ultra are better on colloquial/dialect material: the Austrian particle "eh" is dropped by Rumble (25–26 cases, the largest
  single loss), and Rumble sometimes rewrites colloquial phrasing into more standard but wrong words.
  Concrete examples: private `transcripts/test-ot-rumble-examples-{v3,ultra}.md` (not committed).
  Oracle (word right in at least one of Rumble and v3): 86.1 % of reference words — a combination idea, untested.
- **CTC head (greedy, encoder only):** 48.6 % on the full meeting (excerpts 52 %) — far too inaccurate as text.

**Timestamps (decides live/demo use)**

| Source | Word timing vs Parakeet v3 word starts (agreement, not ground truth) | Speed |
|---|---|---|
| CTC head frames (13 fps) | full meeting, 7,516 matching words: median \|Δ\| 63 ms, p95 0.23 s, 92 % within 0.2 s | RTF 0.0017 (9 s for 91 min), RSS 1.5 GB |
| mlx-audio `Qwen3-ForcedAligner-0.6B-8bit` on Rumble's decoder text (German) | 10,593 matching words: median \|Δ\| 70 ms, p95 0.40 s, 86 % within 0.2 s | RTF 0.0064 (35 s for 91 min), RSS 1.6 GB |

So word timestamps **are obtainable offline** (forced aligner, or CTC timings mapped onto the decoder words); not tested: live streaming with either.

**Speed (MLX path, M4 Max)**: load 1.2 s warm (4.5 s cold); 91 min decoded in 98 s → RTF 0.018 (0.012–0.033 for 90–180 s excerpts; a 10 s window ≈ 0.2–0.3 s);
process RSS 1.4 GB (excerpt) / 2.2 GB (whole-meeting run); Transformers/MPS RTF 0.018–0.020, RSS ~0.7 GB.
Contention: the run log recorded matching GPU processes (`mlx_lm` evaluation by another agent) for the first excerpt runs (RTF 0.063–0.065) and the CTC excerpt run; the other runs (e.g. the full-meeting MLX runs) logged none. The aligner, 10 s, 5 s and torch runs were not logged. Speed numbers are indicative; WER is unaffected. RSS is process maxrss and may exclude Metal memory.

**Verdict**
- **Text source (replace Parakeet Ultra / Hex):** no. Ultra is 1.4–1.6 pp better (CI excludes 0) and needs no second model.
- **Live and demo (Parakeet v3 today):** no reason to switch. Accuracy ties (+0.3…0.55 pp, CI includes 0); Rumble has no native word timestamps, so it needs
  the forced aligner (median 70 ms vs v3, RTF 0.006) on top, plus a LocalAgreement scheme for streaming. Speed itself would be fine (≈ 0.2–0.3 s per 10 s window).
- Possible niche, untested: second opinion for back-channels/short utterances (Rumble deletes far fewer words than v3; see oracle above).

### 1.8 Haku Kikiwake (shershah1024) — language ID, **not adopted; no fit for goal 1 or 2** (assessed 2026-11-19, paper only)

Spoken-language identification (LID), not ASR and not diarization despite the name (kikiwake = "telling sounds apart"). Cut of EmbeddingGemma 2 audio encoder (layers 0–7, 203M params) + two heads → one of 96 languages; 52 verified (92.7 % on 3,560 never-trained clips). Sizes: 205 MB int8 PyTorch (0.33 s per 1.5 s clip, 8-thread server CPU) and 189 MB Core ML (~19 ms per 1.5 s clip on M1 Neural Engine). Apache-2.0, but the weights are modified Gemma → Gemma Prohibited Use Policy applies. v1.0, single maintainer, n=130 head-to-head table.

- **Fit:** none for goal 1 (no transcription) or goal 2 (no speaker separation). Only plausible niche here: a near-free per-utterance language tag for live lanes / demo HTML, or language-conditional routing/correction prompts. Not a current need — Parakeet Ultra/v3 already handle the mixed German/English speech directly.
- **Caveats if ever used:** English is **not** among the 52 verified languages (German is, 90 % worst source); English/Hindi/Russian scored 20/30 in its own 1.5 s spot test. Tested on read speech, video and parliament audio only — no meetings, phone calls, singing. Hindi/Urdu share one label; close relatives confusable.
- **Verdict:** bookmark as the best tiny local LID found so far (NE cost on ANE); revisit only if language tagging/routing becomes a requirement.

### 1.9 Fluid Speech Pro (FluidVoice) — tested 2026-11-22: **ties Parakeet Ultra, not adopted**

[Reference model](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro) · [official MLX version](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-mlx) · [FluidVoice app](https://github.com/altic-dev/FluidVoice). 0.63B FastConformer-TDT, built on Parakeet TDT v3 and Moondream Parakeet Ultra; 25 European languages including German; CC-BY-4.0. The app code is separately GPLv3; its optional Fluid Intelligence cleanup is not the ASR model and is outside this evaluation.

- **Vendor-reported accuracy:** Open ASR 6.06 % average WER and URGENT24 noisy-speech WER 9.83 % (v3 11.52 %); multilingual German 3.76 % (v3 4.12 %), FLEURS German greedy 3.52 % (v3 4.18 %). “#2 open” is a launch-time ranking, not a permanent property. The English leaderboard uses the NeMo reference with 4-beam decoding and clean mode only for SPGISpeech, so those numbers are not directly transferable to our greedy Apple runtime or Austrian meeting.
- **Independent English check (Typd, M3 Pro, Core ML, 2026-11-17):** 955 public clips: Fluid 2.97 % vs Ultra 3.05 %; 10 dB babble subset: 2.40 % vs 2.61 %. This is a small Ultra improvement, not evidence for Austrian German or a real café. [Method and results](https://gettypd.app/blog/fluid-speech-pro/).
- **Architecture/export trap:** Fluid adds one block between subsampling and the first Conformer layer. Transformers and GGUF exports omit it; official MLX/Core ML/ONNX include it. Do not benchmark an incomplete export as Fluid Speech Pro.
- **Best local route:** official `FluidVoice-Labs/fluid-speech-pro-mlx` through its strict `fluid_speech_mlx.py` loader and `parakeet-mlx`; 8-bit weights 751 MB (fp32 2.52 GB), greedy decoding, sentence/token timestamps, long-file chunking. Offline only: the extra block looks ahead, so `transcribe_stream` is unsupported. The 622 MiB app download is the separate Core ML artifact. Clean mode edits fillers/repetitions and must be off for the verbatim comparison.
- **Local test (official 8-bit MLX, `clean_mode=False`, snapshot `aeb1d4e`, 120 s / 15 s, 2026-11-22):** isolated uv env (`parakeet-mlx` + the snapshot's vendored `fluid_speech_mlx.py`); the frozen Ultra MLX output, Gemini-reference normalization and paired block bootstrap from §1.7.
  - **20-s determinism passed** (same text + tokens, monotonic timestamps in 0–20.5 s).
  - **91.6-min Austrian German/English meeting vs Gemini ref: 27.17 %** (S 1,668 / D 739 / I 1,143) vs Ultra MLX **27.40 %** (S 1,684 / D 701 / I 1,195); paired 50-block Δ **−0.23 pp**, 95% CI **[−0.70, +0.24] pp** (25/20/5 blocks) — **statistical tie**. vs v3 28.49 % (−1.32 pp, CI [−2.85, +0.27]).
  - Per-ref-word Ultra is 22 ahead (254 Ultra-only vs 232 Fluid-only right); Fluid's edge is insertions only (−52) with +38 more deletions and 52 vs 43 deletion runs ≥3 words. Dialect preserved (`eh` 31 vs 32, `halt` 30 vs 32, `gell` 4 vs 4 vs Ultra MLX). Word-start timestamps equivalent (12,529 matched words: median 0 ms, p95 80 ms, mean −3.2 ms, 99.60 % within 200 ms); seams equivalent (26 vs 23 gaps >2 s; 6 vs 8 adjacent dups).
  - Speed/memory: load 0.56 s, decode 43.05 s (RTF 0.0078, **1.79× slower** than Ultra MLX's 24.1 s), peak RSS 1,645 MB, MLX peak 3,169 MB (matched Ultra RSS not re-measured).
  - The live server uses offline 10-s windows (not `transcribe_stream`), so offline-only does not strictly rule out live; but Fluid requires `parakeet-mlx` + the vendored `fluid_speech_mlx.py` (no Hex GGUF / `mlx-audio` drop-in).
  - The **pre-registered blind-listening tie-breaker was eligible** (upper CI +0.24 ≤ +0.30 pp) and **deliberately skipped** as a cost/benefit stop: a ≤0.7 pp tie does not justify a second runtime. **Noise remains untested locally.** Revisit only for a real noisy-speech need or a drop-in export with the extra block. Full numbers: `experiments/fluid-mlx-20261122/results.json`. See `experiments/fluid-mlx-20261122/README.md`.

## 2. Diarization — what it is and which models provide it

ASR answers "what words were spoken?" Diarization answers "which anonymous speaker spoke when?" These are separate concerns.

- Parakeet's word timestamps are **not** diarization. A plain Parakeet transcript does not determine who spoke.
- `nvidia/Nemotron-3-Diarization` (100M, Sortformer, up to 8 speakers) is a dedicated diarization model. It is language-agnostic and can be combined with any ASR model in a pipeline.
- `nvidia/multitalker-parakeet-streaming-0.6b-v1` requires external diarization output as input. It does not bundle a diarizer.
- `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` is a speech-augmented language model whose card explicitly lists speaker-attributed transcription as a task, with a documented prompt pattern and a reported Multi-speaker ASR mean cpWER of 15.80. This is a built-in capability, not a separate diarization component.
- Diarization output is session-local anonymous identity (`speaker_0`, `speaker_1`). Mapping those labels to real-world identities may require enrollment, but it is not a universal requirement — some systems can resolve identity from context or a prior speaker set.
- Nemotron 3 Diarization is language-agnostic in the sense that it outputs speaker activity rather than words; its accuracy across languages and accents is untested in this session.

## 3. German / English — comparative accuracy (measured only)

| Model | German (de) WER | English WER | Test set | Source |
|---|---|---|---|---|
| Nemotron 3.5 ASR Streaming 0.6B | **10.33%** (Q8_0) | 7.91% (en-US, 1.12 s, LangID) / 3.05% (LibriSpeech test-clean Q8_0) | FLEURS / LibriSpeech | [transcribe.cpp doc](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/nemotron-3.5-asr-streaming-0.6b.md) |
| Parakeet TDT v3 | **Unknown** — not extracted | 6.26% avg (7 English test sets) | Moondream eval | [Moondream blog](https://moondream.ai/blog/introducing-parakeet-redux-and-ultra) |
| Parakeet Ultra (Moondream) | **4.58%** (de, FLEURS Q8_0) | 5.80% avg (7 English test sets) / 1.80% (LibriSpeech test-clean F32) / 4.26% (en, FLEURS Q8_0) | Moondream eval / transcribe.cpp | [Moondream blog](https://moondream.ai/blog/introducing-parakeet-redux-and-ultra), [transcribe.cpp doc](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/parakeet-ultra.md) |
| Rumble-2-Flash (Reson8, 0.5B) | **4.77%** FLEURS, 6.28% Common Voice (vendor-reported) | 6.60% avg Open ASR Leaderboard (AMI 9.24%), vendor-reported | Open ASR Leaderboard v1.16.1 | [model card](https://huggingface.co/Reson8/Rumble-2-Flash). Own meeting test (91 min, vs Gemini ref): 29.0 % vs Parakeet v3 28.5 % (tie) and Ultra 27.4 % — §1.7 |
| Multitalker Parakeet v1 | English-oriented | English WER not extracted | DIHARD III | [HF model card](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1) |

German is explicitly listed in the Nemotron 3.5 ASR supported locales and in Parakeet TDT v3's 25-language coverage. Parakeet Ultra's German FLEURS WER (4.58%) is verified from the transcribe.cpp model doc.

## 4. Runtimes and local execution

| Model | Runtime | Format | CPU | GPU |
|---|---|---|---|---|
| Parakeet TDT v3 / Ultra | transcribe.cpp | GGUF | Yes | Yes (CUDA, Metal, Vulkan) |
| Parakeet Ultra | Moondream Photon (Python) | Upstream weights (not GGUF) | **Unknown** | CUDA (Ultra) |
| Nemotron 3.5 ASR | transcribe.cpp | GGUF | Yes | Yes (CUDA, Metal, Vulkan) |
| Nemotron 3 Diarization | NeMo | safetensors, GGUF | **Unknown** | Yes (CUDA) |
| Multitalker Parakeet v1 | transcribe.cpp | GGUF | Yes | Yes (CUDA, Metal, Vulkan) |
| Rumble-2-Flash | mlx-audio (needs key remap) / Transformers on MPS | safetensors bf16 | not tested | Yes (MLX, MPS), measured 2026-11-18 |
| Nemotron 3.5 Transcribe 30B | Transformers | BF16 | Yes, 20-s test on MPS | H100 80 GB (card example) |

- transcribe.cpp supports Metal on Apple Silicon (auto-enabled). Both Parakeet Ultra and Nemotron 3.5 ASR have GGUF variants available for transcribe.cpp.
- Moondream Photon uses upstream model weights, not GGUF. The Moondream blog documents MPS for Parakeet Redux and CUDA for Parakeet Ultra; **Ultra on MPS is not documented**.
- Hex downloads `parakeet-ultra-Q8_0.gguf` (740 MB) from `huggingface.co/handy-computer/parakeet-ultra-gguf`. Hex does not ship weights; it downloads on demand.
- Parakeet Ultra's VAD head is built into the GGUF — no separate VAD model needed for long-file segmentation. This is a Moondream addition, not present in v3.

## 5. Long files

- **Parakeet Ultra:** Built-in VAD head (Moondream addition, not in v3) segments at pauses into ≤ 30 s chunks. Segment boundaries differ from v3 on long files.
- **Nemotron 3.5 ASR Streaming:** No practical per-call length limit per the transcribe.cpp model doc. True streaming (80–1120 ms chunks) also supported. Practical limits on very long recordings are untested.
- **Nemotron 3.5 Transcribe 30B:** Up to 1-hour recordings. 65,536-token context.
- **Multitalker Parakeet v1:** Streaming model. Long files handled by streaming.

## 6. Licensing summary

| Model | License | Key terms |
|---|---|---|
| Parakeet TDT v3 | CC-BY-4.0 | Attribution required. Commercial use permitted. |
| Parakeet Ultra (Moondream) | CC-BY-4.0 | Inherits v3 license. Attribution to both Moondream and NVIDIA. |
| Nemotron 3.5 ASR | openmdw-1.1 | https://openmdw.ai/license/1-1/ |
| Nemotron 3 Diarization | openmdw-1.1 | Same as above. |
| Multitalker Parakeet v1 | nvidia-open-model-license | https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/ |
| Nemotron 3.5 Transcribe 30B | openmdw-1.1 | Same as above. |

## 7. Local evidence (this machine)

Hex model directory: `~/Library/Application Support/hex/models`

| File | Size | Status |
|---|---|---|
| `parakeet-ultra-Q8_0.gguf` | 740 MB | Complete, `.verified.json` present |
| `parakeet-tdt-0.6b-v3-Q8_0.gguf.partial` | 199 MB | **Partial download — incomplete** |
| `parakeet-unified-en-0.6b-Q8_0.gguf` | 731 MB | Complete, `.verified.json` present |
| `silero-vad-v6.2-F32.gguf` | 1.2 MB | Complete, `.verified.json` present (separate VAD model) |

Note: A `.partial` file exists for Parakeet TDT v3 (199 MB); its state (interrupted, in-progress, or abandoned) is not determined from the filename alone. The complete Parakeet Ultra Q8_0 is present. A `.verified.json` receipt is present alongside the Ultra and unified-en files; the receipt's presence is noted, but its checksum was not independently re-verified in this session. Hex model selection is a UI setting, not inferable from the receipt alone.

`bin/transcribe` pins `parakeet_ultra` explicitly (`--model`) rather than relying on `hex transcribe`'s own default ("the selected model", a mutable Hex app-level setting), so the tool's model identity is stable regardless of what the Hex app is set to use. Verified live: `hex model list` shows `parakeet_ultra` selected, and `~/Library/Application Support/hex/settings.json` has `transcription.model: parakeet_ultra`.

## 8. Open questions and unperformed tests

- [ ] Parakeet TDT v3 German WER — not extracted from any source in this session (Ultra's de FLEURS WER of 4.58% is verified from the transcribe.cpp doc).
- [ ] Nemotron 3 Diarization CPU viability (100M) — untested.
- [x] Standalone diarizer on this Mac: **ran 2026-11-16** — Nemotron-3-Diarization
  via mlx-audio (rev 92decb7), full 91 min in 38.6 s, peak RSS 1.4 GiB, 3 main
  speakers; see `docs/combine-experiment.md` (experiment C).
  Before that (session audit 2026-11-16): never run.
  No session loaded or inferred with `nvidia/Nemotron-3-Diarization` or
  Sortformer; weights are not downloaded; no OOM tied to a diarizer exists.
  Memory incidents so far are all the 30B Transcribe model (see
  `docs/quality-comparison.md`). mlx-audio rev 92decb7 (pinned env) *contains*
  `mlx_audio/vad/models/nemotron_diarization` and Sortformer code (read, not
  executed) — the most direct route to try.
- [x] Independent diarizer that *did* run (2026-11-16): sherpa-onnx
  (pyannote segmentation 3.0 + WeSpeaker ResNet34), CPU, full 91 min in
  260 s, no memory issue — used as speaker reference in
  `docs/combine-experiment.md` (`experiments/combine-20261116/spkref/`).
- [ ] Practical pipeline: Nemotron 3 Diarization + Parakeet Ultra for local speaker-attributed transcription — untested.
- [x] Nemotron 3.5 Transcribe 30B BF16 on Apple Silicon — 20-s MPS test succeeded; long-form use and accuracy remain unverified.
- [ ] Multitalker Parakeet v1 language support beyond English — no explicit language list in card tags; **hypothesis** it is English-oriented based on training datasets, but not confirmed.
- [ ] Local inference tests with any of these models — **none performed** in this session.

- **Two-speaker overlap candidate (2026-11-20, untested locally).** [FastDialogueSidon](https://github.com/higurashi-ai/FastDialogueSidon) separates and restores two speakers from 16 kHz mono audio in windows up to 120 s. Released backends use NVIDIA GPUs. Evaluate first on known two-speaker overlaps, checking recovered words and speaker leakage against the original audio. Track identity across windows remains an evaluation question. [Haru-4B](https://blog.higurashi.ai/melte/haru4b/) uses this separator for training data and exposes conversational response generation in its release.

## 9. Source list

1. [HF API: nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/api/models/nvidia/nemotron-3.5-asr-streaming-0.6b) — model metadata, license, language tags, FLEURS WER.
2. [HF API: nvidia/Nemotron-3-Diarization](https://huggingface.co/api/models/nvidia/Nemotron-3-Diarization) — model metadata, openmdw-1.1 license.
3. [HF API: nvidia/multitalker-parakeet-streaming-0.6b-v1](https://huggingface.co/api/models/nvidia/multitalker-parakeet-streaming-0.6b-v1) — model metadata, nvidia-open-model-license, DIHARD III DER.
4. [HF API: nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) — model metadata, openmdw-1.1 license, 40 languages, speaker-attributed transcription (card text), H100 80 GB deployment.
5. [Moondream blog: Introducing Parakeet Redux and Parakeet Ultra](https://moondream.ai/blog/introducing-parakeet-redux-and-ultra) — WER comparison, VAD segmentation, MPS for Redux / CUDA for Ultra.
6. [transcribe.cpp: Nemotron 3.5 ASR model doc](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/nemotron-3.5-asr-streaming-0.6b.md) — GGUF variants, FLEURS de WER 10.33%, Metal support, no length limit (max_audio_ms == 0).
7. [transcribe.cpp: Parakeet Ultra model doc](https://github.com/handy-computer/transcribe.cpp/blob/main/docs/models/parakeet-ultra.md) — GGUF variants, long-form segmentation, license, runtime, FLEURS de WER 4.58%.
8. [transcribe.cpp README](https://github.com/handy-computer/transcribe.cpp) — model family list, Metal on Apple Silicon.
9. [Hex THIRD_PARTY_NOTICES](https://github.com/anomalyco/hex/blob/dev/THIRD_PARTY_NOTICES.md) — Parakeet Ultra provenance (Moondream → handy-computer GGUF → Hex).
10. [NVIDIA Parakeet TDT 0.6B v3 model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) — 25-language coverage, CC-BY-4.0.
