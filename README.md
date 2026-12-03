# transcription-local

**Private, local speech-to-text with real-time speaker separation — no cloud uploads, no API bills.**

![Three speakers around one microphone, processed privately on a local laptop into three color-coded speaker transcript lanes](./docs/readme-hero.jpg)

Turn meetings, live microphone dictation, or multi-speaker room recordings into speaker-attributed transcripts **100% locally** on Apple Silicon (with CPU/VPS feasibility benchmarks included).

---

## Why This Exists

Cloud transcription is convenient, but uploading private meetings or everyday desk dictation to external APIs is often a non-starter for privacy, legal, or cost reasons.

Local speech-to-text now handles fast, mixed **German + English** speech surprisingly well. The missing piece for real meetings and noisy rooms was **knowing who said what** — cleanly, locally, and without needing a giant server GPU or one microphone per person.

## What You Get

- **Standalone CLI ([`cgint/diarscribe`](https://github.com/cgint/diarscribe)):** Want just the clean offline Parakeet Ultra + Nemotron-3-Diarization pipeline as a simple CLI (`md` / `txt` / `json`)? It has been extracted to its own repository.
- **Live per-speaker lanes in your browser:** Speak into one mic (or play a file) and watch each person's words appear in their own column in ~1 second.
- **Voice priming:** Give it a short clip of your own voice once so your lane is named from the very first word — no awkward *"Hi, my name is..."* intro.
- **"Only-me" dictation mode:** Hide other people in the room (and next-room bleed) to get a clean single-column transcript of only your words.
- **Offline speaker-timeline demo builder:** Turn any recording into a self-contained HTML player and 720p MP4 video with animated speaker bars and highlighted words.
- **Reproducible benchmarks:** Every model comparison and experiment in this repo is backed by runnable code, pinned `uv` lockfiles, and real 91-minute meeting measurements.

---

## Quick Start

All Python environments are managed with **[uv](https://docs.astral.sh/uv/)** (isolated per experiment; no global `pip install`).

```sh
# 1. Check prerequisites (uv, ffmpeg, Apple Silicon) & sync the isolated venv
./scripts/init.sh

# 2. Verify everything works locally (no model downloads needed)
./scripts/init.sh test

# 3. Start Live Speaker Lanes (downloads models on first run)
./scripts/init.sh live
# Open http://127.0.0.1:8770 in your browser (mic or audio file mode)
```

Optional extras:
- `./scripts/init.sh vad` — downloads `silero_vad.onnx` (~2 MB, MIT) for pause-rule paragraph formatting
- `./scripts/init.sh live --prime Me=path/to/clip.wav` — pin your enrolled voice to a named lane
- `./scripts/init.sh live --prime-dir transcripts/voices --only-me` — start in single-column dictation view
- `./scripts/init.sh live --save-audio ../../transcripts/live-sessions` — save session audio & timelines for replay

See [experiments/live-20261116/README.md](experiments/live-20261116/README.md) for all flags and voice enrollment (`enroll.py`), or [experiments/demo-20261118/README.md](experiments/demo-20261118/README.md) to render an offline MP4 demo video.

---

## Concept & Data Flow

### High-Level Concept: Two Specialized Local Models

Instead of asking one giant model to transcribe *and* track speakers at the same time, we run two lightweight, specialized models in parallel on the same 16 kHz mono audio stream, then combine their outputs by time overlap:

![High-level two-stream concept](./docs/readme-concept.svg)

Why this works so well:
1. **Swap either side independently:** Upgrade the speech-to-text model without touching speaker tracking, or vice versa.
2. **Source layers stay untouched:** Raw audio, transcribed words, and speaker timelines stay separate — views like **Only-Me** or **Replay & Takes** filter or compare recipes without mutating the original recording.
3. **One core, offline and live:** The exact same two-model idea powers the 91-minute offline pipeline, the demo-video builder, and the live browser prototype.

### Live Data Flow: From Microphone to Speaker Lanes

In the live prototype (`experiments/live-20261116/`), the browser streams audio over WebSocket to a local Python server where a single dedicated MLX worker thread runs both models:

![Live streaming data flow](./docs/readme-dataflow.svg)

Step by step:
1. **Capture (`index.html`):** Browser `AudioWorklet` (or file playback) sends 16 kHz mono PCM frames over WebSocket to `server.py`.
2. **Sliding-window ASR (every 0.5 s):** The server decodes the **last 10 seconds** with Parakeet Ultra and commits words once two consecutive passes agree (**LocalAgreement-2**), giving a median text delay of **~1.0 s**.
3. **Streaming diarization:** Nemotron-3-Diarization tracks active speakers continuously (~0.8 s delay). If `--prime NAME=clip.wav` is set, the enrolled voice clip pre-warms the diarizer so your voice stays pinned to a fixed slot from second zero.
4. **Loudness gate & neighbour rescue:** Words >35 dB quieter than the session's foreground speech are routed to a grey **Background / unclear** lane (stopping faint next-room speech from polluting your transcript). Words *above* the gate that briefly lack a speaker label at turn start inherit their immediate neighbour's speaker.
5. **Views & Workbench:** Watch multi-column **Speaker Lanes** (with live level strip and mel spectrogram), switch to single-column **Only-Me** dictation (`?only=me`), or compare recipes side-by-side with blind A/B in **Replay & Takes** (`replay.html`).

---

## Repository Map

| Path | What's inside |
| --- | --- |
| [scripts/init.sh](scripts/init.sh) | One-command setup, test runner, and live server launcher |
| [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) | Living status log of all tested models, experiments, and decisions |
| [docs/local-speech-models.md](docs/local-speech-models.md) | Model research & benchmarks (Parakeet Ultra/v3, Nemotron 30B, Rumble-2-Flash, Fluid Speech Pro, diarization) |
| [docs/live-lanes.md](docs/live-lanes.md) | Full design & measurement log for the live prototype (loudness gate, voice priming, Only-Me, LLM overlay eval) |
| [docs/combine-experiment.md](docs/combine-experiment.md) | Two-model alignment experiments & human spot-check methodology |
| [docs/docker-vps-gap-analysis.md](docs/docker-vps-gap-analysis.md) | Running the pipeline on a 2-core x86 CPU VPS via Docker / `NeMo-Speech.cpp` |
| [experiments/](experiments/README.md) | Reproducible experiment code, lockfiles (`uv.lock`), tests, and stats-only result JSONs |
| [bin/transcribe](bin/transcribe) | Local CLI wrapper + tests in [tests/test_transcribe.sh](tests/test_transcribe.sh) |
| [ISA.md](ISA.md) & [AGENTS.md](AGENTS.md) | Ideal-state criteria and agent-pairing workflow notes (kept for transparency) |

---

## Comparisons & Key Findings

All results below were measured on real recordings (a 91-minute 3-speaker German/English meeting plus live desk-mic sessions), not synthetic benchmarks.

### What Worked Best

- **Two small models beat one 30B model:** Parakeet Ultra + NVIDIA Nemotron-3-Diarization (100M) processed 91 minutes of audio in **~2 minutes** (~1.4 GiB RAM) and streamed live at **~1 s delay** on Apple Silicon. By contrast, a 30B end-to-end speaker-attributed model needed ~100 GiB RAM (BF16) or looped on long audio (4-bit) with worse word accuracy.
- **Parakeet Ultra (MLX) won our STT comparison:** `selcukkubur/parakeet-ultra-mlx` beat Parakeet v3, beat Rumble-2-Flash (0.5B), and tied Fluid Speech Pro (0.63B) while running **1.8× faster** in a single runtime.
- **Global speaker separation held across 91 minutes (including overlaps):** Nemotron-3-Diarization matched human-checked labels on **12/12 spot-check clips** and reached **~98% word-level speaker agreement** in live streaming mode.
- **Near-live works on a 2-core x86 VPS:** Using CPU GGUFs (`NeMo-Speech.cpp`), Parakeet v3 + Nemotron-3-Diarization ran together at 57% of real time (~10–13 s batches, 97.7% speaker agreement).

### What We Tested and *Did Not* Adopt (and Why)

- **Local LLM post-correction overlays (Qwen3.5-9B / 4B / 2B):** Even with strict guardrails (≤3-word replacements, similarity checks, domain term lists), the LLM broke as many valid words as it fixed — mostly by rewriting natural Austrian/German dialect into standard German.
- **Voice isolation as an always-on ASR preprocessor:** `inworld/voice-isolator` (64M) helped strongly in synthetic +10 dB babble noise, but deleted a few real foreground words on clean speech (and an earlier isolator removed 28.5% of real words). Useful as an opt-in noisy-room tool, not an unconditional front-end.
- **Neural turn-taking (Kuroko) over simple pause rules:** Did not beat basic VAD + pause thresholds on our measured tasks; kept only as an opt-in experimental flag.

---

> **Privacy note:** No private audio recordings, voice clips, or meeting transcripts are committed to this repository (all live in gitignored `transcripts/` and `models/`). All benchmark numbers are stats-only summaries.

## License

[MIT](LICENSE)
