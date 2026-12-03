# Speaker demo: recording → offline HTML page → MP4

> **Extracted (2026-12-03):** The combined Parakeet Ultra + Nemotron-3-Diarization pipeline (`analyse.py` and the core attribution logic) has been extracted to its own standalone public repository: **[`cgint/diarscribe`](https://github.com/cgint/diarscribe)** (local checkout: `~/dev/diarscribe`). `make_demo.sh` now delegates ASR + diarization to `diarscribe` and keeps only the HTML/MP4 demo renderer here.

Built 2026-11-18. Turns **any recording** (+ optional start/end, + optional names file) into

1. **`demo.html`** — one self-contained offline page (audio embedded, no network): audio player, one timeline row per speaker (coloured bars, overlaps = simultaneous bars), a vertical playhead synced with playback, speaker chips that light up while that speaker is detected, and the full text in speaker colours (current word highlighted, auto-scroll). Click on the timeline (or on a word) seeks.
2. **`demo.mp4`** — the same page rendered deterministically to 1280×720 / 25 fps video with the excerpt's audio.

Not a live installation: everything is computed offline first; the page only plays back.

## Diagram

![pipeline](./pipeline.svg)

## Run it

```bash
# from the repo root; needs ffmpeg + ffprobe (PATH or /opt/homebrew/bin) and uv. First run builds the pinned env (mlx-audio @ git 92decb7).
TITLE="Team call demo" \
experiments/demo-20261118/make_demo.sh INPUT START END OUTDIR [names.json]

# examples
experiments/demo-20261118/make_demo.sh ~/rec/call.m4a 630 720 transcripts/demo/call-1030-1200 names.json   # 10:30–12:00
experiments/demo-20261118/make_demo.sh ~/rec/short.wav 0 - transcripts/demo/short                          # whole file, default names
VIDEO=0 experiments/demo-20261118/make_demo.sh ...                                                        # page only
```

- `START`/`END`: seconds or `[h:]m:s` (`10:30`); `0` / `-` = from beginning / to the end.
- `INPUT`: anything ffmpeg reads (wav, m4a, mp4, …). Cut once from the original: `cut.wav` (16 kHz mono, for the models) and `audio.m4a` (AAC 64 kbps, page + video audio).
- Env: `TITLE` (page title), `VIDEO=0` (skip MP4), `FPS` (default 25).
- **Swapping the recording = rerunning the same command with a different INPUT/OUTDIR. No code change.**
- Keep `OUTDIR` under `transcripts/demo/` (gitignored — outputs contain audio, text, names).

### Names file (optional)

JSON, names in order of **first appearance in the excerpt** (speaker 1 = first one who speaks):

```json
["Alice", "Bob", "Carol"]
```

or `{"1": "Alice", "3": "Carol"}` (missing → `Speaker k`). Speaker ids come from a fresh diarization run, so they differ per excerpt. Workflow: run once without names → watch/listen → write the names file → rerun (~1 min for 90 s; analysis alone ≈ 5 s). Optional help: `check_accuracy.py ... --ref-names ... --write-names` derives the list from a reference diarization (see below).

### Outputs (in OUTDIR)

`audio.m4a`, `diarscribe.json`, `demo.json` (speakers, segments, words; times relative to the excerpt start), `demo.html` (~0.5 MB per minute, mostly audio), `demo.mp4`.

### Single steps (same env: `uv run --project experiments/demo-20261118 python …`)

| Step | Command |
|---|---|
| analysis | delegated to `diarscribe INPUT -f json -o diarscribe.json` (`https://github.com/cgint/diarscribe`) |
| page | `build_page.py demo.json audio.m4a demo.html [--title T]` |
| video | `render_video.py demo.html audio.m4a demo.mp4 [--fps 25 --width 1280 --height 720 --limit 5]` |
| accuracy vs. a reference diarization | `check_accuracy.py demo.json REF.json --offset SECONDS` |
| tests | `uv run --project experiments/demo-20261118 pytest experiments/demo-20261118 -q` |

Page tweak without re-analysis: edit `page_template.html` → rerun `build_page.py` + `render_video.py`. The page exposes `window.renderAt(t)` (pure function of time) which the renderer steps frame by frame — so the video never depends on real-time playback.

## How it works (decisions)

- **Text**: Parakeet Ultra (default since 2026-11-18; MLX port `selcukkubur/parakeet-ultra-mlx`, `ASR=v3` for the old model) via mlx-audio (word timestamps from token timings; 120 s chunks, 15 s overlap). Full meeting: Ultra 27.4 % vs v3 28.5 % against Gemini. On the 90 s demo excerpt both score 33.9 %, with 19 differing passages.
- **Speakers**: Nemotron-3-Diarization offline via mlx-audio (threshold 0.5). Raw ids renumbered by first appearance; speakers with < 1 s total speech are dropped as spurious.
- **Context for diarization** (`CONTEXT`, default 300 s): the diarizer runs on the excerpt plus up to 300 s before/after (cut from the original input), then segments are cropped to the excerpt. Reason: on the bare 90 s excerpt it did not know Alice's voice well enough and filed a short "Ja" under a new, dropped slot (2026-11-18, user-reported). `CONTEXT=0` = excerpt only.
- **Word → speaker** (in this order):
  1. **First half of the word only** (≥ 0.1 s): Parakeet word ends run into the next pause (e.g. "Ja." 12.96–13.44 s, while the speech ended at about 13.05 s).
  2. **Largest overlap** with a kept speaker. On a tie, the previous word's speaker wins. Overlapping speech then no longer chops one sentence into alternating 1-word turns.
  3. **Kept speaker with the highest diarizer probability** inside the word (≥ 0.05). This covers words whose segment belonged to a dropped slot.
  4. **Nearest segment** within 1 s; otherwise grey `?`.
- **Page display only**: same-speaker gaps < 0.3 s are bridged in the bars / "speaking" chips.
- **Video**: headless Chromium (Playwright; falls back to any build cached in `~/Library/Caches/ms-playwright`, otherwise `uv run playwright install chromium-headless-shell`) → PNG frames → ffmpeg libx264 CRF 18 + AAC.
- Env: python 3.11, `mlx==0.32.4`, mlx-audio pinned like `experiments/live-20261116/`, plus playwright. MLX runs one process at a time.

## Test run (private 3-person meeting, 630–720 s)

Output: `transcripts/demo/meeting-630-720/` (`demo.html`, `demo.mp4`, `screenshot.png`; private). It was made before the attribution fixes.

**Ultra (2026-11-18): `transcripts/demo/meeting-630-720-ultra/`.** The same as v2 but with Parakeet Ultra text; page only. Speaker results unchanged ("Ja." is Alice's).

**v2 (2026-11-18): `transcripts/demo/meeting-630-720-v2/`.** Page only; the video was not re-rendered.
- Context 300 s plus the word rules above.
- Agreement with the global run: 96.5 % / 95.9 % (was 95.9 % / 95.3 %).
- 4 of 241 words changed speaker:
  - "Ja." (12.96 s) went from Speaker B to Alice. The user had reported it as Alice's.
  - "verkehren", "Modell", "um" (31–36 s) went from Speaker A to Alice. The 0:30–0:40 sentence now reads as Alice's; Speaker A's short overlapping bits stay in the bars. Not yet human-checked.

First run:

- 241 words, 3 speakers (a 4th raw id was dropped as < 1 s), 45 segments; analysis ≈ 5 s warm, whole `make_demo.sh` ≈ 65 s (video 59 s for 2250 frames).
- Speaker timeline vs. the global (whole-meeting) diarization run (agreement with another model run, not accuracy), same excerpt: identical active-speaker set in **95.9 %** of all 50 ms frames, **95.3 %** of frames where either side has speech; per-speaker IoU 0.99 / 0.91 / 0.94. (Not human-checked; the global run is a reference, not ground truth.)
- Same excerpt from the compressed original (`m4a`, `10:30 12:00`): 240 words, 3 speakers, 96.3 % / 95.8 % agreement. Whole-file form (`0 -`) tested; rerun gives identical `segments`/`words`.
- Video: duration 90.00 s = excerpt; audio cross-correlated against `cut.wav`: lag 0 ms.

## Known limits

- Text = Parakeet Ultra; errors (dialect, terms such as "Quen 3" for "Qwen 3") are still visible in the demo. No punctuation/case post-processing beyond the model's.
- Diarization model handles **up to 8 speakers** (model card; `num_speakers: 8`; benchmarked mostly on 1–4, tested here with 3); overlap detection is good on the test meeting but each *word* gets only one speaker; in overlap the previous speaker keeps the word (tie rule), so short overlapping interjections are visible in the bars but not as words.
- ASR words and diarization boundaries are independent; a word can be highlighted a moment before/after its chip lights up.
- Names are by first-appearance order, no voice identification.
- Apple-silicon only (MLX). Long inputs (> ~10 min) work for analysis but the timeline gets dense and the page/video grow linearly; not tuned for it.
- Playwright pin (`>=1.58,<1.60`) wants Chromium 1217 by default; on this machine the cached 1208 headless shell is used through the fallback.
