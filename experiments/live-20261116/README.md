# Live Speaker Lanes (prototype, 2026-11-16)

Browser page: record the microphone (or play a file) and watch per-speaker
lanes fill in real time. Everything runs locally.

```sh
cd experiments/live-20261116
uv sync                       # pinned: mlx 0.32.4, mlx-audio @ 92decb7, aiohttp
uv run python server.py       # first start downloads Parakeet Ultra (MLX port; `--asr v3` for the old model) + Nemotron-3-Diarization (+ models/*.onnx, see below)
open http://127.0.0.1:8770
```

- Diarization: Nemotron-3-Diarization streaming (`--preset low` default, ~1 s; `ultra_low` ~0.3 s).
- Text: Parakeet Ultra (default since 2026-11-18, `--asr ultra|v3`), last 10 s re-decoded every 0.5 s; words committed when two
  consecutive decodes agree (LocalAgreement-2), forced after 4 s.
- Names: self-introductions ("Ich bin …", "Mein Name ist …", "I'm …") in a speaker's
  first 40 words; click a lane title to rename.
- Opt-in diagnosis: `--save-audio ../../transcripts/live-sessions` (gitignored) keeps each session's audio + words.
- **Own-voice priming (opt-in, 2026-11-18; `--prime NAME=clip.wav` repeatable, `--prime-dir DIR`):** each session first feeds the stored clip(s)
  through the diarizer (never to the speech-to-text), so your lane is titled from the start (small "primed" mark) and nobody has to say
  "my name is". **Own voice only** (a voice clip is biometric data; `transcripts/voices/` is gitignored). Without the flags nothing changes.
  ```sh
  # once: build the private pair (me.wav + me.json {"name": ...}) from a saved session of yours, or from a fresh 20-30 s recording, and check it
  uv run python enroll.py build --name YOURNAME --session ../../transcripts/live-sessions/live-YYYYMMDD-HHMMSS --speaker 0
  uv run python enroll.py build --name YOURNAME --wav my-recording.m4a            # normal mic gain, only you, 20-30 s of normal speaking
  # every time
  uv run python server.py --prime-dir ../../transcripts/voices --save-audio ../../transcripts/live-sessions
  ```
  The server refuses to start (and refuses a session) if a clip does not get its own slot or the enrollment check refuses it. Enrollment check, numbers and limits:
  `docs/live-lanes.md` → "Own-voice priming wired". Code: `voices.py` (pure), `enroll.py`, `clip_review.py` (listen to a clip with the diarizer's speaker timeline), `verify_priming.py`; tests `test_voices.py`, `test_server_priming.py`.
- **Only-me switch for dictation (2026-11-18; needs priming):** one pipeline, two views. The page shows an "Only me" toggle (only if a voice is primed): all lanes, or ONE text
  column with just the primed voice's words (paragraph per turn, "Copy text", downloaded transcript = my words only; other voices, TV and background are counted
  as "ignored N words", never shown; the "being attributed…" strip is hidden because it carries every voice's partial text). `?only=me` opens the page in that view; without a primed voice it shows an error, never all lanes.
  ```sh
  uv run python server.py --prime-dir ../../transcripts/voices --only-me [NAME] [--only-me-no-fills]   # page opens in only-me view; refuses to start without a primed voice
  uv run python sim_client.py WAV START END --only-me --out me.md      # the same dictation text from a file (me.json has every word with its `me` flag)
  ```
  A word is mine iff the final label is my primed slot (neighbour-rule fills inside my turn count; `--only-me-no-fills` = strict). Rules, trade-off and numbers:
  `docs/live-lanes.md` → "Only-me switch (dictation)". Code: `only_me.py` (pure), `verify_only_me.py` (scorer), `test_only_me.py`.
- Words with no active speaker go to a grey "Background / unclear" lane (not in the downloaded transcript).
- **Turn-taking signal** (`--turns off|pause|kuroko`; default `pause` if `models/silero_vad.onnx` exists, else `off`; 2026-11-18, results in `docs/live-lanes.md`):
  Silero VAD + timing rules (`pause`) give a turn strip under the level strip, one paragraph per turn
  (a backchannel does not split the holder's lane) and quiet turn-start words ("Er") joining the speaker taking the floor.
  `kuroko` adds the Kuroko model (claim/hold lines, backchannel marks ○ ↩, suspicious speaker-change marks ◇ —
  **experimental, no measured benefit yet**). `--flush [PAUSE_S]` commits pending words at room pauses (default 0.5 s; meeting excerpt: median text delay
  1.20 → 1.02 s, p95 4.17 → 3.56 s, text vs offline decode 25.6 → 25.1 % differing words; one excerpt only, off by default). `--turns off` = previous behaviour.
  Needs two gitignored files in `models/` (the server says so if missing):
  ```sh
  mkdir -p models && cd models
  curl -LO https://huggingface.co/cloud0day3/kuroko/resolve/main/onnx/kuroko-stream.onnx   # Apache-2.0, 31 MB
  curl -LO https://huggingface.co/cloud0day3/kuroko/resolve/main/onnx/silero_vad.onnx      # MIT, 2 MB
  ```
- Offline evaluation of the turn signal: `eval_turns.py` (diar → run → report/compare), `run_modes.sh`, `review_turns.py`.
- Test without a mic: `uv run python sim_client.py WAV START END [--speed N] [--out x.md]`.
- Tests: `uv run --group dev python -m pytest -q -p no:cacheprovider` (76 collected, 3 skipped: incl. 21 for overlay/corrector, 10 for only-me).

- **LLM correction overlays (2026-11-18, evaluated, not adopted — not wired into the server):** `overlay.py` (append-only versioned
  overlay records, projection, guard; pure), `corrector.py` (async HTTP client to an OpenAI-compatible LLM server), `eval_llm.py`
  (replay of saved live words through the same code, scored against the Gemini reference), `gemini_span.py`, `summarize_llm.py`,
  `review_list.py`, `run_llm_eval.sh` / `run_ladder.sh` / `run_contention.sh`, `context/terms-repo.txt`. Rules and results:
  `docs/live-lanes.md` → "LLM correction overlays". Reproduce (needs the private slices under `transcripts/`):
  ```sh
  mlx_lm.server --model mlx-community/Qwen3.5-9B-4bit --port 8780 &      # then stop it when done
  uv run python eval_llm.py --model mlx-community/Qwen3.5-9B-4bit --label q9b --context none --excerpts M,D
  uv run python summarize_llm.py q9b q4b q2b
  ```

Results: `docs/live-lanes.md`.
