# Track A2 and A3 implementation spec

Proposed, 2026-11-23. **Proceed with offline replay for Raw → Ultra and Inworld → Ultra. Offer both Fluid 8-bit recipes when its pinned runtime is available.** Raw → Ultra is the initial selection. This spec covers completed WAV clips and leaves live Café mode to A4.

## Diagram

![Live and replay execution modes](./track-a2-a3.svg)

## A1 decision

Inworld → Ultra improved Gemini-reference WER by 7.05 and 12.45 percentage points on the two +10 dB clips. Reference deletions fell from 51 to 41 and 40 to 38. At +5 dB WER improved by 1.13 and 7.79 points, but D had one additional deletion (35 → 36). D clean added two (27 → 29), and clean WER rose on both excerpts. The 20 s smoke test lost 1 of 52 **Raw Ultra transcript** words. There is no human ground truth in that test. [A1 values](../noise-2x2-20261123/results.json)

Inworld → Fluid improved +10 dB WER by 2.28 and 7.39 points against Raw Fluid, but on D its deletions rose from 43 to 49 and insertions from 10 to 18. Treat Fluid as a comparator. Some deltas sent with A1 use Raw Ultra as the baseline for Fluid. Compute frontend effects from paired rows with the same clip, noise condition and ASR. The JSON `delta_*_vs_raw_ultra_pp` fields use **clean** Raw Ultra as their baseline. Two excerpts from one meeting with synthetic babble and a Gemini transcript support offline comparison. No numerical preregistered pass threshold was located in the repository, and a guard requiring zero added reference deletions in every condition would fail. A4 needs a separate gate using human-checked foreground words on real target audio and live contention measurements.

## Execution boundary

- Add `replay_server.py` (`uv run python replay_server.py`, loopback port 8771 by default), `replay_worker.py` and `static/replay.html`. Link **Replay & Takes** from the live page and show the replay launch command there. Replay has its own page, HTTP service and storage. Import an existing `--save-audio` WAV or choose any compatible completed WAV. No automatic capture or changes to the live recording lifecycle.
- Add `replay_lock.py`. Use `fcntl.flock` on one fixed file in the user's `~/Library/Caches/transcription-local/` across ports and worktrees. Keep the lock file in place. `server.py` acquires a nonblocking shared lock before starting any live model/executor work and holds it for the process lifetime. `replay_server.py` and standalone workers acquire an exclusive lock before startup or inference, respectively. A busy lock exits with instructions to stop the other mode. The replay server passes its held descriptor to its worker, and the worker passes it to each runtime subprocess with `pass_fds`. Release by closing descriptors so a surviving child still holds the lock after a parent crash. Run children with explicit interpreters from the existing uv-managed environments so the descriptor reaches the process doing model work. Replay remains mutually exclusive with Stage 1 even while uploading or reviewing. This trades simultaneous use for protection from CPU and GPU contention within these entry points. Restart both modes under the new code when testing the interlock.
- There are **zero new WS messages**. `/ws` keeps binary 16 kHz mono Float32 PCM, inbound `{"type":"gate","gap":…}` and literal `stop`, and the existing outbound event arrays through `done`. Replay uses HTTP polling and its own worker. No changes to `Session`, live event producers or the Stage 1 executors.

## A2 worker contract

```sh
uv run python replay_worker.py --input /abs/audio_in.wav \
  --recipe inworld-ultra --out-dir /abs/new-take-dir
```

- Recipes are `raw-ultra`, `inworld-ultra`, `raw-fluid8`, `inworld-fluid8`. Input is an immutable RIFF WAV, mono PCM16 at 16 kHz, 1 frame to 2,880,000 frames (180 s). Reject invalid or truncated input. The output directory is private and new. The worker never reads from or writes to a live session.
- Reuse A1 settings in small per-runtime adapters. Ultra uses `selcukkubur/parakeet-ultra-mlx`, 120 s chunks and 15 s overlap. Fluid uses the official 8-bit MLX snapshot `aeb1d4e43487586b15d86c0a1dd4511e1cf6b7a0`, `clean_mode=False`, whole-file default and 15 s overlap setting. Inworld uses package `1.0.0`, checkpoint `voice-isolator-v1`, MPS/fp32, output at 16 kHz as PCM16. Verify matching input and output frame counts. Decode exactly the WAV served for that take. Use existing A1/demo/Fluid uv environments and local checkpoints. Missing prerequisites fail the selected recipe explicitly. No network downloads, model fallback or new live dependencies at runtime.
- For `raw-*`, write only `take.json`. For `inworld-*`, also write `isolated.wav`. Publish `take.json` atomically after the WAV and after validation. Process exits `0` on committed success, `2` for invalid arguments or input, `1` for other failures. Use short stderr diagnostics without transcript content. A failure leaves no published take. Intermediate files stay private and are cleaned after failure. Replay supervises the worker and its children as one process group, with a 300 s timeout and terminate/kill/reap on timeout or shutdown.
- The replay launcher adds internal `--lock-fd N`. The worker verifies that the inherited descriptor refers to the configured lock file and requires `LOCK_EX | LOCK_NB` on it before continuing. Without that argument it acquires the lock directly. The HTTP handlers generate all worker arguments from validated IDs and recipe enums.

```json
{
  "schema_version": 1,
  "recipe": "inworld-ultra",
  "input_sha256": "<hex digest of input WAV bytes>",
  "duration_ms": 20000,
  "models": {"frontend": "voice-isolator-v1@1.0.0/mps/fp32", "asr": "selcukkubur/parakeet-ultra-mlx"},
  "text": "Decoded transcript",
  "timing_ms": {"isolation": 3200, "decode": 110, "total": 4100},
  "isolated_wav": "isolated.wav"
}
```

`models.frontend` and `isolated_wav` are `null` for Raw, whose `isolation` is `0`. `models.asr` includes the actual snapshot revision where available and Fluid's bitness. All timing uses monotonic wall time. Stage counters cover inference including materialization (exclude model load). `total` includes validation, launches, model loads, inference and WAV writing through final JSON serialization/publication preparation. Label as offline processing time. RTF is `total / duration_ms`. Keep display text verbatim. Word timing and speaker labels are outside this contract.

## A3 HTTP and UI

All paths below use `/api/replay`. IDs are server-generated UUIDs. JSON errors use `{"error":"<stable_code>"}` and `Cache-Control: no-store` applies to replay data and audio. Serve only fixed artifacts looked up by ID. Bind to loopback, validate Host and same-origin writes, and render transcripts as text. Store WAVs, takes, pairs and votes under gitignored `transcripts/live-sessions/replay/` with user-only permissions. Keep successful takes immutable. Reload by ID, and mark interrupted `running` takes `failed` after restart.

| Method and path | Contract |
|---|---|
| `GET /config` | `200 {recipes: {recipe_id: {available: bool, reason: string|null}}}`. Probe configured local prerequisites without loading models. |
| `POST /clips` | Body `audio/wav`. Validate and save once as `audio_in.wav`. `201 {clip_id,duration_ms}`. Cap the request at 6 MiB. |
| `GET /clips/{clip_id}` | `200 {clip_id,duration_ms,take_ids}` in creation order. Resume a clip via `/replay?clip=<clip_id>`. |
| `GET /clips/{clip_id}/audio` | Raw `audio/wav`. Use range-capable file responses for audio routes. |
| `POST /takes` | JSON `{clip_id,recipe}`. `202 {take_id,status:"running"}`. One active job globally, no queue. `409 busy` or `409 recipe_unavailable`. |
| `GET /takes/{take_id}` | `200 {take_id,clip_id,recipe,status,result,error}`. Status is `running`, `done` or `failed`; `result` is the A2 document on success, `error` is a stable code on failure, otherwise `null`. |
| `GET /takes/{take_id}/audio` | Audio submitted to ASR, from the clip or that take's `isolated.wav`. |
| `POST /comparisons` | `{left_take_id,right_take_id,blind}`. Distinct, completed takes of the same clip. `201 {comparison_id}`. For blind pairs, randomly assign and persist A/B order at creation. |
| `GET /comparisons/{id}` | Normal or voted response contains `{comparison_id,blind,vote,sides,diff,counts}`, where `sides` is keyed by `A` and `B` with `{take_id,recipe,text,timing_ms}`. Before a blind vote, return only `{comparison_id,blind:true,vote:null,sides:{A:{text},B:{text}}}`. |
| `GET /comparisons/{id}/audio/{side}` | `side` is `A` or `B`. Serve the WAV used for that side via the opaque comparison URL with a neutral filename. |
| `POST /comparisons/{id}/vote` | `{choice:"A"|"B"|"tie"}` for a blind pair. First vote persists atomically and returns `200` with the revealed comparison. Repeated identical vote returns the same result; a different second vote returns `409 already_voted`. |

Use `400 invalid_request` for malformed input, `404 not_found` for absent IDs/audio, `413 clip_too_large`, `415 unsupported_media_type` and `422 invalid_wav` or `422 invalid_pair`. Use `GET /takes/{id}` every 500 ms while running and stop polling on terminal state. Persist the active take IDs in the current page so an HTTP error or file selection change cannot surface an old result as a new clip's take.

- Two selectors labeled **Front end** (Raw / Inworld) and **ASR** (Ultra / Fluid 8-bit), **Run take**, and a list of completed takes for the loaded clip. Select two takes for **Compare** or **Blind A/B**. Disable unavailable recipe combinations with a reason. Display progress, errors and offline total, isolation, decode and RTF on completed takes.
- Default to Raw as A in normal Raw/Inworld comparisons. Include an inline raw player and isolated playback when available, with a shared playback position when switching. Use the audio that each take decoded. `/replay?comparison=<comparison_id>` opens a dedicated blind A/B view with neutral audio controls and choices **A**, **B**, **Tie**. A/B order survives reload. Hide take picker, recipe labels, diff direction and timing until the vote. This masks identities in the reviewer UI. An operator who already inspected the takes may recognize them.
- For normal or revealed comparisons, reuse `combine.norm_tokens` and `rapidfuzz` word edit operations. Run `Levenshtein.editops(A,B)` and return `diff` as an ordered array of `{op:"equal"|"replace"|"delete"|"insert",a:string|null,b:string|null}`. Return `counts` as `{removed,added,replaced,a_words,b_words}`. Show original transcripts and side-by-side aligned word changes. Label deletions **Words missing vs A** and show `removed / a_words` (percentage unavailable for empty A). Substitutions have their own count. The comparison uses transcript-to-transcript counts, so it makes no claim about foreground loss or WER without a reference. Prefer a Raw take of the same ASR as A when testing isolation.

## Acceptance

- First add model-free worker tests using stub adapters for all four recipes, invalid and truncated WAVs, byte-preserved raw input, matching isolated frames, result schema and timing, subprocess failure/timeout and atomic publication. Use a subprocess interlock test in both acquisition orders and after a parent dies with a still-running adapter.
- Add aiohttp tests with a stub worker for upload limits/validation, path isolation, one-job admission, state and audio routes, malformed/stale/invalid IDs, restart recovery and recipe availability. Test directional diff counts, empty transcript handling, same-clip pair enforcement, blind payload/audio masking with stable order, and vote idempotency.
- Before editing Stage 1, capture the existing live test suite and file-replay baseline. After the change compare live `stats`/arrival timings using the same fixture/settings, and verify starting replay under active Stage 1 fails before any worker starts. On Mac, smoke-test Raw and Inworld Ultra using one saved clip, then Fluid if provisioned. Verify the review page at 1024×768 with `agent-browser` using synthetic/demo text and keep the final screenshot alongside the implementation in the experiment directory.
