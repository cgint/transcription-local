# Docker on the x86 VPS — gap analysis

Status (2026-11-17): **measured on the VPS** — near-live STT + speakers fit
in 2 cores (see Results); word-by-word live does not.
Decisions (user, 2026-11-16): the user's own VPS counts as *local* (no
third-party API; G7 resolved). The measurement run was **authorised
2026-11-17** ("test the core audio STT … on the VPS in a container" — no UI,
HTTPS or WebSocket yet).
Sources: read-only host check (`ssh <vps>`), three research agents (primary
sources where possible), our own code. Items marked *(unverified)* are
judgment or secondary sources.

## Verdict

- **Containerising the app is easy. Running it on this VPS is not "out of the
  box": the models run, but MLX has no fast x86 CPU path.** The ASR and the
  diarizer need a different runtime. The *models* can stay.
- The part to decide by measurement: whether 2 CPU cores can carry ASR and
  diarization at real time at the same time. Estimates say borderline; no
  published x86 numbers exist for these models in this setup.

## Diagram

![Today vs target](./docker-vps-gap-analysis.svg)

## Target host (checked read-only 2026-11-16)

| | |
|---|---|
| CPU | 4 vCPU AMD EPYC-Milan 2.0 GHz, AVX2 + FMA, **no AVX-512**, no GPU |
| Memory | 7.7 GiB total, ~4.7 GiB available, **no swap** |
| OS / Docker | Ubuntu 24.04, kernel 6.8, Docker 29.9 + compose 5.7, cgroup v2 (CPU/memory limits work) |
| Neighbours | ~15 production containers (largest 626 MiB), load average ~0.1 |
| Ingress | `nginx-https` (443) + `nginx-http` (80) containers, shared `proxy-network` |

Realistic budget for us: **≤ 2 cores, ≤ 3 GiB** (hard limits so neighbours are safe).

## Gaps

| # | Gap | Evidence | Needed |
|---|---|---|---|
| G1 | **MLX on x86 CPU is far too slow** | MLX 0.32.4 Linux CPU: fp32 matmul via netlib reference BLAS (single-thread), bf16/fp16 via scalar loops (SIMD width 1), no AVX kernels. Our ASR re-decode costs ~152 GFLOP every 0.5 s plus ~100 GFLOP per diarizer step; 2 AVX2 cores peak at ~128 GFLOP/s even with ideal kernels | Do not run the current MLX stack on the VPS. It *would* start (`mlx[cpu]` extra, drop one GPU line) but misses real time by ~100× *(estimate; no measurement)* |
| G2 | **ASR runtime** | Parakeet v3 has an int8 ONNX route in sherpa-onnx (Apache-2.0, 4 MB x86 wheel); NVIDIA Nemotron 3.5 ASR Streaming 0.6B int8 is a native streaming model (German supported, worse German accuracy: FLEURS-de ~8.3–9.8 % vs 5.04 % for Parakeet v3). No German CPU timing exists for either | Replace `mlx_audio` ASR. Option 1 (target): sherpa-onnx + Nemotron streaming (compute scales with new audio only, no re-decode logic). Option 2 (fallback, keeps validated German): sherpa-onnx + Parakeet v3 int8, re-decode only a trimmed 3–5 s window every ~1 s. **The 10 s / 0.5 s scheme costs ~20× audio length and must not be ported unchanged** |
| G3 | **Diarizer runtime** | Same weights run on CPU via **NeMo-Speech.cpp** (NVIDIA, Apache-2.0, official Q8_0 GGUF 102 MiB, C API for streaming PCM, ~10 MB tarball) or community ONNX step graphs (137 ms per 0.72 s step in one report, 1.08 GB RSS). Estimate for 2 vCPUs at "low" preset: RTF 0.7–1.0 *(unverified)* | Replace `mlx_audio` diarizer by a thin ctypes wrapper that outputs per-frame probabilities into `SpeakerTrack` (already runtime-agnostic). Keep the model: it is the only one validated by ear; every alternative (sherpa-onnx, pyannote, diart, Sortformer v2, FASTDIAR) is unvalidated for German live use, and sherpa-onnx measured worse in our test |
| G4 | **Code assumes Metal** | `server.py:31` `mx.new_stream(mx.gpu)` throws without a GPU build; ASR and diarizer calls are MLX-specific | Put ASR and diarizer behind two small adapters (`feed(pcm) -> words` / `feed(pcm) -> frame probs`); MLX stays one backend, the CPU runtime is another. `live_core.py` has no MLX code and keeps its 14 tests |
| G5 | **Shared host, no swap** | 4.7 GiB free; MLX path alone would need ~3–3.5 GiB *(estimate)* | `--cpus=2 --memory=3g --memory-swap=3g`, restart policy, run first off-peak; ONNX int8 ASR file 622 MB + diarizer 102 MiB fits |
| G6 | **Mic needs HTTPS** | Browsers allow the microphone only on `localhost` or HTTPS. Our server has **no authentication**, binds 127.0.0.1, and stores audio with `--save-audio` | New site in the existing `nginx-https` (TLS, WebSocket upgrade, large idle timeout) + auth (basic auth or SSO) + no host port published; saving off by default; `ws://` → `wss://` |
| G7 | **Privacy rule C1 ("fully local")** | Audio would travel Mac → VPS | **Resolved:** own VPS is acceptable (user-controlled host, no third-party API, no cloud model). Keep: auth in front, `--save-audio` off by default |
| G8 | **Image build and models** | uv-locked deps with a git-pinned `mlx-audio` (needs `git` in build stage); models are downloaded from Hugging Face at first start (Parakeet 2.4 GiB, diarizer 189 MiB) | Multi-stage `python:3.11-slim-bookworm` (glibc ≥ 2.35 required by the MLX wheels, 2.36 ok); models baked into the image or a mounted volume; build per platform (`linux/amd64`). On the Mac, Docker cannot reach Metal, so a Mac container would also be CPU-only *(general knowledge, unverified here)* |
| G9 | **Quality re-validation** | New runtime = new numbers | Acceptance gate for any swap: the 12-clip by-ear review and the live-vs-offline agreement (98 % baseline) on the same meeting; compare text with the current MLX transcript and speaker frames with the MLX output |
| G10 | **Licenses** | Parakeet CC-BY-4.0 (attribution), Nemotron diarization / ASR OpenMDW-1.1 (commercial use stated; read text), sherpa-onnx and NeMo-Speech.cpp Apache-2.0 | Add attribution notice to the image; avoid DiariZen (non-commercial weights) |

## Options at a glance

| Option | ASR | Diarizer | Change size | Main risk |
|---|---|---|---|---|
| **P1 (recommended to measure first)** | sherpa-onnx + Parakeet v3 int8, trimmed re-decode | NeMo-Speech.cpp Q8 GGUF | adapters + two wrappers | compute on 2 cores; delay 2–3.5 s |
| P2 | sherpa-onnx + Nemotron 3.5 streaming int8 | NeMo-Speech.cpp | P1 + new ASR loop (deletes committer) | German accuracy |
| P3 | same as P1 | ONNX Runtime step graph (community export) | P1 + cache code | unofficial export |
| P4 | keep MLX | keep MLX | none | does not run in real time on the VPS |
| P5 | none on VPS | none on VPS | VPS only proxies | needs another inference host (the Mac) |

## Measurement run 2026-11-17 — rules fixed before results

Setup: throwaway containers on `<vps>`, `--cpuset-cpus` = 2 cores,
`--memory=3g --memory-swap=3g`, `--rm`, no ports, not on `proxy-network`;
audio mounted read-only and deleted afterwards. Runtimes: NeMo-Speech.cpp
v0.3.0 x86_64 CPU (sha256-verified) and sherpa-onnx 2.0.1. Scoring on the Mac.

Clips: meeting 85:00–88:00 (3 speakers, German; baselines vs Gemini span:
live 32.9 %, offline Parakeet v3 35.4 %, Parakeet Ultra 29.9 %) and the
two-person DE/EN live session (2026-11-16).

Pass/fail (decided before running):
- **ASR alone:** streaming RTF ≤ 0.5 on 2 threads; or, for Parakeet v3
  offline windows, cost of a 4 s window × 1 decode/s ≤ 0.5 core.
- **Diarizer alone** (official Q8 GGUF, v3 *streaming* preset): p99 step
  time ≤ 70 % of its step interval on 1–2 threads.
- **Both concurrently on the same 2 cores:** both keep up with 1× audio
  (RTF < 1 each, no growing backlog), RSS ≤ 3 GiB.
- **Text:** WER vs the Gemini span within ~3 pp of the Mac live result
  (32.9 %); word timestamps present.
- If ASR passes but the concurrent run fails → more cores or lighter
  diarizer geometry, decided with the user.

### Results (2026-11-17)

**Verdict: the core STT + speaker pipeline runs in a container on the VPS
within 2 vCPUs — as *near-live* (batches of ~10 s), not word-by-word live.**

Rule accounting (honest): **the rules as written are not met** — they named
the live configurations (diarizer `v3-streaming` p99 steps; a 4 s window
re-decoded every second, which the 5 s timing of 1.24 s already fails).
The near-live configuration below was chosen **after** seeing those
failures; it passes the concurrent, RAM and text rules.
One runtime does everything: **NeMo-Speech.cpp v0.3.0** (NVIDIA, x86 CPU
build, AVX2/FMA + int8 kernels confirmed by disassembly, no AVX-512) with
the official Q8_0 GGUFs of Parakeet TDT v3 (ASR) and Nemotron-3-Diarization.

All runs: 2 pinned cores, 3 GiB cap. Speed = audio seconds per wall second.

| Component (alone) | Setting | Speed | Rule |
|---|---|---|---|
| Diarizer | `v3-streaming` preset (live, ~1 s labels) | 1.1× (2 cores busy) | ✗ fail |
| Diarizer | chunk 1.4 s / 2.9 s / 5.1 s (meeting, 3 speakers) | 1.1× / 2.1× / 3.2× | ✓ from 2.9 s |
| Nemotron 3.5 ASR streaming | 160 / 560 / 1120 ms chunks | 1.06–1.36× | ✗ fail |
| Parakeet v3 offline | 10 s windows (p50 2.5 s, p95 3.0 s per window) | 3.8× | ✓ |
| Parakeet v3 offline | 5 s windows (p50 1.2 s) | 4.0× | ✓ speed, ✗ quality |

**Concurrent on the same 2 cores** (180 s meeting, both at once):
Parakeet 10 s windows + diarizer chunk 2.9 s → done in 134 s (75 % of real
time, tight); + diarizer chunk 5.1 s → 102 s (57 %, comfortable). RSS:
ASR ~0.75 GB, diarizer ~0.25 GB. Host stayed at 4.7 GiB available.

**Quality** (scored on the Mac):

| | Result | Reference |
|---|---|---|
| Text, Parakeet v3 10 s windows | **34.5 %** WER vs Gemini span (440 words) | same span: Mac live 34.1 %, Mac offline v3 36.6 %, Parakeet Ultra 29.8 % → ✓ (+0.4 pp vs Mac live) |
| Text, Parakeet v3 5 s windows | 39.1 % | more deletions at window cuts ✗ |
| Text, Nemotron 3.5 streaming | 41.1 % (160 ms chunks only; run before the CPU-count overlay) | German weaker, as predicted ✗ |
| Speakers, meeting (frames) | **97.6–97.7 %** at all chunk sizes | Mac offline labels, human-checked 12/12 |
| Speakers, two-person DE/EN clip | **100 %** of words | user-validated live labels |
| Word timestamps | present (`word`, `start`, `end`, `confidence`) | `transcribe --format json` |

Findings beyond the numbers:
- The runtime sizes its thread pool from the **host** core count (`std::thread::hardware_concurrency`
  = 4 inside a 2-core cpuset). Overlaying `/sys/devices/system/cpu/online`
  with `0-1` fixed the count (streaming ASR 1.16× → 1.36×); a production
  setup needs a proper knob or `lxcfs` — not a `/sys` overlay.
- The `--preset` flag overrides `--diar.chunk/--diar.right_context`. The
  passing runs set **only** `--diar.chunk` and `--diar.right_context`
  (no preset); FIFO, speaker-cache length and update period then follow the
  model default — **unverified**, possibly the offline values. Part of the
  speed-up may come from those keys, and they govern speaker stability in
  long sessions → check before relying on it.
- **CPU topology:** the VPS exposes 2 sockets × 1 core × 2 threads; vCPUs
  2/3 (used) are hyperthread siblings. A re-run on vCPUs 1/3 (different
  cores) was **not faster** (diarizer 1.06× vs 1.09×, Parakeet 3.0× vs
  3.7×) — the hypervisor topology does not change the conclusion.
- Mixed conditions: the 560/1120 ms streaming runs and the 180 s Nemotron
  run predate the CPU-count overlay; "4.7 GiB available" was read after
  the containers exited; the 0.25 GB diarizer RSS is from the 44 s
  streaming-preset run. Host load average peaked at 5.5 during the
  concurrent runs (4 vCPU host), back to normal afterwards.
- Word-by-word live (~1–2 s) on this VPS would need clearly more CPU than
  2 cores (both live presets alone already fill them).

**Recommended shape for the VPS:** Parakeet v3 Q8 on consecutive 10 s
windows (each second decoded once, no re-decode) + Nemotron-3-Diarization
Q8 with ~5 s chunks → text and speakers appear in ~10–13 s batches; ~57 %
of 2 cores. The Mac keeps the live (1.35 s) mode.

Not yet verified: words cut at 10 s window edges (small overlap + dedup
would fix), long sessions (> 3 min) for RSS/stability, a server wrapper,
HTTPS/WebSocket. VPS left clean (audio and outputs deleted; runtime, models
and the 89 MB image kept in `/root/tl-bench`, ~1.5 GB).
Reproduce: `experiments/vps-bench-20261117/`.

## Measurement plan (original, before any build)

Throwaway container on the VPS with `--cpus=2 --memory=3g`, at a quiet time,
using one saved 60 s German/English clip:

1. ASR: sherpa-onnx offline Parakeet v3 int8 on 3 / 5 / 10 s windows (RTF,
   RSS); Nemotron streaming at 0.16 s chunks (RTF, delay, WER vs the MLX text).
2. Diarizer: `nemo-speech bench diarize` with Q8 GGUF, "low" preset, 2 threads
   (ms per step, p99, RSS); also a lighter geometry; confirm AVX2 in its
   startup line.
3. Both **concurrently** (that is the real budget), then 30 min soak for RSS.
4. Decision rule: p99 diarizer step < ~70 % of its interval **and** ASR RTF
   ≤ 0.5 with both running; otherwise ask for more cores or run on the Mac.

Cheaper first step with no VPS: build the `linux/arm64` image on the Mac
(Docker Desktop is currently off) to check packaging and adapters. It proves
nothing about x86 speed.

## Open questions for you

1. ~~Own VPS acceptable for audio (G7)?~~ Yes (2026-11-16).
2. Measurement container on `<vps>` (limited to 2 cores / 3 GiB): **tomorrow**, needs a go then.
3. Is German accuracy (P1) or latency/CPU (P2) more important if they conflict?

## Other hosts: dgx-host (DGX Spark) and rtx-host (RTX PRO 6000), checked read-only 2026-11-18

| | dgx-host | rtx-host |
|---|---|---|
| CPU / OS | 20 cores aarch64, Ubuntu 24.04 | 16 cores x86_64, Ubuntu 24.04 |
| GPU | GB10 (unified memory), **96 % busy** (`<other-workload>`, ~106 GB) | RTX PRO 6000 Blackwell 96 GB, **96 % busy** (`sglang`, ~90 GB used, ~7 GB free) |
| RAM available | ~10 GB of 121 | ~55 GB of 125 |
| Tools | python3, docker; no uv/ffmpeg on PATH | same |

- **Route 1, same code on GPU:** MLX 0.32.4 (our pin) ships CUDA wheels for
  both (`mlx-cuda-12/13`, manylinux aarch64 + x86_64). Whether mlx-audio's
  Parakeet Ultra and Nemotron-3-Diarization run on the MLX CUDA backend is
  *unverified*.
- **Route 2, CPU:** the NeMo-Speech.cpp route measured on the VPS (above)
  should port; its build is x86 (rtx-host); dgx-host needs an aarch64 build
  *(unverified)*. Parakeet Ultra has no GGUF there; that route uses Parakeet v3.
- Footprint (~2.3 GB ASR + diarizer) fits, but both GPUs are shared with
  other heavy jobs: latency and the neighbours' workloads are the risk.
  Any install or run needs an agreed scope (AGENTS.md).
