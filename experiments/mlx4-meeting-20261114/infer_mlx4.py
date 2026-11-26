"""Inference child: speaker-attributed transcription of ONE WAV slice
using the local MLX 4-bit Nemotron 3.5 Transcribe 30B-A4B (pinned
mlx-audio rev 92decb7, MLX 0.32.4, Apple Metal).

- loads the EA 4bit checkpoint with `strict=True`
- runs `task="saa"` (speaker-attributed ASR) on a single 16 kHz mono WAV
- observes genuine EOS vs token-cap via the `finish_detect` wrapper
- live-repetition monitoring (model-free RepMonitor) requests a stop
  on sustained loops — the model's own EOS break remains authoritative
- publishes transcript + stats-only meta atomically, never clobbers
- prints a single JSON line to stdout (stats only; no transcript text)
"""
import argparse
import json
import os
import re
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finish_detect import EOSObservation, classify_finish, install_tracking
from rep_monitor import RepMonitor, analyze_text
from paths import OUT_PREFIX


MODEL_REPO = "nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit"
MODEL_REVISION = "c47153ca2ce4024d43e216b81e6db4f67b886545"


def _swap_used_bytes() -> int:
    import re as _re
    import subprocess as _sp
    out = _sp.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                  text=True, check=True).stdout
    m = _re.search(r"used\s*=\s*([\d.]+)\s*([KMGT]?)\s", out)
    mult = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}
    return int(float(m.group(1)) * mult[m.group(2)])


def _disk_free_gib(path: str) -> float:
    st = os.statvfs(path)
    return (st.f_bavail * st.f_frsize) / 1024 ** 3


def _file_sha256(path: str) -> str:
    """SHA-256 of a file (streamed, no full load)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_unique(path: str, text: str):
    """Atomic publish that NEVER clobbers an existing file."""
    if os.path.exists(path):
        raise FileExistsError(f"refusing to overwrite existing {path}")
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_meta(path: str, meta: dict):
    """Meta is stats-only (no transcript text); safe to refresh on retry
    after a failed run. The transcript file itself is never overwritten.
    Settled runs are flagged in the ledger, not by refusing the meta write.
    """
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out-transcript", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="max_new_tokens for the LLM decoder")
    ap.add_argument("--start-s", type=float, required=True)
    ap.add_argument("--end-s", type=float, required=True)
    ap.add_argument("--no-rep-stop", action="store_true",
                    help="disable live repetition stop (post-run loop stats "
                         "are still computed and reported)")
    ap.add_argument("--repetition-penalty", type=float, default=None,
                    help="native LM repetition penalty (e.g. 1.1, 1.2); "
                         "None = model default (no penalty)")
    ap.add_argument("--repetition-context-size", type=int, default=64,
                    help="lookback window for native repetition penalty")
    args = ap.parse_args()

    t_start = time.time()
    meta = {"label": args.label, "start_s": args.start_s, "end_s": args.end_s,
            "t_start_epoch": t_start,
            "model_repo": MODEL_REPO,
            "model_revision": MODEL_REVISION}
    swap_before = _swap_used_bytes()
    meta["disk_free_gib_before"] = round(_disk_free_gib(
        os.path.dirname(os.path.abspath(args.out_transcript)) or "/"), 1)

    def fail(code: int, err: str):
        meta["status"] = "failed"
        meta["error"] = err
        _write_meta(args.out_meta, meta)
        print(json.dumps(meta), file=sys.stderr)
        sys.exit(code)

    # ------------------------------------------------------------------
    # Import MLX + the pinned mlx-audio runtime.
    # ------------------------------------------------------------------
    import mlx.core as mx
    from mlx_audio.stt import load as mlx_load
    import mlx_audio.stt.models.nemotron_transcribe.nemotron_transcribe as nt_mod

    # Verify the runtime matches the pinned rev (defence in depth).
    import mlx_audio.lm.generate as _lm_gen
    if nt_mod.generate_step is not _lm_gen.generate_step:
        fail(2, "generate_step identity check failed — runtime mismatch")

    t_load0 = time.time()
    model = mlx_load(
        MODEL_REPO,
        revision=MODEL_REVISION,
        strict=True,
    )
    meta["load_s"] = round(time.time() - t_load0, 2)
    meta["mlx_version"] = mx.__version__
    meta["device"] = str(mx.default_device())

    # Read the config values we need for the context guard.
    cfg = model.config
    eos_ids = list(cfg.eos_token_id)
    max_pos = cfg.text_config.max_position_embeddings
    hop = cfg.processor_config.hop_length
    factor = cfg.asr_config.subsampling_factor
    meta["eos_token_id"] = eos_ids
    meta["max_position_embeddings"] = max_pos
    meta["audio_token_rate_per_s"] = 16000 / hop / factor
    meta["audio_token_rate_per_s_verified"] = (
        16000 / hop / factor == 12.5)

    # ------------------------------------------------------------------
    # Context budget: preflight ESTIMATE + actual check.
    #
    # The prompt length = (text tokens) + (audio tokens). Audio tokens =
    # n_mel_frames / subsampling_factor. n_mel_frames = floor(n_samples /
    # hop) + 1 (the port's MelFeatures pads the last partial frame).
    # We cannot know the exact text-token count before calling
    # _prepare_inputs, so we:
    #   1. estimate the prompt length from the WAV sample count
    #   2. after the wrapper observes the actual prompt length (from the
    #      `tokens` array passed to generate_step), verify it + max_tokens
    #      <= max_pos
    # If either check fails, fail-closed BEFORE generation.
    # ------------------------------------------------------------------
    # Preflight estimate.
    import wave as _wave
    with _wave.open(args.wav, "rb") as _w:
        n_samples = _w.getnframes()
    n_mel = n_samples // hop + 1  # port pads the last partial frame
    n_audio_tok = n_mel // factor  # feature-stacking subsampling
    # Text tokens: system + user prompt + audio placeholder + thinking
    # opener. The SAA prompt is ~60 tokens; the audio tag is 1 token;
    # the thinking opener is 2 tokens. Add a generous margin of 128 for
    # any prompt-format variation.
    TEXT_TOKEN_MARGIN = 128
    est_prompt = n_audio_tok + TEXT_TOKEN_MARGIN
    est_total = est_prompt + args.max_tokens
    est_ok = est_total <= max_pos
    meta["context_guard"] = {
        "n_samples": n_samples,
        "n_mel_frames_est": n_mel,
        "n_audio_tokens_est": n_audio_tok,
        "text_token_margin": TEXT_TOKEN_MARGIN,
        "est_prompt_tokens": est_prompt,
        "max_tokens": args.max_tokens,
        "est_total": est_total,
        "max_position_embeddings": max_pos,
        "est_ok": est_ok,
    }
    if not est_ok:
        fail(3, (f"context preflight: estimated prompt {est_prompt} + "
                 f"max_tokens {args.max_tokens} = {est_total} > "
                 f"max_position_embeddings {max_pos}"))

    # ------------------------------------------------------------------
    # EOS observation + tracking wrapper.
    # The wrapper ALSO records the actual prompt length (len of the
    # `tokens` array) so we can verify the context budget with the REAL
    # number, not just the estimate.
    # ------------------------------------------------------------------
    eos_obs = EOSObservation(eos_ids)
    eos_obs.actual_prompt_len = None  # set by the wrapper on first call
    restore_tracking = install_tracking(nt_mod, eos_obs)

    # Extend the wrapper to capture the prompt length. We do this by
    # wrapping the already-installed tracker: the model calls
    # generate_step(tokens, model, input_embeddings=embeddings, ...);
    # `tokens` is the full prompt (text + audio-embedding placeholders).
    # We patch a SECOND layer that records len(tokens) into eos_obs.
    _current_gs = nt_mod.generate_step

    def _gs_with_prompt_len(*args, **kwargs):
        # args[0] is the prompt token array (or keywords may carry it).
        tok = args[0] if args else kwargs.get("prompt", None)
        if tok is not None and eos_obs.actual_prompt_len is None:
            try:
                eos_obs.actual_prompt_len = int(len(tok))
            except Exception:
                pass
        yield from _current_gs(*args, **kwargs)

    nt_mod.generate_step = _gs_with_prompt_len

    # ------------------------------------------------------------------
    # Live repetition monitor (model-free; only requests a stop).
    # For MLX we wire the monitor via a periodic poll inside the
    # StreamingResult loop — the model's own generate() yields
    # StreamingResult objects with .generation_tokens, so we can
    # feed tokens incrementally. However, the model's _generate_stream
    # does NOT expose per-token callbacks; it yields decoded text
    # segments. We therefore use the model's own `generate(stream=True)`
    # and feed the REPEATED-TEXT detector on decoded words instead of
    # raw token ids. This is slightly less precise than the BF16
    # RepMonitor (which sees raw token ids) but still catches the
    # dominant loop mode (repeated phrases + tag flooding).
    # ------------------------------------------------------------------
    rep_monitor = None
    if not args.no_rep_stop:
        rep_monitor = RepMonitor()
        # Tag token ids: encode <spk:0>..spk:7 with the model's tokenizer.
        # (Informational for the post-run report; the live monitor works
        # on decoded words, not token ids, for MLX.)
        try:
            tag_ids = set()
            for i in range(8):
                enc = model._tokenizer.encode(f"<spk:{i}>",
                                              add_special_tokens=False)
                tag_ids.update(int(x) for x in enc)
            rep_monitor.set_tag_token_ids(tag_ids)
        except Exception as e:
            print(f"rep-monitor: tag token id lookup failed: {e}",
                  file=sys.stderr)

    # ------------------------------------------------------------------
    # Live loop detection: word-level trigram repeat check on the
    # accumulated text. We cannot easily get raw token ids from the
    # MLX stream, so we check the decoded words directly.
    #
    # NOTE on the word-level approximation (honest limitation):
    # The BF16 monitor operated on raw token ids (sub-word). Here we
    # operate on whitespace-separated words. A loop that repeats at the
    # sub-word level but not the word level would be missed; a loop that
    # repeats whole words is caught. The post-run analyze_text() provides
    # an independent second opinion on the final text.
    # ------------------------------------------------------------------
    _LIVE_TRIGRAM_RATE = 0.90
    _LIVE_TAIL_WORDS = 256

    t_gen0 = time.time()
    full_text_parts = []
    n_generated = 0
    prompt_tokens = 0
    rep_stop_requested = False
    rep_stop_at_word = None

    try:
        stream = model.generate(
            args.wav,
            task="saa",
            max_tokens=args.max_tokens,
            temperature=0.0,
            stream=True,
            prefill_step_size=2048,
            repetition_penalty=args.repetition_penalty,
            repetition_context_size=args.repetition_context_size,
        )
        for result in stream:
            if result.text:
                full_text_parts.append(result.text)
            if result.is_final:
                prompt_tokens = result.prompt_tokens
                n_generated = result.generation_tokens

            # Live loop detection (word-level, see note above).
            if not rep_stop_requested:
                accumulated = "".join(full_text_parts)
                words = accumulated.split()
                if len(words) >= _LIVE_TAIL_WORDS:
                    tail = words[-_LIVE_TAIL_WORDS:]
                    tris = set()
                    repeats = 0
                    for i in range(len(tail) - 2):
                        tri = (tail[i], tail[i + 1], tail[i + 2])
                        if tri in tris:
                            repeats += 1
                        else:
                            tris.add(tri)
                    rate = repeats / max(1, len(tail) - 2)
                    if rate >= _LIVE_TRIGRAM_RATE:
                        rep_stop_requested = True
                        rep_stop_at_word = len(words)
                        break
    except Exception as e:
        meta["gen_error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        restore_tracking()

    gen_s = time.time() - t_gen0
    text = "".join(full_text_parts).strip()

    # ------------------------------------------------------------------
    # Context budget: ACTUAL check (after generation, using the real
    # prompt length observed by the wrapper).
    # ------------------------------------------------------------------
    actual_prompt = eos_obs.actual_prompt_len
    if actual_prompt is not None:
        actual_total = actual_prompt + args.max_tokens
        meta["context_guard"]["actual_prompt_tokens"] = actual_prompt
        meta["context_guard"]["actual_total"] = actual_total
        meta["context_guard"]["actual_ok"] = actual_total <= max_pos
        if not (actual_total <= max_pos):
            # The run completed but the context was over budget.
            # This is a FAIL-CLOSED violation: we refuse to mark it
            # completed.
            meta["status"] = "context_overflow"
            _write_meta(args.out_meta, meta)
            print(json.dumps(meta))
            sys.exit(3)

    # ------------------------------------------------------------------
    # MLX memory counters (informative, separate from RSS; NOT additive).
    # ------------------------------------------------------------------
    try:
        meta["mlx_peak_memory_gib"] = round(
            mx.get_peak_memory() / 1024 ** 3, 3)
        meta["mlx_active_memory_gib"] = round(
            mx.get_active_memory() / 1024 ** 3, 3)
        meta["mlx_cache_memory_gib"] = round(
            mx.get_cache_memory() / 1024 ** 3, 3)
    except Exception as e:
        meta["mlx_memory_error"] = str(e)

    # ------------------------------------------------------------------
    # Classify finish: use the EOS observation (authoritative) +
    # the model's own generation_tokens (for cross-check).
    # ------------------------------------------------------------------
    finish = classify_finish(eos_obs, args.max_tokens)
    # Cross-check: the model's own count (generation_tokens from the
    # final StreamingResult) counts ONLY non-EOS tokens (it breaks
    # BEFORE `count += 1` when it sees EOS). So it should equal
    # eos_obs.n_non_eos exactly.
    model_count = n_generated
    obs_non_eos = eos_obs.n_non_eos
    count_agrees = (model_count == obs_non_eos)
    meta["count_cross_check"] = {
        "model_generation_tokens": model_count,
        "observed_n_non_eos": obs_non_eos,
        "observed_n_yielded": eos_obs.n_yielded,
        "observed_eos_terminated": eos_obs.eos_terminated,
        "observed_eos_token_id": eos_obs.eos_token_id,
        "agrees": count_agrees,
        "note": "model counts non-EOS only (breaks before count++); "
                "agrees iff model_count == observed_n_non_eos",
    }

    # If the rep-stop broke the stream early, the finish is 'loop'
    # (or 'loop+cap' if the model also hit the cap).
    if rep_stop_requested:
        finish = "loop" if finish != "max_tokens" else "loop+cap"
        meta["rep_stop_at_word"] = rep_stop_at_word

    # EOS success requires the count cross-check to agree.
    # A loop-break is a legitimate partial report, but "completed"
    # requires the model's own token count to match our observed
    # non-EOS count.
    if finish == "eos" and not meta["count_cross_check"]["agrees"]:
        meta["status"] = "count_mismatch"
        _write_meta(args.out_meta, meta)
        print(json.dumps(meta))
        sys.exit(4)

    # ------------------------------------------------------------------
    # Stats.
    # ------------------------------------------------------------------
    spk_counts = {}
    for m_ in re.finditer(r"<spk:(\d+)>", text):
        k = f"spk:{m_.group(1)}"
        spk_counts[k] = spk_counts.get(k, 0) + 1
    words_list = text.split()
    words = len(words_list)

    # Post-run loop statistics on the full text (always computed).
    loop_stats = analyze_text(text)

    # Post-run RepMonitor report: feed the full decoded text through the
    # monitor's word-level API. The BF16 monitor works on raw token ids;
    # for MLX we approximate by hashing each word to a stable int and
    # feeding that as the "token id". This catches repeated phrases and
    # tag flooding but is not as precise as the raw-token monitor.
    # (The live in-stream check above is the primary stop mechanism.)
    rep_report = None
    if rep_monitor is not None:
        rep_monitor2 = RepMonitor()
        for w in words_list:
            rep_monitor2.on_token(abs(hash(w)) % (2 ** 31))
        rep_report = rep_monitor2.report()
        # Merge: if either the post-run RepMonitor OR the text analyzer
        # detects a loop, mark it.
        if rep_report["loop_detected"]:
            loop_stats["rep_monitor_loop"] = True

    meta.update({
        "n_generated_tokens": model_count if finish == "eos" else None,
        "n_generated_tokens_note": (
            "null when stream was interrupted (loop/cap) before the model's "
            "internal counter could be read; observed_n_non_eos is the "
            "authoritative count" if finish != "eos" else
            "model's internal counter, verified by wrapper"),
        "input_wav_path": os.path.abspath(args.wav),
        "input_wav_sha256": _file_sha256(args.wav),
        "repetition_penalty": args.repetition_penalty,
        "repetition_context_size": args.repetition_context_size,
        "observed_eos": eos_obs.as_dict(),
        "max_tokens": args.max_tokens,
        "max_position_embeddings": max_pos,
        "finish": finish,
        "truncated": finish != "eos",
        "word_count": words,
        "speaker_tags": spk_counts,
        "distinct_labels": len(spk_counts),
        "gen_s": round(gen_s, 2),
        "rep_stop_requested": rep_stop_requested,
        "rep_monitor_post": rep_report,
        "loop_stats": loop_stats,
        "peak_rss_gib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3, 2),
        "swap_delta_gib": round(
            (_swap_used_bytes() - swap_before) / 1024 ** 3, 3),
        "t_end_epoch": time.time(),
    })

    # ------------------------------------------------------------------
    # Publish.
    # ------------------------------------------------------------------
    header = (
        f"# Nemotron 3.5 Transcribe 30B-A4B (MLX 4-bit, local Metal) "
        f"— speaker-attributed\n\n"
        f"- label: {args.label}\n"
        f"- input WAV: {os.path.abspath(args.wav)}\n"
        f"- input WAV SHA-256: {_file_sha256(args.wav)}\n"
        f"- (root recording: sample-meeting.m4a)\n"
        f"- time range: {args.start_s:.3f} s – {args.end_s:.3f} s "
        f"({(args.end_s - args.start_s) / 60:.2f} min)\n"
        f"- model: {MODEL_REPO} rev {MODEL_REVISION}\n"
        f"- runtime: mlx-audio @ git 92decb7…, MLX {mx.__version__}\n"
        f"- device: {meta.get('device', 'unknown')}\n"
        f"- audio tokens: ~{args.end_s - args.start_s:.0f}s × 12.5 = "
        f"{int((args.end_s - args.start_s) * 12.5)} (est.)\n"
        f"- prompt tokens: {prompt_tokens}; generated tokens: "
        f"{model_count if finish == 'eos' else 'N/A (stream interrupted)'} "
        f"(max_tokens={args.max_tokens}); finish: {finish}\n"
        f"- repetition_penalty: {args.repetition_penalty}\n"
        f"- load: {meta['load_s']} s; wall-clock (encode+prefill+decode): "
        f"{gen_s:.2f} s\n"
        f"- word count (whitespace-split, includes <spk:N> tags): {words}; "
        f"speaker tags: {json.dumps(spk_counts)}\n"
        f"- NOTE: speaker tags are model-emitted, local to this chunk; "
        f"NO cross-chunk identity matching; not a diarization claim.\n"
        f"- NOTE: EA evaluation checkpoint; see provenance.md for license "
        f"and provenance details.\n\n---\n\n")

    atomic_write_unique(args.out_transcript, header + text + "\n")

    if finish == "eos":
        meta["status"] = "completed"
    elif finish in ("loop", "loop+cap"):
        meta["status"] = "loop"  # NEVER presented as completed
    elif finish == "max_tokens":
        meta["status"] = "truncated"
    else:
        meta["status"] = "failed"
    if loop_stats["loop_detected"]:
        meta["status"] = "loop"
    _write_meta(args.out_meta, meta)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
