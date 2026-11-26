"""Inference child: speaker-attributed transcription of ONE 16 kHz mono WAV
with the local Nemotron 3.5 Transcribe 30B-A4B BF16 on MPS.

- fully offline (HF_HUB_OFFLINE), local model weights only
- BF16, no quantization, no MPS safeguard disabled
- max_new_tokens sized per segment (parts: 16384, pilot: 4096), context-checked
- finish detection: 'eos' | 'max_tokens' | 'other' — a run stopped by
  max_tokens is reported as TRUNCATED, never 'completed'
- transcript body written atomically to the private output path (no clobber)
- metadata JSON carries stats ONLY (no transcript text)
"""
import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rep_monitor import RepMonitor, analyze_text  # noqa: E402

MODEL = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), "models", "nemotron-3.5-transcribe-30b-a4b")
SPEAKER_PROMPT = (
    "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write "
    "numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."
)


def _swap_used_bytes() -> int:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                         text=True, check=True).stdout
    m = re.search(r"used\s*=\s*([\d.]+)\s*([KMGT]?)\s", out)
    mult = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}[m.group(2)]
    return int(float(m.group(1)) * mult)


def _disk_free_gib(path: str) -> float:
    st = os.statvfs(path)
    return (st.f_bavail * st.f_frsize) / 1024 ** 3


def atomic_write_unique(path: str, text: str):
    """Atomic publish that NEVER clobbers an existing file."""
    if os.path.exists(path):
        raise FileExistsError(f"refusing to overwrite existing {path}")
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def is_mps_device(device) -> bool:
    """True for 'mps' and 'mps:N' (str or torch.device). CPU/cuda -> False."""
    return str(device).startswith("mps")


def _write_meta(path: str, meta: dict):
    if os.path.exists(path):
        with open(path) as f:
            try:
                old = json.load(f)
            except Exception:
                old = {}
        if old.get("status") in ("completed", "truncated"):
            raise FileExistsError(f"refusing to overwrite settled meta {path}")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out-transcript", required=True)  # private .md, atomic, no clobber
    ap.add_argument("--out-meta", required=True)        # stats-only json, atomic, no clobber
    ap.add_argument("--label", required=True)           # pilot / part1 / ...
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--start-s", type=float, required=True)
    ap.add_argument("--end-s", type=float, required=True)
    ap.add_argument("--no-rep-stop", action="store_true",
                    help="disable the live repetition stop (post-run loop "
                         "stats are still computed and reported)")
    args = ap.parse_args()
    max_new_tokens = args.max_new_tokens

    t_start = time.time()
    meta = {"label": args.label, "start_s": args.start_s, "end_s": args.end_s,
            "t_start_epoch": t_start}
    swap_before = _swap_used_bytes()
    meta["disk_free_gib_before"] = round(_disk_free_gib(
        os.path.dirname(os.path.abspath(args.out_transcript))), 1)

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    def fail(code: int, err: str):
        meta["status"] = "failed"
        meta["error"] = err
        _write_meta(args.out_meta, meta)
        print(json.dumps(meta), file=sys.stderr)
        sys.exit(code)

    t_load0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    # proven method (prior infer_speakers.py): no device_map (avoids the
    # accelerate dependency); load bf16, then cast + move to MPS explicitly
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True)
    model = model.to(torch.bfloat16).to("mps")
    meta["load_s"] = round(time.time() - t_load0, 2)
    dev = next(model.parameters()).device
    meta["dtype"] = str(next(model.parameters()).dtype)
    meta["device"] = str(dev)
    if dev.type != "mps" or not is_mps_device(dev):
        fail(2, f"model not on mps: {meta['device']}")

    inputs = processor.apply_transcription_request(args.wav, prompt=SPEAKER_PROMPT)
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v
              for k, v in inputs.items()}
    n_prompt = inputs["input_ids"].shape[1]
    audio_keys = [k for k in inputs if k != "input_ids"]
    # PROVEN calling convention (pilot/part1/original part2; model card):
    # pass ALL inputs to generate(). The audio feature tensors reach the model
    # via the cache path; passing only input_ids (2026-11-11 slice1 incident)
    # reduced the effective prompt to 34 text tokens and transcribed silence.
    # A fail-closed guard below refuses to publish when the audio keys are
    # missing from the generate call.
    gen_inputs = dict(inputs)
    max_pos = model.config.text_config.max_position_embeddings
    if n_prompt + max_new_tokens > max_pos:
        fail(3, f"prompt {n_prompt} + max_new_tokens {max_new_tokens} exceeds "
                f"max_position_embeddings {max_pos}")

    # ---- live repetition monitoring (model-free; only requests a stop).
    # The StoppingCriteria polls the monitor after each generated token, so
    # no callback API is needed and the generation algorithm is untouched.
    rep_monitor = None
    stopper = None
    StoppingCriteriaList = None
    if not args.no_rep_stop:
        rep_monitor = RepMonitor()
        try:
            tag_ids = set()
            for i in range(4):
                enc = processor.tokenizer.encode(f"<spk:{i}>",
                                                 add_special_tokens=False)
                tag_ids.update(int(x) for x in enc)
            rep_monitor.set_tag_token_ids(tag_ids)
        except Exception as e:  # monitoring-only; never fatal to the run
            print(f"rep-monitor: tag token id lookup failed: {e}",
                  file=sys.stderr)

        from transformers import StoppingCriteriaList

        class _RepStop:
            def __init__(self, monitor):
                self._m = monitor
                self._prompt_len = 0
                self._seen = 0  # absolute sequence length already fed

            def set_prompt_len(self, n):
                self._prompt_len = n
                self._seen = n

            def __call__(self, input_ids, scores, **_kw):
                # input_ids is the CUMULATIVE sequence (prompt + all
                # generated so far). Feed each newly generated token
                # EXACTLY ONCE: feed only the tail beyond self._seen. (Feeding
                # the whole generated prefix every step overcounts N(N+1)/2
                # tokens and made the monitor see an artificial repeat
                # stream — the 2026-11-14 slice1 false stop at 35 tokens,
                # identical across two independent runs: 630 = 35*36/2.)
                cur_len = int(input_ids.shape[-1])
                if cur_len > self._seen:
                    for tid in input_ids[0, self._seen:cur_len].tolist():
                        self._m.on_token(int(tid))
                    self._seen = cur_len
                return self._m.report()["stop_requested_at"] is not None

        stopper = _RepStop(rep_monitor)

    t_gen0 = time.time()
    gen_kwargs = dict(max_new_tokens=max_new_tokens,
                      return_dict_in_generate=True)
    if stopper is not None:
        stopper.set_prompt_len(n_prompt)
        gen_kwargs["stopping_criteria"] = StoppingCriteriaList([stopper])

    outputs = model.generate(**gen_inputs, **gen_kwargs)
    gen_s = time.time() - t_gen0
    # fail-closed audio provenance guard: refuse to publish if the audio
    # feature tensors were not passed to generate() (the 2026-11-11 slice1
    # incident produced a silent-silence transcript exactly this way)
    if not audio_keys:
        fail(4, "no audio feature tensors in the generate inputs — refusing "
                "to run (slice1 incident regression guard)")
    meta["audio_keys_passed_to_cache"] = audio_keys
    meta["n_audio_keys_in_inputs"] = len(audio_keys)
    seq = outputs.sequences[0]
    gen_ids = seq[n_prompt:]
    gen_len = len(gen_ids)
    # union of all plausible EOS ids (generation_config, text_config, tokenizer)
    eos_candidates = set()
    for src in (model.generation_config.eos_token_id,
                getattr(model.config.text_config, "eos_token_id", None),
                getattr(processor.tokenizer, "eos_token_id", None)):
        if isinstance(src, int):
            eos_candidates.add(src)
        elif isinstance(src, (list, tuple, set)):
            eos_candidates.update(int(x) for x in src)
    last = int(gen_ids[-1])
    if last in eos_candidates:
        finish = "eos"
    elif gen_len >= max_new_tokens:
        finish = "max_tokens"
    else:
        finish = "other"
    text = processor.decode(gen_ids, skip_special_tokens=False)
    text = (text.replace(processor.tokenizer.pad_token, "")
            if processor.tokenizer.pad_token else text).strip()

    spk_counts = {}
    for m_ in re.finditer(r"<spk:(\d+)>", text):
        k = f"spk:{m_.group(1)}"
        spk_counts[k] = spk_counts.get(k, 0) + 1
    words = len(text.split())

    # ---- post-run loop statistics (always computed, even if the live
    # monitor is disabled) — analysis only, never edits the raw output
    loop_stats = analyze_text(text)
    live = rep_monitor.report() if rep_monitor is not None else None

    meta.update({
        "n_prompt_tokens": n_prompt,
        "n_generated_tokens": gen_len,
        "max_new_tokens": max_new_tokens,
        "max_position_embeddings": max_pos,
        "finish": finish,
        "truncated": finish != "eos",
        "word_count": words,
        "speaker_tags_per_part": spk_counts,
        "distinct_labels": len(spk_counts),
        "gen_s": round(gen_s, 2),
        "t_end_epoch": time.time(),
        "loop_stats": loop_stats,
        "rep_monitor": live,
        "peak_rss_gib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3, 2),
        "swap_delta_gib": round((_swap_used_bytes() - swap_before) / 1024 ** 3, 3),
    })

    header = (
        f"# Nemotron 3.5 Transcribe 30B-A4B (BF16, local MPS) — speaker-attributed\n\n"
        f"- label: {args.label}\n"
        f"- source: sample-meeting.m4a\n"
        f"- time range: {args.start_s:.3f} s – {args.end_s:.3f} s "
        f"({(args.end_s - args.start_s) / 60:.2f} min)\n"
        f"- model: {MODEL}\n"
        f"- dtype: {meta['dtype']}; device: {meta['device']}\n"
        f"- prompt tokens: {n_prompt}; generated tokens: {gen_len} "
        f"(max_new_tokens={max_new_tokens}); finish: {finish}\n"
        f"- load: {meta['load_s']} s; generation: {gen_s:.2f} s\n"
        f"- word count: {words}; per-part speaker tags: {json.dumps(spk_counts)}\n"
        f"- NOTE: speaker tags are model-emitted, per-part only; NO cross-part "
        f"identity matching; not a diarization claim.\n\n---\n\n")
    atomic_write_unique(args.out_transcript, header + text + "\n")
    meta["status"] = "completed" if finish == "eos" else "truncated"
    if loop_stats["loop_detected"]:
        meta["status"] = "loop"  # NEVER presented as completed
    _write_meta(args.out_meta, meta)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
