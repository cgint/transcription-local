"""infer_speakers.py — BF16 speaker-attributed inference on MPS (speaker run).

Derived minimally from infer.py. Differences from the base transcription run:
  - Uses the model card's OFFICIAL speaker-attributed CHAT prompt (README 1269-1305):
    processor.apply_chat_template(conversation, add_generation_prompt=True, enable_thinking=False),
    with a user message holding the instruction text plus the local audio path.
  - Decodes with skip_special_tokens=False (as the model card does) so <spk:N> tags survive,
    then splits turns with processor.extract_speaker_dict.
  - Writes the generated text ONLY to the final gitignored deliverable FINAL_TRANSCRIPT
    (never to evidence/logs). Evidence JSON records device, dtype, timing, and TAG/COUNT
    metadata only — no transcript text.

Guard rails:
  - Refuses to run if FINAL_TRANSCRIPT already exists (no overwrites; fail-closed on a
    deliverable collision).
  - Offline: local_files_only + offline env (set by importing paths via paths_speakers).
  - Casts weights to BF16 in place, moves to MPS, asserts weights are actually bf16.
Exit codes: 0 success, 4 failure (incl. deliverable-already-exists).
"""
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time
import warnings

import torch

from paths import to_bf16
from paths_speakers import CLIP_SPK, EVIDENCE, FINAL_TRANSCRIPT, MODEL_DIR, SPK_RUN_ID

RUN_ID = os.environ.get("RUN_ID", SPK_RUN_ID)
_MULT = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}

# Official model-card speaker-attributed prompt (models/.../README.md, lines 1269-1305).
PROMPT = (
    "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write "
    "numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."
)


def _swap_used_bytes() -> int:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([\d.]+)\s*([KMGT]?)\s", out)
    if not m:
        raise ValueError(f"unparseable swap usage: {out!r}")
    return int(float(m.group(1)) * _MULT[m.group(2)])


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _dtype_distribution(model) -> dict:
    dist = {}
    for p in model.parameters():
        key = str(p.dtype)
        dist[key] = dist.get(key, 0) + p.numel()
    return {k: round(v / 1e6, 2) for k, v in dist.items()}


def _tag_stats(text: str) -> dict:
    """Count speaker tags WITHOUT exposing transcript text. Returns counts only."""
    tags = re.findall(r"<spk:\d+>", text)
    _num = lambda t: int(re.search(r"<spk:(\d+)>", t).group(1))
    distinct = sorted(set(tags), key=_num)
    per_tag = {t: tags.count(t) for t in distinct}
    return {
        "tag_occurrences": len(tags),
        "distinct_tags": len(distinct),
        "distinct_tag_count": len(distinct),  # number of different speaker labels seen
        "per_tag_count": per_tag,             # e.g. {"<spk:0>": 3, "<spk:1>": 2}
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    log = {"stage": "infer_speakers", "run_id": RUN_ID, "device": "mps", "model_dir": str(MODEL_DIR),
           "clip": str(CLIP_SPK), "offline": True, "prompt": "model-card speaker-attributed (README 1269-1305)"}
    mem_log = EVIDENCE / f"mem_{RUN_ID}.jsonl"

    # No-overwrite guard on the deliverable: fail closed rather than clobber prior work.
    if FINAL_TRANSCRIPT.exists():
        log["fatal"] = f"deliverable already exists, refusing to overwrite: {FINAL_TRANSCRIPT}"
        (EVIDENCE / f"infer_{RUN_ID}.json").write_text(json.dumps(log, indent=2))
        print(json.dumps(log, indent=2))
        return 4

    from transformers import AutoModelForMultimodalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)

    # Build inputs with the OFFICIAL speaker-attributed CHAT template (local audio path only; no URL).
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "audio", "path": str(CLIP_SPK)},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=True, return_dict=True, enable_thinking=False
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.time()
        model = AutoModelForMultimodalLM.from_pretrained(MODEL_DIR, local_files_only=True)
        log["model_load_s"] = round(time.time() - t0, 2)
    log["load_warnings"] = [str(w.message) for w in caught]
    log["missing_keys"] = sum(1 for w in caught if "missing" in str(w.message).lower())
    log["unexpected_keys"] = sum(1 for w in caught if "unexpected" in str(w.message).lower())

    log["cast_tensors"] = to_bf16(model)
    model = model.to("mps")
    log["dtype_distribution_post_cast"] = _dtype_distribution(model)
    log["weights_dtype"] = str(next(model.parameters()).dtype)
    log["param_device"] = str(next(model.parameters()).device)
    log["param_count_B"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 2)
    log["model.device"] = str(getattr(model, "device", None))
    if next(model.parameters()).dtype != torch.bfloat16:
        log["fatal"] = f"weights not bf16: {log['weights_dtype']}"
        (EVIDENCE / f"infer_{RUN_ID}.json").write_text(json.dumps(log, indent=2))
        print(json.dumps(log, indent=2))
        return 4

    inputs = inputs.to(model.device)
    log["input_ids_shape"] = list(inputs.input_ids.shape)
    log["input_keys"] = sorted(k for k in inputs.keys())
    prompt_len = inputs.input_ids.shape[1]
    baseline_swap = _swap_used_bytes()
    log["baseline_swap_gb"] = round(baseline_swap / 2**30, 2)

    peak_rss = 0.0
    max_swap_delta = 0.0
    samples = 0

    def sample():
        nonlocal peak_rss, max_swap_delta, samples
        rss = _rss_gb()
        swap = _swap_used_bytes()
        peak_rss = max(peak_rss, rss)
        max_swap_delta = max(max_swap_delta, swap - baseline_swap)
        samples += 1
        with mem_log.open("a") as f:
            f.write(json.dumps({"t": round(time.time() - t0, 1), "rss_gb": round(rss, 1),
                                 "swap_delta_gb": round((swap - baseline_swap) / 2**30, 2)}) + "\n")

    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                sample()
            except Exception as e:
                with mem_log.open("a") as f:
                    f.write(json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n")
            time.sleep(1.0)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    torch.mps.synchronize()
    t1 = time.time()
    gen_error = None
    outputs = None
    try:
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=1024)
    except Exception as e:  # noqa: BLE001
        gen_error = f"{type(e).__name__}: {e}"
    torch.mps.synchronize()
    gen_s = time.time() - t1
    stop.set()
    th.join(timeout=5)

    log["generate_s"] = round(gen_s, 2)
    log["watchdog"] = {"peak_rss_gb": round(peak_rss, 1), "max_swap_delta_gb": round(max_swap_delta / 2**30, 2),
                       "samples": samples, "baseline_swap_gb": round(baseline_swap / 2**30, 2)}
    if gen_error:
        log["generate_error"] = gen_error
        (EVIDENCE / f"infer_{RUN_ID}.json").write_text(json.dumps(log, indent=2))
        print(json.dumps(log, indent=2))
        return 4

    new_ids = outputs[:, prompt_len:]
    log["new_token_count"] = int(new_ids.shape[-1])
    # skip_special_tokens=False (model card) so speaker tags are preserved in the raw output.
    text = processor.decode(new_ids, skip_special_tokens=False)[0]
    if processor.tokenizer.pad_token and processor.tokenizer.pad_token in text:
        text = text.replace(processor.tokenizer.pad_token, "")

    # Speaker-turn structure via the model card's helper.
    try:
        turns = processor.extract_speaker_dict(text)
        log["speaker_turns"] = len(turns)
    except Exception as e:  # noqa: BLE001  (structure parsing must not hide a successful generation)
        log["speaker_turns"] = None
        log["extract_speaker_dict_error"] = f"{type(e).__name__}: {e}"
    log["tag_stats"] = _tag_stats(text)
    log["transcript_chars"] = len(text)
    log["transcript_words"] = len(text.split())

    # Write the generated text ONLY to the final deliverable (never printed, never in evidence).
    header = (
        "# Nemotron 3.5 Transcribe 30B — speaker-attributed transcription\n\n"
        f"- Source: transcripts/test-ot-meeting-20s.wav (20 s, 16 kHz mono; SHA256 "
        f"{__import__('hashlib').sha256(CLIP_SPK.read_bytes()).hexdigest()[:16]}...)\n"
        "- Model: local NVIDIA-Nemotron-3.5-Transcribe-30B-A4B, BF16, MPS\n"
        f"- Prompt: model-card speaker-attributed chat prompt (README 1269-1305)\n"
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n"
        "- NOTE: model output, not human-checked; tags are model-emitted and unverified.\n\n"
        "## Transcript (speaker tags)\n\n"
    )
    FINAL_TRANSCRIPT.write_text(header + text.strip() + "\n")
    log["transcript_path"] = str(FINAL_TRANSCRIPT)
    log["rtfx"] = round(20.0 / gen_s, 2) if gen_s else None

    (EVIDENCE / f"infer_{RUN_ID}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
