"""infer.py — BF16 inference on MPS, run N. Preserves earlier runs (unique filenames).

Supervisor launches this as an owned child. Loads the local model, casts weights to
BF16 in place, moves to MPS, runs the model card's generate() call on the local 20s
clip. Streams peak RSS + swap delta to evidence/mem_<RUN_ID>.jsonl. Records the
parameter dtype distribution and any checkpoint missing/unexpected-key load warnings.
Writes the transcript ONLY to a private, run-unique file; prints a redacted summary.
Exit codes: 0 success, 3 watchdog kill, 4 failure.
"""
import json
import os
import resource
import subprocess
import sys
import time
import warnings

import torch

from paths import CLIP, EVIDENCE, MODEL_DIR, to_bf16, transcript_path

RUN_ID = os.environ.get("RUN_ID", "mps")
_MULT = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


def _swap_used_bytes() -> int:
    import re
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([\d.]+)\s*([KMGT]?)\s", out)
    if not m:
        raise ValueError(f"unparseable swap usage: {out!r}")
    return int(float(m.group(1)) * _MULT[m.group(2)])


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30


def _dtype_distribution(model) -> dict:
    """Count parameters by dtype, in millions of params."""
    dist = {}
    for p in model.parameters():
        key = str(p.dtype)
        dist[key] = dist.get(key, 0) + p.numel()
    return {k: round(v / 1e6, 2) for k, v in dist.items()}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    log = {"stage": "infer", "run_id": RUN_ID, "device": "mps", "model_dir": str(MODEL_DIR),
           "clip": str(CLIP), "offline": True}
    mem_log = EVIDENCE / f"mem_{RUN_ID}.jsonl"

    from transformers import AutoModelForMultimodalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    inputs = processor.apply_transcription_request(str(CLIP))

    # Capture checkpoint load warnings (missing / unexpected keys).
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

    import threading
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

    new_ids = outputs[:, inputs.input_ids.shape[1]:]
    log["new_token_count"] = int(new_ids.shape[-1])
    text = processor.decode(new_ids, skip_special_tokens=True)[0]
    out_path = transcript_path(RUN_ID)
    out_path.write_text(text + "\n")
    log["transcript_chars"] = len(text)
    log["transcript_words"] = len(text.split())
    log["transcript_path"] = str(out_path)
    log["rtfx"] = round(20.0 / gen_s, 2) if gen_s else None

    (EVIDENCE / f"infer_{RUN_ID}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
