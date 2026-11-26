"""verify.py — TDD step 1: prove processor and model are recognized, offline, no remote code.

Exercises the model card's exact API surface against the LOCAL model dir:
  - AutoProcessor.from_pretrained(local_dir)   (no network)
  - AutoModelForMultimodalLM.from_pretrained(local_dir)  (offline, no trust_remote_code)
  - processor.apply_transcription_request(clip)  (local path, no URL)
  - generation_config + weights dtype readback

Does NOT run generation here (that is infer.py) — this isolates the recognition
question the task names first. Exit 0 on full success, non-zero with a clear
reason otherwise.
"""
import json
import sys
import time

import torch

from paths import CLIP, EVIDENCE, MODEL_DIR


def main() -> int:
    t0 = time.time()
    log = {
        "stage": "verify",
        "model_dir": str(MODEL_DIR),
        "clip": str(CLIP),
        "offline": True,
        "trust_remote_code": False,
    }

    # ---- 1. processor recognition (local, offline) ----
    from transformers import AutoProcessor

    t1 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    log["processor"] = type(processor).__name__
    log["processor_load_s"] = round(time.time() - t1, 2)

    # ---- 2. input preparation from the local 20s clip (no URL, no download) ----
    t2 = time.time()
    inputs = processor.apply_transcription_request(str(CLIP))
    log["input_preprocess_s"] = round(time.time() - t2, 2)
    log["input_ids_shape"] = list(inputs.input_ids.shape)
    log["input_keys"] = sorted(k for k in inputs.keys())
    log["default_prompt"] = getattr(processor, "default_transcription_prompt", None)

    # ---- 3. model recognition (local, offline) ----
    from transformers import AutoModelForMultimodalLM

    t3 = time.time()
    model = AutoModelForMultimodalLM.from_pretrained(MODEL_DIR, local_files_only=True)
    log["model"] = type(model).__name__
    log["model_load_s"] = round(time.time() - t3, 2)
    log["generation_config"] = json.loads(MODEL_DIR.joinpath("generation_config.json").read_text())
    log["weights_dtype_post_load"] = str(next(model.parameters()).dtype)
    from paths import to_bf16

    log["cast_tensors"] = to_bf16(model)
    log["weights_dtype"] = str(next(model.parameters()).dtype)
    log["param_count_B"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 2)

    # ---- 4. the model card's exact generate() call, on CPU with tiny budget,
    #       to prove the recognition pipeline end-to-end without a real run. ----
    # (Real inference + MPS measurement happens in infer.py.)
    t4 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=2)
    log["smoke_generate_s"] = round(time.time() - t4, 2)
    log["smoke_output_len"] = out.shape[-1] - inputs.input_ids.shape[-1]

    log["total_s"] = round(time.time() - t0, 2)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "verify.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
