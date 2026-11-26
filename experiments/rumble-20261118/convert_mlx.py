"""Convert Reson8/Rumble-2-Flash HF (transformers v5) weights to the key layout mlx-audio's qwen3_asr expects.

  model.audio_tower.*                 -> audio_tower.*            (conv2d weights OIHW -> OHWI)
  model.multi_modal_projector.linear_1 -> audio_tower.proj1
  model.multi_modal_projector.linear_2 -> audio_tower.proj2
  model.language_model.*              -> model.*
Usage: uv run python convert_mlx.py SRC_DIR DST_DIR
"""
import json, pathlib, shutil, sys
import mlx.core as mx

src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
w = mx.load(str(src / "model.safetensors"))
out = {}
for k, v in w.items():
    if k.startswith("model.audio_tower."):
        nk = k[len("model."):]
        if "conv2d" in nk and nk.endswith("weight") and v.ndim == 4:
            v = v.transpose(0, 2, 3, 1)
    elif k.startswith("model.multi_modal_projector.linear_1."):
        nk = "audio_tower.proj1." + k.rsplit(".", 1)[1]
    elif k.startswith("model.multi_modal_projector.linear_2."):
        nk = "audio_tower.proj2." + k.rsplit(".", 1)[1]
    elif k.startswith("model.language_model."):
        nk = "model." + k[len("model.language_model."):]
    else:
        raise SystemExit(f"unmapped key {k}")
    out[nk] = v
mx.save_safetensors(str(dst / "model.safetensors"), out, metadata={"format": "mlx"})
for f in ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
          "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json", "chat_template.jinja", "chat_template.json"]:
    shutil.copy(src / f, dst / f)
print(len(out), "tensors written to", dst)
