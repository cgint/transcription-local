"""(a) mlx-audio native load of the HF weights, no remapping. Prints whether keys matched."""
import sys, numpy as np, mlx.core as mx
import audio
from mlx_audio.stt.utils import load_model
m = load_model(sys.argv[1])
from mlx.utils import tree_flatten
wkeys = set(k for k, _ in tree_flatten(m.parameters()))
from safetensors import safe_open
f = safe_open(sys.argv[1] + "/model.safetensors", "np")
sk = set(f.keys())
san = set(m.sanitize({k: mx.array(0) for k in sk}).keys())
print("model params:", len(wkeys), "file keys after sanitize:", len(san), "matched:", len(wkeys & san))
print("model-only sample:", sorted(wkeys - san)[:5])
print("file-only sample:", sorted(san - wkeys)[:5])
wav = audio.read_slice(sys.argv[2], int(sys.argv[3]), 30)
r = m.generate(mx.array(wav), language="German", max_tokens=80)
print(repr(r.text[:300]))
