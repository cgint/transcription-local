"""Parakeet TDT v3 (mlx-audio) word timestamps for the full meeting. Writes JSON (private)."""
import json, sys, time
from mlx_audio.stt import load
wav, out = sys.argv[1], sys.argv[2]
m = load("mlx-community/parakeet-tdt-0.6b-v3")
t0 = time.time()
r = m.generate(wav, chunk_duration=120.0, overlap_duration=15.0)
toks = [{"t": tk.text, "s": tk.start, "e": tk.end} for s in r.sentences for tk in s.tokens]
json.dump({"tokens": toks, "secs": round(time.time() - t0, 1)}, open(out, "w"), ensure_ascii=False)
print("tokens", len(toks), "secs", round(time.time() - t0, 1))
