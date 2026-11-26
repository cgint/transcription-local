"""Parakeet Ultra via an MLX port (same loader as Parakeet v3 in mlx-audio) -> token timestamps. Private output.

Usage: decode.py REPO WAV OUT_JSON   (chunking 120 s / 15 s overlap, as the full-file v3 baseline)
"""
import json, sys, time
from mlx_audio.stt import load

repo, wav, out = sys.argv[1:4]
t = time.time(); m = load(repo); load_s = time.time() - t
t = time.time(); r = m.generate(wav, chunk_duration=120.0, overlap_duration=15.0); dec_s = time.time() - t
toks = [{"t": tk.text, "s": float(tk.start), "e": float(tk.end)} for s in r.sentences for tk in s.tokens]
json.dump({"repo": repo, "load_s": round(load_s, 1), "decode_s": round(dec_s, 1), "text": r.text, "tokens": toks}, open(out, "w"), ensure_ascii=False)
print("tokens", len(toks), "load_s", round(load_s, 1), "decode_s", round(dec_s, 1))
