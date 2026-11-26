"""Parakeet TDT v3 (mlx-audio) on the excerpts as standalone clips -> reproduces the 'offline Parakeet v3' baseline. Private output."""
import json, sys, time
import mlx.core as mx
import audio, score as sc
from mlx_audio.stt import load
m = load("mlx-community/parakeet-tdt-0.6b-v3")
for name, (a, b) in {"M": (5100, 5280), "D": (630, 720)}.items():
    wav = audio.read_slice(sc.ROOT / "transcripts/mlx4-slices/full-16k.wav", a, b - a)
    t = time.time()
    r = m.generate(mx.array(wav), chunk_duration=120.0, overlap_duration=15.0)
    secs = time.time() - t
    toks = sc.c.norm_tokens(r.text)
    ref = sc.gs.span(a, b)
    res = sc.wer(toks, ref)
    (sc.T / f"test-ot-rumble-v3-{name}.txt").write_text(r.text, encoding="utf-8")
    print(name, res, f"{secs:.1f}s for {b-a}s")
