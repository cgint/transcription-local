"""Standalone Nemotron-3-Diarization (mlx-audio, pinned env) over the full meeting. Writes JSON (private)."""
import json, resource, sys, time
from mlx_audio.vad import load

wav, out = sys.argv[1], sys.argv[2]
t0 = time.time()
m = load("mlx-community/Nemotron-3-Diarization")
r = m.generate(wav, threshold=0.5)
segs = [{"s": float(s.start), "e": float(s.end), "spk": int(s.speaker)} for s in r.segments]
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
json.dump({"segments": segs, "secs": round(time.time() - t0, 1), "peak_rss_gib": round(peak, 2)}, open(out, "w"))
spk = {}
for g in segs: spk[g["spk"]] = spk.get(g["spk"], 0) + g["e"] - g["s"]
print("segments", len(segs), "speakers", {k: round(v) for k, v in sorted(spk.items())},
      "secs", round(time.time() - t0, 1), "peak_rss_gib", round(peak, 2))
