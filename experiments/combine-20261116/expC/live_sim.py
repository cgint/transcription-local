"""Simulate live diarization: feed the recording in small chunks through Nemotron-3-Diarization streaming.

Records per-frame speaker probabilities, the audio time at which each frame was emitted (latency),
and compute time per chunk (real-time factor). Writes JSON (private).
"""
import json, sys, time, wave
import numpy as np
from mlx_audio.vad import load

wav, out, preset = sys.argv[1], sys.argv[2], sys.argv[3]
feed_s = float(sys.argv[4]) if len(sys.argv) > 4 else 0.16  # mic buffer size
m = load("mlx-community/Nemotron-3-Diarization")
m.set_streaming_config(preset)
state = m.init_streaming_state()
with wave.open(wav) as w:
    sr = w.getframerate(); a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
step = int(feed_s * sr)
frames, emitted_at, compute = [], [], 0.0
for i in range(0, len(a), step):
    t0 = time.time()
    final = i + step >= len(a)
    r, state = m.feed(a[i:i + step], state, sr, final=final)
    compute += time.time() - t0
    p = np.array(r.speaker_probs)
    if p.size:
        frames.append(p); emitted_at += [min(i + step, len(a)) / sr] * len(p)
probs = np.concatenate(frames)
stride = len(a) / sr / len(probs)
json.dump({"preset": preset, "feed_s": feed_s, "frame_s": stride, "probs": np.round(probs, 3).tolist(),
           "emitted_at": emitted_at, "compute_s": round(compute, 1), "audio_s": len(a) / sr}, open(out, "w"))
lat = np.array(emitted_at) - (np.arange(len(probs)) + 1) * stride
print(preset, "frames", len(probs), "frame_s", round(stride, 3), "compute_s", round(compute, 1),
      "RTF", round(compute / (len(a) / sr), 3), "latency_median_s", round(float(np.median(lat)), 2), "p95", round(float(np.percentile(lat, 95)), 2))
