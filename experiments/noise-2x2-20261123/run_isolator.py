"""Inworld isolator batch runner: isolates the 6 noise-2x2 clips.

One process, model loaded once. Private outputs in transcripts/noise-2x2/.
Per-clip wall time, RTF and RMS delta are written to
transcripts/noise-2x2/isolator.json (numeric only).
"""
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from inworld import voice_isolation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "transcripts/noise-2x2"
CLIPS = ["M-clean", "M-babble10", "M-babble5", "D-clean", "D-babble10", "D-babble5"]


def main():
    iso = voice_isolation.VoiceIsolator("inworld/voice-isolator")
    print("device:", iso.device, "precision:", iso.precision, "sr:", iso.sample_rate)
    out = {}
    for name in CLIPS:
        x, sr = sf.read(OUT / f"{name}.wav", dtype="float32", always_2d=True)
        x = x.mean(axis=1) if x.shape[1] > 1 else x
        dur = x.shape[0] / sr
        t = time.time()
        y = np.asarray(iso.isolate(x, sr, output_sample_rate=sr), dtype="float32")
        el = time.time() - t
        p = OUT / f"{name}-inworld.wav"
        for attempt in range(3):
            try:
                sf.write(p, y, sr, subtype="PCM_16")
                break
            except Exception as e:
                print("write retry", attempt, e)
                time.sleep(1)
        rms = lambda a: 20 * np.log10(float(np.sqrt(np.mean(a ** 2))) + 1e-12)
        out[name] = {
            "duration_s": dur,
            "isolate_s": round(el, 2),
            "rtf": round(el / dur, 4),
            "rms_in_dBFS": round(rms(x), 2),
            "rms_out_dBFS": round(rms(y), 2),
        }
        print(f"{name}: {dur:.0f} s in, isolate {el:.1f} s, RTF {el/dur:.3f}, "
              f"rms {rms(x):.1f} -> {rms(y):.1f} dBFS, {p.name}")
    json.dump({"device": str(iso.device), "precision": iso.precision,
               "clips": out}, open(OUT / "isolator.json", "w"), indent=2)
    print("wrote isolator.json")


if __name__ == "__main__":
    main()
