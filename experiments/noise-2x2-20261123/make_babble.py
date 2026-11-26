"""Deterministic babble clips for the 2x2 noise stress test.

Excerpt M = 85:00-88:00 (5100-5280 s), D = 10:30-12:00 (630-720 s) of
transcripts/mlx4-slices/full-16k.wav (16 kHz mono, 5493.5 s).

Babble source: the same meeting at 0:00-8:00 (0-480 s) — earlier in the same
recording, so it is competing speech, never from the excerpts themselves.
Each excerpt's babble = a random 180 s / 90 s window (seed 20261123) time
shifted to start at the excerpt start; the first 5 s are dropped, so the babble
is unrelated to the foreground in time even though from the same file.

Mixing (frozen by this file): RMS-calibrated so that in the foreground-active
region (any raw RMS > -50 dBFS over 100 ms windows) babble RMS is exactly
+10 dB / +5 dB below foreground RMS, then the full clip is peak-normalized to
-1 dBFS (linear gain, no clipping) to avoid clipping on top of the mix.

Outputs (all private, transcripts/noise-2x2/):
  M-clean.wav M-babble10.wav M-babble5.wav D-clean.wav D-babble10.wav D-babble5.wav
"""
import json
import numpy as np
import soundfile as sf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "transcripts/mlx4-slices/full-16k.wav"
OUT = ROOT / "transcripts/noise-2x2"
SEED = 20261123

EXCERPTS = {"M": (5100.0, 5280.0), "D": (630.0, 720.0)}
BABBLE_SRC = (0.0, 480.0)
DROP_S = 5.0  # babble window starts this far after the excerpt start
FG_ACTIVE = -50.0  # dBFS threshold on 100 ms raw RMS windows


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) or 1e-9


def make(src, name, t0, t1):
    dur = t1 - t0
    rng = np.random.default_rng(SEED + (0 if name == "M" else 1))
    lo = BABBLE_SRC[0] + DROP_S
    hi = BABBLE_SRC[1] - dur
    assert hi > lo, "not enough babble source"
    start = float(rng.uniform(lo, hi))
    babble = src[int(start * SR):int((start + dur) * SR)]
    fg = src[int(t0 * SR):int(t1 * SR)]
    nwin = int(len(fg) / (SR // 10))
    active = np.zeros(nwin, bool)
    for i in range(nwin):
        w = fg[i * (SR // 10):(i + 1) * (SR // 10)]
        if 20 * np.log10(rms(w)) > FG_ACTIVE:
            active[i] = True
    act = active.repeat(SR // 10)  # sample-level foreground mask
    assert act.any(), "no active foreground windows"
    fg_rms = rms(fg[act])
    bab_rms = rms(babble)
    for snr in (10.0, 5.0):
        gain = (10 ** ((snr * -1 / 20)) * fg_rms) / bab_rms
        mix = fg + gain * babble
        pk = np.max(np.abs(mix))
        if pk > 10 ** (-1 / 20):
            mix = mix / pk * (10 ** (-1 / 20))
        p = OUT / f"{name}-babble{int(snr)}.wav"
        sf.write(p, mix.astype(np.float32), SR, subtype="PCM_16")
        # foreground-only component of the written mix: (mix - mix[~act] where babble is zero is not clean);
        # use the foreground contribution fg itself (same samples) vs babble contribution gain*babble on act.
        fg_part_rms = rms(fg[act])
        bab_part_rms = rms((gain * babble)[act])
        meas = 20 * np.log10(fg_part_rms) - 20 * np.log10(bab_part_rms)
        print(f"{name} +{snr:.0f} dB: babble window {start:.1f}-{start+dur:.1f} s, "
              f"bab gain {20*np.log10(gain):.2f} dB, "
              f"measured SNR (fg part vs bab part, fg-active samples) {meas:.2f} dB "
              f"(fg {20*np.log10(fg_rms):.1f} dBFS, bab after gain {20*np.log10(gain*bab_rms):.1f} dBFS), "
              f"peak {20*np.log10(float(np.max(np.abs(mix)))+1e-12):.2f} dBFS -> {p.name}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SR = 16000
    src, sr = sf.read(SRC, dtype="float32", always_2d=False)
    assert sr == 16000 and src.ndim == 1, f"unexpected {sr} Hz / ndim {src.ndim}"
    print("source", src.shape[0] / SR, "s")
    for name, (t0, t1) in EXCERPTS.items():
        p = OUT / f"{name}-clean.wav"
        sf.write(p, src[int(t0 * SR):int(t1 * SR)], SR, subtype="PCM_16")
        print(f"{name}-clean.wav {t1-t0:.0f} s -> {p.name}")
        make(src, name, t0, t1)
