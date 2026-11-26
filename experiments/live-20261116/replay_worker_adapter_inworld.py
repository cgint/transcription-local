"""Inworld voice-isolator adapter (Track A2, real runtime).

Reads a RIFF/WAVE PCM16 mono 16 kHz file by path (passed as --in), isolates
with the pinned offline checkpoint (voice-isolator-v1, package 1.0.0,
MPS/fp32), and writes isolated audio as 16 kHz mono PCM16 WAV. The frame count
is preserved exactly by zero-pad/truncation to the input length.

The input WAV is passed as a CLI path (not stdin) so the caller's
process-group timeout always bounds the full call -- there is no blocking
stdin write that could outlive it.

Usage: python replay_worker_adapter_inworld.py --in FILE --out FILE --frames N
Exit 0 on success, 1 on failure. No transcript or audio content is printed.
"""
import argparse
import os
import struct
import sys

import numpy as np

EXPECTED_PKG_VERSION = "1.0.0"
CHECKPOINT = "voice-isolator-v1"
SR = 16000


def _read_pcm16_mono_16k(path, frames):
    """Strict read of a RIFF/WAVE PCM16 mono 16 kHz file.

    Returns the raw PCM16 bytes (exactly frames * 2). Raises ValueError on
    any deviation (this adapter is only ever fed the worker's own clip).
    """
    with open(path, "rb") as f:
        head = f.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    fsize = os.path.getsize(path)
    declared = struct.unpack("<I", head[4:8])[0]
    if fsize < 8 + declared:
        raise ValueError("truncated RIFF file")
    with open(path, "rb") as f:
        pos = 12
        fmt = None
        data = None
        while pos + 8 <= fsize:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                raise ValueError("truncated chunk header")
            cid, sz = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if pos + 8 + sz > fsize:
                raise ValueError(f"truncated chunk {cid!r}")
            if cid == b"fmt ":
                fmt = f.read(sz)
            elif cid == b"data":
                data = (pos + 8, sz)
            pos += 8 + sz + (sz & 1)
    if fmt is None or len(fmt) < 16:
        raise ValueError("missing/short fmt chunk")
    audio_fmt, channels, rate, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    if audio_fmt != 1 or channels != 1 or rate != SR or bits != 16:
        raise ValueError("not PCM16 mono 16 kHz")
    if data is None:
        raise ValueError("missing data chunk")
    # seek+read INSIDE the open block (file is still open)
    with open(path, "rb") as f:
        f.seek(data[0])
        raw = f.read(data[1])
    if len(raw) < frames * 2:
        raise ValueError("input too short for frame count")
    return raw[:frames * 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, required=True)
    args = ap.parse_args()
    import importlib.metadata as im
    from inworld import voice_isolation

    pkg = im.version("inworld-voice-isolation")
    if pkg != EXPECTED_PKG_VERSION:
        print(f"inworld-voice-isolation {pkg} != pinned {EXPECTED_PKG_VERSION}",
              file=sys.stderr)
        return 1
    try:
        data = _read_pcm16_mono_16k(args.inp, args.frames)
    except (ValueError, OSError) as e:
        print(f"inworld adapter: bad input {e}", file=sys.stderr)
        return 1
    if len(data) != args.frames * 2:
        print("inworld adapter: input byte count mismatch", file=sys.stderr)
        return 1
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    iso = voice_isolation.VoiceIsolator(CHECKPOINT, mode="offline",
                                        device="mps", precision="fp32")
    y = np.asarray(iso.isolate(samples, SR, output_sample_rate=SR),
                   dtype=np.float32)
    if y.shape[0] < args.frames:
        y = np.pad(y, (0, args.frames - y.shape[0]))
    elif y.shape[0] > args.frames:
        y = y[:args.frames]
    pcm = np.clip(np.round(y * 32768.0), -32768, 32767).astype("<i2")
    tmp = args.out + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + 2 * args.frames))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", 2 * args.frames))
        f.write(pcm.tobytes())
    os.replace(tmp, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
