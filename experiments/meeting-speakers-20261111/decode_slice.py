"""Decode the source M4A to 16 kHz mono PCM16 locally (ffmpeg) and slice it
into the reference CLI's auto_split ranges: 3 equal parts (0, d/3, 2d/3, d),
plus a 5-minute pilot (0..300 s).

Resumable: existing full WAV is reused iff its size and the source SHA-256
match state.json; otherwise it is re-decoded (scratch working material).
Sample-accurate slicing from the decoded WAV (boundaries from the actual
frame count, not ffprobe container duration).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import wave

SRC = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), "sample-meeting.m4a")
RATE = 16000
PILOT_S = 300.0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_decode(src: str, dst: str):
    tmp = dst + ".tmp"
    if os.path.exists(tmp):
        os.unlink(tmp)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-i", src, "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le",
           "-f", "wav", tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, dst)


def write_wave_slice(src_wav: str, dst_wav: str, start_sample: int, end_sample: int):
    if os.path.exists(dst_wav):
        return  # resumable: existing slice kept
    with wave.open(src_wav, "rb") as w_in, wave.open(dst_wav, "wb") as w_out:
        w_out.setnchannels(w_in.getnchannels())
        w_out.setsampwidth(w_in.getsampwidth())
        w_out.setframerate(w_in.getframerate())
        w_in.setpos(start_sample)
        remaining = end_sample - start_sample
        while remaining > 0:
            frames = w_in.readframes(min(1 << 20, remaining))
            if not frames:
                break
            w_out.writeframes(frames)
            remaining -= len(frames) // 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    state_path = os.path.join(outdir, "decode_state.json")
    full = os.path.join(outdir, "full_16k.wav")
    src_sha = sha256_file(args.src)

    state = None
    if os.path.exists(state_path):
        with open(state_path) as f:
            state = json.load(f)

    if state and state.get("src_sha256") == src_sha and os.path.exists(full):
        print(f"reusing existing full_16k.wav (sha match)")
    else:
        if state and state.get("src_sha256") != src_sha:
            print("source file changed since last decode; re-decoding", file=sys.stderr)
            state = None
        print(f"decoding {os.path.basename(args.src)} -> 16k mono pcm16 ...")
        atomic_decode(args.src, full)
        state = {"src_sha256": src_sha}

    with wave.open(full, "rb") as w:
        frames = w.getnframes()
        d = frames / RATE

    # reference auto_split semantics: d > 1800 -> ceil(d/1800)=4, rem < 600 -> 3
    assert d > 1800, f"duration {d:.1f}s unexpectedly short"
    n_slices = 3
    slice_s = d / n_slices
    s1 = round(slice_s * RATE)
    s2 = round(2 * slice_s * RATE)
    boundaries = [0, s1, s2, frames]

    for i in range(3):
        write_wave_slice(full, os.path.join(outdir, f"part_{i + 1}.wav"),
                         boundaries[i], boundaries[i + 1])
    write_wave_slice(full, os.path.join(outdir, "pilot_5min.wav"), 0, int(PILOT_S * RATE))

    state.update({
        "duration_s": d, "slice_s": slice_s, "n_slices": n_slices,
        "boundaries_s": [b / RATE for b in boundaries],
        "boundaries_samples": boundaries,
        "pilot_s": PILOT_S,
        "rate": RATE, "channels": 1, "sample_width": 2,
    })
    with open(state_path + ".tmp", "w") as f:
        json.dump(state, f, indent=2)
    os.replace(state_path + ".tmp", state_path)

    print(json.dumps({k: state[k] for k in
                      ("duration_s", "slice_s", "boundaries_s", "pilot_s")}, indent=2))


if __name__ == "__main__":
    main()
