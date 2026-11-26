"""Path constants and audio-slice helpers for the MLX4 meeting test.

All private audio paths are inside the project (gitignored via
`transcripts/test-ot-*`). No audio bytes or transcript text leave this
process.
"""
import array
import hashlib
import os
import shutil
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TRANSCRIPTS = os.path.join(PROJECT, "transcripts")

# The 91-minute private meeting recording (M4A). At the project root.
MEETING_M4A = os.path.join(PROJECT, "sample-meeting.m4a")

# The 20-second smoke clip (16 kHz mono PCM16 WAV), reused from the BF16
# and Parakeet baselines.
SMOKE_WAV = os.path.join(TRANSCRIPTS, "test-ot-meeting-20s.wav")

# Private per-interval output prefix. Each published transcript carries
# the MLX4 + meeting + model + interval markers so it is never confused
# with the BF16 baseline outputs.
OUT_PREFIX = "test-ot-mlx4-meeting"

# Output directory for scratch WAV slices we carve out of the M4A for
# supervised inference. These are gitignored (transcripts/test-ot-*).
SLICE_DIR = os.path.join(TRANSCRIPTS, "mlx4-slices")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def meeting_sha256() -> str:
    return sha256_file(MEETING_M4A)


def ensure_slice_dir() -> None:
    os.makedirs(SLICE_DIR, exist_ok=True)


def m4a_duration_s(path: str) -> float:
    """Duration in seconds via ffprobe (fallback: afinfo)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return float(out)
    except (FileNotFoundError, subprocess.CalledProcessError):
        out = subprocess.run(
            ["afinfo", path], capture_output=True, text=True, check=True,
        ).stdout
        for line in out.splitlines():
            if "estimated duration" in line:
                return float(line.split("estimated duration:")[1].strip().split()[0])
        raise RuntimeError(f"could not determine duration of {path}")


def slice_m4a_to_wav(m4a_path: str, start_s: float, end_s: float,
                     out_wav: str, rate: int = 16000) -> dict:
    """Cut [start_s, end_s) from an M4A and write 16 kHz mono PCM16 WAV.

    Returns a stats dict (no audio bytes).
    Uses ffmpeg -ss/-to with -ar 16000 -ac 1 -sample_fmt s16.
    """
    ensure_slice_dir()
    if os.path.exists(out_wav):
        raise FileExistsError(f"refusing to overwrite existing slice {out_wav}")
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "error",
        "-ss", f"{start_s:.3f}", "-to", f"{end_s:.3f}",
        "-i", m4a_path,
        "-ar", str(rate), "-ac", "1", "-sample_fmt", "s16",
        "-f", "wav", out_wav,
    ]
    subprocess.run(cmd, check=True)
    with wave.open(out_wav, "rb") as w:
        n = w.getnframes()
        sr = w.getframerate()
        ch = w.getnchannels()
    if ch != 1 or sr != rate:
        raise RuntimeError(f"unexpected slice format: {sr} Hz {ch} ch")
    return {"path": out_wav, "start_s": start_s, "end_s": end_s,
            "n_samples": n, "rate": rate, "duration_s": n / rate}


def wav_duration_s(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / w.getframerate()


def wav_samples(path: str) -> list:
    """Read a 16-bit mono WAV into a list of int samples."""
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        data = w.readframes(w.getnframes())
    a = array.array("h")
    a.frombytes(data)
    return list(a)
