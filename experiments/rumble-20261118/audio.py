"""Read a slice of a 16 kHz mono 16-bit WAV as float32 (stdlib wave only)."""
import wave
import numpy as np

SR = 16000


def read_slice(path, start_s, dur_s=None):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        w.setpos(int(start_s * SR))
        n = w.getnframes() - w.tell() if dur_s is None else int(dur_s * SR)
        raw = w.readframes(n)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def duration(path):
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()
