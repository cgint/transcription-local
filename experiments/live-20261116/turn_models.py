"""ONNX wrappers for the turn-taking signal: Kuroko (streaming step) + Silero VAD, and the engine that
builds diarization-masked pseudo-channels and feeds `turn_core.TurnTracker`.

Models (gitignored, see README): models/kuroko-stream.onnx (cloud0day3/kuroko, Apache-2.0),
models/silero_vad.onnx (Silero VAD 6.2.3, MIT). Kuroko wants one channel per speaker; we have one
microphone, so per speaker s: own = audio x activity(s), partner = audio x max activity(others).
"""
import math
import pathlib

import numpy as np
import onnxruntime as ort

import turn_core as tc

SR = 16000
TICK = 640          # 40 ms: one Kuroko step
CONTEXT = 500       # answers remembered (20 s)
LAYERS = 8
ANSWERS = ("voice", "claim", "hold")  # first three of the 11 outputs
_TURNS = 1.0 / 10_000 ** (np.arange(32) / 32)
MODELS = pathlib.Path(__file__).resolve().parent / "models"


def _session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # tiny model; leave cores to MLX/ASR
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class SileroStream:
    """Silero VAD on one channel: 512-sample steps (32 ms), 64 samples of context prepended (required)."""

    def __init__(self, session, on=0.5, off=0.35):
        self.s, self.on, self.off = session, on, off
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros((1, 64), np.float32)
        self.buf = np.zeros(0, np.float32)
        self.active = False

    def feed(self, x):
        """Consume samples; returns list of probabilities (one per completed 512 chunk). Updates self.active."""
        self.buf = np.concatenate([self.buf, x])
        out = []
        while len(self.buf) >= 512:
            ch, self.buf = self.buf[:512][None], self.buf[512:]
            o, self.state = self.s.run(None, {"input": np.concatenate([self.ctx, ch], 1), "state": self.state,
                                              "sr": np.array(SR, dtype=np.int64)})
            self.ctx = ch[:, -64:]
            p = float(o[0, 0])
            self.active = p >= self.on if not self.active else p >= self.off
            out.append(p)
        return out


class KurokoMemory:
    """One streaming Kuroko listener: 40 ms of (own, partner) in -> 11 answers about `own` out."""

    def __init__(self, session):
        self.s, self.k = session, 0
        self.last = np.zeros((2, 320), np.float32)
        self.heard = np.zeros((2, 4, 80), np.float32)
        self.mask = np.full(CONTEXT, -1e30, np.float32)
        self.keys = [np.zeros((6, 64, CONTEXT), np.float32) for _ in range(LAYERS)]
        self.vals = [np.zeros((6, CONTEXT, 64), np.float32) for _ in range(LAYERS)]

    def step(self, pair, floor):
        feeds = {"audio": np.concatenate([self.last, pair], axis=1), "floor": floor, "heard": self.heard,
                 "mask": self.mask, "cos": np.cos(self.k * _TURNS).astype(np.float32),
                 "sin": np.sin(self.k * _TURNS).astype(np.float32)}
        for l in range(LAYERS):
            feeds[f"key{l}"], feeds[f"value{l}"] = self.keys[l], self.vals[l]
        ans, self.heard, mk, mv = self.s.run(None, feeds)
        place = self.k % CONTEXT
        for l in range(LAYERS):
            self.keys[l][:, :, place], self.vals[l][:, place] = mk[l], mv[l]
        self.mask[place] = 0.0
        self.last = pair[:, -320:]
        self.k += 1
        return ans


def _mel_filters(mels=80, window=640, low_hz=60.0, high_hz=7600.0):
    """Triangular mel filters as in kuroko.py (Apache-2.0)."""
    lo, hi = (2595.0 * math.log10(1.0 + hz / 700.0) for hz in (low_hz, high_hz))
    edges = 700.0 * (10.0 ** (np.linspace(lo, hi, mels + 2) / 2595.0) - 1.0)
    bins = np.fft.rfftfreq(window, 1.0 / SR)
    rising = (bins[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    falling = (edges[2:, None] - bins[None]) / (edges[2:] - edges[1:-1])[:, None]
    return np.clip(np.minimum(rising, falling), 0.0, None).astype(np.float32)


class FloorEstimator:
    """Room-noise floor per mel band: low percentile of the mono signal's recent band energies.
    Masked channels are digitally silent between speech; the model expects a quiet room (card: raise `floor`)."""

    def __init__(self, pct=10, keep_s=10.0):
        self.f, self.taper = _mel_filters(), np.hanning(640).astype(np.float32)
        self.pct, self.keep = pct, int(keep_s * 50)
        self.hist = []
        self.tail = np.zeros(320, np.float32)
        self.value = np.full(80, 1e-10, np.float32)

    def feed(self, x):
        y = np.concatenate([self.tail, x])
        n = (len(y) - 640) // 320 + 1
        if n > 0:
            w = np.lib.stride_tricks.sliding_window_view(y, 640)[::320][:n]
            self.hist.extend(list((np.abs(np.fft.rfft(w * self.taper, axis=1)) ** 2) @ self.f.T))
            self.hist = self.hist[-self.keep:]
            self.tail = y[n * 320:]
            if len(self.hist) >= 25:
                self.value = np.percentile(np.array(self.hist), self.pct, axis=0).astype(np.float32) + 1e-10
        return self.value


class TurnEngine:
    """audio + diarization track -> Kuroko/VAD -> turn events. Lags the diarizer: it only processes
    audio the diarizer has already covered (masks need the activity of that time).

    mode "masked": per-speaker pseudo-channels (own, partner). mode "room": mono + silence, one 'speaker'.
    use_model False: VAD + timing rules only (the 'pause' baseline); same detector, no Kuroko.
    """

    def __init__(self, n_spk, mode="masked", use_model=True, policy=None, floor="est", leak=0.0,
                 models_dir=MODELS, th=0.5, smooth=160):
        self.mode, self.use_model, self.leak, self.th, self.smooth = mode, use_model, leak, th, smooth
        self.n = 1 if mode == "room" else n_spk
        self.models_dir = pathlib.Path(models_dir)
        self.vad_session = _session(self.models_dir / "silero_vad.onnx")
        self.kur_session = _session(self.models_dir / "kuroko-stream.onnx") if use_model else None
        self.vads, self.mem = {}, {}   # allocated lazily per speaker slot, when it first speaks
        self.tracker = tc.TurnTracker(self.n, policy)
        self.floor_est = FloorEstimator() if (use_model and floor == "est") else None
        self.floor_default = np.full((2, 2, 80), 1e-10, np.float32)
        self.k = 0
        self.prev_raw = None
        self.trace = []          # per tick: (t, sound[n], claim[n], hold[n], voice[n])
        self.events = []

    @property
    def t_done(self):
        return self.k * TICK / SR

    def advance(self, audio, p, frame_s, covered_until):
        """Process all complete ticks that audio and diarization both cover; returns new events."""
        out = []
        limit = int(min(len(audio) / SR, covered_until) * SR) // TICK
        while self.k < limit:
            a, b = self.k * TICK, (self.k + 1) * TICK
            x = audio[a:b]
            if self.mode == "room":
                masks = np.ones((1, TICK), np.float32)
                live = [0]
            else:
                masks, self.prev_raw = tc.pseudo_masks(p, frame_s, self.n, a, b, SR, self.th, prev_raw=self.prev_raw)
                live = [s for s in range(self.n) if s in self.vads or masks[s].max() > 0]
            floor = self.floor_default
            if self.floor_est is not None:
                fl = self.floor_est.feed(x)
                floor = np.broadcast_to(fl, (2, 2, 80)).astype(np.float32)
            claim, hold, voice = ([0.0] * self.n for _ in range(3)) if self.use_model else (None, None, None)
            for s in live:
                pair = np.stack([x, np.zeros_like(x)]) if self.mode == "room" else tc.pseudo_pair(x, masks, s, self.leak)
                if s not in self.vads:
                    self.vads[s] = SileroStream(self.vad_session)
                    if self.use_model:
                        self.mem[s] = KurokoMemory(self.kur_session)
                self.vads[s].feed(pair[0])
                if self.use_model:
                    ans = self.mem[s].step(pair, floor)
                    voice[s], claim[s], hold[s] = float(ans[0]), float(ans[1]), float(ans[2])
            sound = [s in self.vads and self.vads[s].active for s in range(self.n)]
            t = round((self.k + 1) * TICK / SR, 6)
            ev = self.tracker.update(t, sound, claim)
            self.trace.append((t, sound, claim, hold, voice))
            out += ev
            self.k += 1
        self.events += out
        return out
