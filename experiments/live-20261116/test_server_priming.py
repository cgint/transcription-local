"""Session + voice priming with a stub diarizer (no model weights)."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

import server

SR, FRAME = 16000, 0.08


class Res:
    def __init__(self, p):
        self.speaker_probs = p


class StubDiar:
    """Slot per absolute audio time (priming + live, one continuous timeline), emitted with the real diarizer's lag."""

    def __init__(self, slot_at, lag=0.8, n=4):
        self.slot_at, self.lag, self.n, self.finals = slot_at, lag, n, []

    def init_streaming_state(self):
        return {"fed": 0, "emitted": 0}

    def feed(self, chunk, state, sr, final=False):
        self.finals.append(final)
        state = dict(state, fed=state["fed"] + len(chunk))
        upto = int(max(0.0, state["fed"] / sr - self.lag) / FRAME)
        rows = []
        for i in range(state["emitted"], upto):
            row = np.zeros(self.n, dtype=np.float32)
            s = self.slot_at(i * FRAME)
            if s is not None:
                row[s] = 0.95
            rows.append(row)
        state["emitted"] = max(state["emitted"], upto)
        return Res(np.array(rows, dtype=np.float32).reshape(-1, self.n)), state


def models(diar):
    return SimpleNamespace(diar=diar, frame_s=FRAME, n_spk=4, asr=None, asr_id="stub")


def voice(sec=12.0):
    return ("Alex", np.full(int(sec * SR), 0.05, dtype=np.float32))


def test_no_prime_is_the_previous_behaviour():
    s = server.Session(models(StubDiar(lambda t: None)), None)
    assert s.track.skip == 0 and s.named == {} and s.primed == {} and s.name_events() == []
    assert s.state == {"fed": 0, "emitted": 0} and s.track.p.shape == (0, 4)


def test_primed_session_names_the_slot_and_aligns_live_times():
    OFFSET = 14.0              # 12 s clip + 2 s trailing silence (already a whole number of 0.08 s frames)

    def slot_at(t):            # priming: clip 0..12 s -> slot 0. Live audio (after OFFSET): someone else speaks at live 1..2 s -> slot 1
        if t < 12.0:
            return 0
        return 1 if 1.0 <= t - OFFSET < 2.0 else None
    d = StubDiar(slot_at)
    s = server.Session(models(d), None, primes=[voice()])
    assert s.track.skip * FRAME == pytest.approx(OFFSET)
    assert s.primed == {0: "Alex"} and s.named == {0: "Alex"}
    assert s.name_events() == [{"type": "name", "spk": 0, "name": "Alex", "primed": True}]
    assert s.track.skip > 0 and s.track.covered_until == 0.0 and not any(d.finals)
    s.audio = np.zeros(int(4.0 * SR), dtype=np.float32)
    s._diar(s.audio, False)
    assert s.track.speaker_for(1.1, 1.9) == 1                # live time, not priming time
    assert s.track.speaker_for(0.1, 0.9) is None


def test_primed_name_is_not_replaced_by_the_name_finder():
    s = server.Session(models(StubDiar(lambda t: 0 if t < 12.0 else None)), None, primes=[voice()])
    assert s._intro(0, "Ich") == [] and s.named[0] == "Alex"
    out = []
    for w in "Hallo ich bin Alice".split():
        out += s._intro(1, w)                                 # an unprimed slot still gets its introduction
    assert out == [{"type": "name", "spk": 1, "name": "Alice"}]


def test_prime_failure_refuses_the_session():
    with pytest.raises(server.PrimeError, match="no_slot:Alex"):
        server.Session(models(StubDiar(lambda t: None)), None, primes=[voice()])


def test_startup_refuses_a_clip_the_enrollment_check_refuses():
    quiet = ("Alex", np.full(int(12 * SR), 0.0005, dtype=np.float32))       # -66 dBFS: far below the sane band
    pr = server.prime_diarizer(models(StubDiar(lambda t: 0 if t < 12.0 else None)), [quiet])
    with pytest.raises(server.PrimeError, match="refused by the enrollment check.*level"):
        server.describe_primes(pr, [quiet])
    good = voice()
    pr = server.prime_diarizer(models(StubDiar(lambda t: 0 if t < 12.0 else None)), [good])
    assert server.describe_primes(pr, [good])[0].startswith("primed: Alex -> slot 0")
