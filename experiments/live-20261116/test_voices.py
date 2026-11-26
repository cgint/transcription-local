import json

import numpy as np
import pytest

import voices as vc

SR = 16000
FRAME = 0.08


class Res:
    def __init__(self, p):
        self.speaker_probs = p


class StubDiar:
    """Scripted diarizer with the real one's lag; speech (slots) given as {slot: [(t0, t1)]}."""

    def __init__(self, spans, lag=0.8, n=4):
        self.spans, self.lag, self.n = spans, lag, n

    def init_streaming_state(self):
        return {"fed": 0, "emitted": 0}

    def feed(self, chunk, state, sr, final=False):
        state = dict(state, fed=state["fed"] + len(chunk))
        upto = int(max(0.0, state["fed"] / sr - self.lag) / FRAME)
        rows = []
        for i in range(state["emitted"], upto):
            row = np.zeros(self.n, dtype=np.float32)
            for slot, sp in self.spans.items():
                if any(a <= i * FRAME < b for a, b in sp):
                    row[slot] = 0.95
            rows.append(row)
        state["emitted"] = max(state["emitted"], upto)
        return Res(np.array(rows, dtype=np.float32).reshape(-1, self.n)), state

    @property
    def _processor_config(self):
        raise AssertionError("geometry must be passed in")


def speech(sec, amp=0.1, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(sec * SR)) * amp).astype(np.float32)


def test_spans_from_words_merges_close_words_and_drops_short_spans():
    words = [{"s": 0.3, "e": 0.6, "spk": 0}, {"s": 0.7, "e": 1.5, "spk": 0}, {"s": 2.0, "e": 2.4, "spk": 1},
             {"s": 5.0, "e": 5.4, "spk": 0}, {"s": 9.0, "e": 10.2, "spk": 0}]
    assert vc.spans_from_words(words, 0) == [(0.3, 1.5), (9.0, 10.2)]       # 5.0-5.4 is shorter than 1 s


def test_level_stats_levels_clipping_and_silence():
    st = vc.level_stats(np.concatenate([speech(3, 0.1), np.zeros(SR)]))
    assert -24 < st["rms_active_dbfs"] < -16 and st["clip_frac"] == 0 and st["energy_speech_s"] == pytest.approx(3.0, abs=0.1)
    loud = vc.level_stats(np.ones(SR, dtype=np.float32))
    assert loud["clip_frac"] == 1.0


def test_assess_ok_marginal_refused():
    good = {"rms_active_dbfs": -22.0, "clip_frac": 0.0}
    rep = lambda act, slot=0: {"name": "x", "slot": slot, "share": 1.0, "active_s": act}
    assert vc.assess(good, rep(12.0), [], 0.0)[0] == "OK"
    st, why = vc.assess(good, rep(9.9), [], 0.0)
    assert st == "MARGINAL" and any("record 20" in w for w in why)
    assert vc.assess(good, rep(4.0), [], 0.0)[0] == "REFUSED"
    assert vc.assess({"rms_active_dbfs": -50.0, "clip_frac": 0.0}, rep(12.0), [], 0.0)[0] == "REFUSED"      # far too quiet
    assert vc.assess({"rms_active_dbfs": -5.0, "clip_frac": 0.0}, rep(12.0), [], 0.0)[0] == "REFUSED"       # far too loud
    assert vc.assess({"rms_active_dbfs": -22.0, "clip_frac": 0.02}, rep(12.0), [], 0.0)[0] == "REFUSED"     # clipping
    assert vc.assess(good, rep(12.0, None), ["no_slot:x"], 0.0)[0] == "REFUSED"                              # no own slot
    assert vc.assess(good, rep(12.0), [], 0.3)[0] == "REFUSED"                                               # two voices at once
    assert vc.assess(good, rep(12.0), [], 0.07)[0] == "MARGINAL"


def test_overlap_share():
    p = np.zeros((100, 4), dtype=np.float32)
    p[:50, 0] = 0.9; p[40:60, 1] = 0.9
    assert vc.overlap_share(p, 0.1, 0.0, 6.0) == pytest.approx(10 / 60)       # frames 40-49 have two voices, 60 active
    assert vc.overlap_share(p, 0.1, 7.0, 9.0) == 0.0


def test_enrollment_check_runs_priming_on_the_clip_alone():
    d = StubDiar({0: [(0.0, 12.0)]})
    r = vc.enrollment_check(d, "Alex", np.concatenate([speech(12.0)]), frame_s=FRAME, n_spk=4)
    assert r["verdict"] == "OK" and r["slot"] == 0 and r["speech_s"] > 10


def test_enrollment_check_refuses_when_the_clip_gets_no_slot():
    r = vc.enrollment_check(StubDiar({}), "Alex", speech(12.0), frame_s=FRAME, n_spk=4)
    assert r["verdict"] == "REFUSED" and r["slot"] is None


def test_load_voices_prime_args_dir_names_order_and_duplicates(tmp_path):
    import priming_core as pc
    pc.write_wav(tmp_path / "b.wav", speech(1.0)); pc.write_wav(tmp_path / "a.wav", speech(1.0, seed=1))
    (tmp_path / "a.json").write_text(json.dumps({"name": "Alice"}))
    pc.write_wav(tmp_path / "c.wav", speech(1.0, seed=2))
    out = vc.load_voices([f"Zed={tmp_path / 'c.wav'}"], tmp_path)
    assert [n for n, _ in out] == ["Zed", "Alice", "b", "c"]          # explicit first, then dir sorted by file name; no .json -> file stem
    with pytest.raises(ValueError, match="duplicate"):
        vc.load_voices([f"Alice={tmp_path / 'c.wav'}"], tmp_path)
    with pytest.raises(ValueError, match="NAME=clip.wav"):
        vc.load_voices(["nonsense"], None)
    assert vc.load_voices([], None) == []


def test_write_voice_pair(tmp_path):
    vc.write_voice(tmp_path, "me", speech(1.0), "Alex", "src", [(0.0, 1.0)])
    meta = json.loads((tmp_path / "me.json").read_text())
    assert meta["name"] == "Alex" and meta["source"] == "src" and meta["spans"] == [[0.0, 1.0]] and meta["seconds"] == 1.0
    assert (tmp_path / "me.wav").exists()
