import numpy as np
import pytest

import turn_models as tm

pytestmark = pytest.mark.skipif(not (tm.MODELS / "kuroko-stream.onnx").exists(), reason="ONNX models not downloaded (see README)")


def fake_track(n_frames, n_spk=8, active=0):
    p = np.zeros((n_frames, n_spk), np.float32)
    p[:, active] = 0.9
    return p


def test_engine_allocates_only_active_slots_and_answers_are_probabilities():
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(16000 * 3) * 0.05).astype(np.float32)
    p = fake_track(300)                                   # 10 ms frames, speaker 0 talks for 3 s
    eng = tm.TurnEngine(8, mode="masked", use_model=True)
    eng.advance(audio, p, 0.01, 3.0)
    assert sorted(eng.vads) == [0] and sorted(eng.mem) == [0]
    assert len(eng.trace) == 75                           # 3 s / 40 ms
    claim = np.array([t[2][0] for t in eng.trace])
    assert claim.min() >= 0.0 and claim.max() <= 1.0


def test_engine_only_processes_audio_the_diarizer_has_covered():
    audio = np.zeros(16000 * 2, np.float32)
    eng = tm.TurnEngine(8, mode="masked", use_model=False)
    eng.advance(audio, fake_track(100), 0.01, 1.0)        # diarization covers 1 s of 2 s audio
    assert eng.t_done == 1.0 and eng.mem == {}            # no model in pause mode
    eng.advance(audio, fake_track(200), 0.01, 2.0)
    assert eng.t_done == 2.0


def test_room_engine_runs_without_diarizer():
    audio = np.zeros(16000, np.float32)
    eng = tm.TurnEngine(1, mode="room", use_model=False)
    eng.advance(audio, None, 0.0, float("inf"))
    assert eng.t_done == 1.0 and sorted(eng.vads) == [0]
