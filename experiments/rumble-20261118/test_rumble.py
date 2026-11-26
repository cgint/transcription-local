import numpy as np
import rumble


def test_ctl_defaults_and_flags():
    assert rumble.ctl() == "<digits><nofiller><verbatim>"
    assert rumble.ctl(digits=False, filler=True, verbatim=False) == "<nodigits><filler><noverbatim>"


def test_parse_language_prefix():
    assert rumble.parse("language German<asr_text>Hallo Welt") == ("German", "Hallo Welt")
    assert rumble.parse(" Hallo ") == (None, "Hallo")


def test_split_chunks_covers_audio_and_cuts_in_quiet_spot():
    sr = rumble.SR
    wav = np.random.default_rng(0).normal(0, 0.1, 100 * sr).astype(np.float32)
    wav[int(29.5 * sr):int(29.8 * sr)] = 0.0     # silence near the 30 s boundary
    spans = rumble.split_chunks(wav, 30.0)
    assert spans[0][0] == 0.0 and abs(spans[-1][1] - 100.0) < 1e-6
    assert all(abs(a[1] - b[0]) < 1e-9 for a, b in zip(spans, spans[1:]))
    assert 29.4 < spans[0][1] < 29.9
    assert max(t1 - t0 for t0, t1 in spans) <= 34.0
