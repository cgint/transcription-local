import numpy as np

import turn_core as tc

DT = 0.04


def run(n_spk, spans, claim_fn=None, end=12.0, policy=None):
    """spans: {spk: [(start, end), ...]} sound; claim_fn(t, spk) -> probability or None for 'no model'."""
    tr = tc.TurnTracker(n_spk, policy)
    ev, t = [], 0.0
    while t < end:
        t = round(t + DT, 6)
        sound = [any(a < t - 1e-9 <= b for a, b in spans.get(i, [])) for i in range(n_spk)]
        claim = None if claim_fn is None else [claim_fn(t, i) for i in range(n_spk)]
        ev += tr.update(t, sound, claim)
    return ev


def types(ev, k):
    return [e for e in ev if e["type"] == k]


def test_turn_end_by_timer_when_nobody_replies():
    ev = run(2, {0: [(1.0, 3.0)]}, end=8.0)
    te = types(ev, "turn_end")
    assert len(te) == 1 and te[0]["reason"] == "timer" and te[0]["spk"] == 0
    assert 3.0 + 2.45 <= te[0]["t"] <= 3.0 + 2.45 + 0.1


def test_turn_end_when_partner_takes_over_with_claim():
    # A talks 1-3 s, B starts at 3.4 s; with a model claim >= 0.5 the turn ends ~0.32 s after B's onset
    claim = lambda t, i: 0.8 if i == 1 and t > 3.4 else 0.0
    spans = {0: [(1.0, 3.0)], 1: [(3.4, 6.0)]}
    with_model = types(run(2, spans, claim), "turn_end")[0]
    no_model = types(run(2, spans, None), "turn_end")[0]
    assert with_model["reason"] == "claim" and no_model["reason"] == "partner"
    assert with_model["t"] < no_model["t"]  # model commits earlier
    assert abs(no_model["t"] - (3.4 + 1.5)) < 0.1


def test_speaker_resumes_drops_candidate():
    ev = run(2, {0: [(1.0, 3.0), (3.5, 6.0)]}, end=9.0)
    te = types(ev, "turn_end")
    assert [e["stop"] for e in te] == [6.0]  # only the final stop commits


def test_backchannel_is_short_sound_during_partner_turn():
    spans = {0: [(1.0, 6.0)], 1: [(3.0, 3.5)]}
    ev = run(2, spans, lambda t, i: 0.1)
    bc = types(ev, "backchannel")
    assert len(bc) == 1 and bc[0]["spk"] == 1 and bc[0]["over"] == 0
    assert types(ev, "interrupt") == []


def test_interruption_by_claim_and_by_length():
    spans = {0: [(1.0, 8.0)], 1: [(3.0, 6.0)]}
    by_claim = types(run(2, spans, lambda t, i: 0.95 if i == 1 and t > 3.4 else 0.0), "interrupt")
    by_len = types(run(2, spans, None), "interrupt")
    assert by_claim[0]["reason"] == "claim" and by_len[0]["reason"] == "length"
    assert by_claim[0]["t"] < by_len[0]["t"] and abs(by_len[0]["t"] - 4.3) < 0.1


def test_turn_start_needs_quiet_before_and_confirmation():
    spans = {0: [(2.0, 4.0)], 1: [(3.0, 5.0)]}
    ev = run(2, spans, None)
    starts = types(ev, "turn_start")
    assert [e["spk"] for e in starts] == [0]  # B started while A talked: not a turn start


def test_masks_follow_frames_and_pair_swaps_partner():
    p = np.zeros((10, 2), np.float32)
    p[:5, 0], p[5:, 1] = 0.9, 0.9  # speaker 0 first half, speaker 1 second
    m, prev = tc.pseudo_masks(p, 0.1, 2, 0, 16000, th=0.5, smooth=16)
    assert m.shape == (2, 16000) and prev.shape == (2, 15)
    assert m[0, 4000] == 1.0 and m[0, 12000] == 0.0 and m[1, 12000] == 1.0
    audio = np.ones(16000, np.float32)
    pair0 = tc.pseudo_pair(audio, m, 0)
    assert pair0[0, 4000] == 1.0 and pair0[1, 4000] == 0.0 and pair0[1, 12000] == 1.0 and pair0[0, 12000] == 0.0


def test_masks_streaming_equals_one_shot():
    rng = np.random.default_rng(0)
    p = rng.random((20, 3)).astype(np.float32)
    whole, _ = tc.pseudo_masks(p, 0.1, 3, 0, 32000, smooth=16)
    a, prev = tc.pseudo_masks(p, 0.1, 3, 0, 1000, smooth=16)
    b, _ = tc.pseudo_masks(p, 0.1, 3, 1000, 32000, smooth=16, prev_raw=prev)
    np.testing.assert_allclose(np.concatenate([a, b], axis=1), whole, atol=1e-6)


def w(i, word, s, e, spk):
    return {"id": i, "w": word, "s": s, "e": e, "spk": spk}


def test_paragraph_breaks_turn_based():
    words = [w(0, "a", 0.0, 0.5, 0), w(1, "b", 0.6, 1.0, 0), w(2, "c", 2.0, 2.5, 1), w(3, "d", 5.0, 5.4, 0)]
    ev = [{"type": "turn_end", "spk": 0, "stop": 1.0, "t": 3.5, "reason": "partner"}]
    assert tc.paragraph_breaks(words, ev) == [0, 2, 3]
    assert tc.pause_breaks(words, 1.0) == [0, 2, 3]


def test_backchannel_words_and_suspicious_changes():
    words = [w(0, "ja", 3.0, 3.3, 1), w(1, "weiter", 3.4, 4.0, 0)]
    ev = [{"type": "backchannel", "spk": 1, "start": 2.95, "end": 3.35, "t": 3.7, "over": 0}]
    assert tc.backchannel_words(words, ev) == {0}
    sw = [w(0, "a", 0.0, 1.0, 0), w(1, "b", 1.1, 1.5, 1)]
    assert tc.suspicious_changes(sw, []) == [1]
    assert tc.suspicious_changes(sw, [{"type": "turn_end", "spk": 0, "stop": 1.0, "t": 3.5}]) == []
    assert tc.suspicious_changes(sw, [{"type": "turn_start", "spk": 1, "onset": 1.1, "t": 1.7}]) == []
