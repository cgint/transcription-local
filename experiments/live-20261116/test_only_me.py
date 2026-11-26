"""Only-me view: which words are mine, my text, slot resolution (pure) + Session label events (stub diarizer)."""
import numpy as np
import pytest

import only_me as om
import server
from test_server_priming import FRAME, SR, StubDiar, models, voice


def test_resolve_me_default_lowest_slot_name_and_errors():
    assert om.resolve_me({}, None) is None
    assert om.resolve_me({}, "A") is None                       # nothing primed: no me
    assert om.resolve_me({2: "B", 0: "A"}) == (0, "A")
    assert om.resolve_me({2: "B", 0: "A"}, "B") == (2, "B")
    with pytest.raises(ValueError, match="not primed"):
        om.resolve_me({0: "A"}, "Zed")


def test_mine_only_primed_slot_background_none_other_slot_excluded():
    assert om.mine(0, False, 0) and om.mine(0, True, 0)
    assert not om.mine(1, False, 0) and not om.mine(-1, False, 0) and not om.mine(None, False, 0)
    assert om.mine(0, True, 0, fills=True) and not om.mine(0, True, 0, fills=False)
    assert om.mine(0, False, 0, fills=False)
    assert not om.mine(0, False, None)                          # no me: nothing is mine (fail closed)


def W(i, w, s, me=True, para=None):
    return {"id": i, "w": w, "s": s, "e": s + 0.3, "me": me, "para": para}


def test_me_text_only_my_words_paragraph_on_para_flag():
    ws = [W(0, "Hello", 0, True, True), W(1, "TV", 0.4, False), W(2, "there", 0.8, True, False),
          W(3, "Next", 5.0, True, True), W(4, "bit", 5.4, True, False)]
    assert om.me_text(ws) == "Hello there\n\nNext bit"


def test_me_text_pause_fallback_without_turn_signal():
    ws = [W(0, "a", 0.0), W(1, "b", 0.5), W(2, "c", 3.0), W(3, "d", 3.4)]   # para None: --turns off -> gap >= 2.0 s starts a paragraph
    assert om.me_text(ws) == "a b\n\nc d"
    assert om.me_text(ws, para_gap=5.0) == "a b c d"
    assert om.me_text([W(0, "x", 0, False)]) == ""


# --- Session: `me` on the label events ---
def _session(slot_at, **kw):
    s = server.Session(models(StubDiar(slot_at)), None, primes=[voice()], **kw)
    return s


def _label(s, words, secs):
    s.audio = np.full(int(secs * SR), 0.05, dtype=np.float32)
    s._diar(s.audio, False)
    for i, (w, a, b) in enumerate(words):
        s.words.append({"id": i, "w": w, "s": a, "e": b, "spk": None})
        s.pending.append(i)
    return {e["id"]: e for e in s._resolve_pending(final=True) if e["type"] == "label"}


def test_label_me_flag_primed_slot_other_slot_background():
    OFF = 14.0
    def slot_at(t):
        live = t - OFF
        if t < 12.0:
            return 0
        if 1.0 <= live < 2.0:
            return 0                       # me
        if 3.0 <= live < 4.0:
            return 1                       # someone else
        return None
    s = _session(slot_at)
    ev = _label(s, [("mine", 1.1, 1.9), ("theirs", 3.1, 3.9), ("nobody", 6.0, 6.5)], 8.0)
    assert ev[0]["spk"] == 0 and ev[0]["me"] is True
    assert ev[1]["spk"] == 1 and ev[1]["me"] is False
    assert ev[2]["me"] is False                                  # nothing under it: background / loud-speakerless, never mine


def test_label_me_flag_absent_without_priming():
    s = server.Session(models(StubDiar(lambda t: None)), None)
    assert s.me is None and s.config_event(turns="off")["me"] is None


def test_config_event_carries_me_and_default_mode():
    s = _session(lambda t: 0 if t < 12.0 else None)
    c = s.config_event(turns="pause", only_me=True)
    assert c["me"] == {"slot": 0, "name": "Alex"} and c["only_me"] is True
    s2 = _session(lambda t: 0 if t < 12.0 else None, me_name="Alex")
    assert s2.me == (0, "Alex")


def test_unknown_me_name_refuses_session():
    with pytest.raises(ValueError, match="not primed"):
        _session(lambda t: 0 if t < 12.0 else None, me_name="Zed")


def test_neighbour_fill_counts_as_mine_and_can_be_switched_off():
    OFF = 14.0
    slot_at = lambda t: 0 if (t < 12.0 or 1.0 <= t - OFF < 2.0) else None
    # a loud word with no speaker under it, right after my speech (<= 1 s gap) is filled into my slot
    s = _session(slot_at)
    ev = _label(s, [("mine", 1.1, 1.9), ("tail", 2.3, 2.6)], 6.0)
    assert ev[1]["filled"] and ev[1]["spk"] == 0 and ev[1]["me"] is True
    s2 = _session(slot_at, me_fills=False)
    ev2 = _label(s2, [("mine", 1.1, 1.9), ("tail", 2.3, 2.6)], 6.0)
    assert ev2[1]["spk"] == 0 and ev2[1]["filled"] and ev2[1]["me"] is False and ev2[0]["me"] is True


# --- scorer (verify_only_me.py): lost words stay in the denominator; variants ---
def test_scorer_counts_lost_words_and_variants():
    import verify_only_me as vo
    ws = [
        {"s": 0.0, "e": 0.4, "spk": 0, "me": True, "filled": False},    # mine, kept
        {"s": 0.5, "e": 0.9, "spk": -1, "me": False, "filled": False},  # mine, lost to background
        {"s": 1.0, "e": 1.4, "spk": 0, "me": True, "filled": True},     # mine, kept only as a fill (both neighbours: -1 / other -> not both-sides)
        {"s": 9.0, "e": 9.4, "spk": 0, "me": True, "filled": True},     # other's, leaked via a fill
        {"s": 9.5, "e": 9.9, "spk": 1, "me": False, "filled": False},   # other's, not leaked
        {"s": 20.0, "e": 20.4, "spk": 0, "me": True, "filled": False},  # unscored
    ]
    truth = {"me": [(0.0, 2.0)], "other": [(8.0, 10.0)]}
    r = vo.score(ws, lambda w: vo.classify_time(truth, w), 0)
    assert (r["my_words"], r["other_words"], r["unscored"]) == (3, 2, 1)
    assert r["shipped"]["kept"] == 2 and r["shipped"]["leaked"] == 1 and r["shipped"]["kept_pct"] == 66.7
    assert r["strict"]["kept"] == 1 and r["strict"]["leaked"] == 0
    assert r["both-sides"]["kept"] == 1 and r["both-sides"]["leaked"] == 0
    assert r["my_words_lost_as"] == {"background": 1, "unlabelled": 0, "other_slot": 0} and r["leaked_words_filled"] == 1
