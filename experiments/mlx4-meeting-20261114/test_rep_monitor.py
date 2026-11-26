"""Model-free tests for repetition monitoring/cutoff and slice retry planning.

No model, no MPS: the repetition monitor operates on plain token-id lists and
a stop callback; slice planning is pure arithmetic on decode_state boundaries.
This is the TDD-first half of the approved part2-retry approach: tests exist
before implementation and must fail until rep_monitor.py is written.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
try:
    from rep_monitor import (  # noqa: F402
        RepMonitor, analyze_text, plan_part2_slices,
    )
except ImportError:
    RepMonitor = analyze_text = plan_part2_slices = None


# --------------------------------------------------------------- planning

DECODE_STATE = {
    "slice_s": 1832.4195625,
    "boundaries_s": [0.0, 1832.4195625, 3664.839125, 5497.2586875],
    "boundaries_samples": [0, 29318713, 58637426, 87956139],
    "rate": 16000,
}


def test_plan_part2_slices_three_equal():
    assert RepMonitor is not None, "rep_monitor module missing (implement it)"
    slices = plan_part2_slices(DECODE_STATE)
    assert len(slices) == 3
    total = sum(s["end_sample"] - s["start_sample"] for s in slices)
    a, b = DECODE_STATE["boundaries_samples"][1], DECODE_STATE["boundaries_samples"][2]
    assert total == b - a, "slices must exactly tile the part2 sample range"
    durs = [s["end_sample"] - s["start_sample"] for s in slices]
    assert max(durs) - min(durs) <= 1, f"slices must be (near-)equal: {durs}"
    for s in slices:
        assert s["duration_s"] == pytest.approx((s["end_sample"] - s["start_sample"]) / 16000)
        assert s["max_new_tokens"] == 8192
    # first slice starts exactly at the part2 start
    assert slices[0]["start_sample"] == a
    # slice time ranges are consecutive, no overlap
    for x, y in zip(slices, slices[1:]):
        assert x["end_sample"] == y["start_sample"]


def test_plan_part2_slices_labels():
    slices = plan_part2_slices(DECODE_STATE)
    assert [s["label"] for s in slices] == ["part2-slice1", "part2-slice2", "part2-slice3"]


def test_plan_part3_slice_is_original_range():
    from rep_monitor import plan_part3_slice
    p3 = plan_part3_slice(DECODE_STATE)
    assert p3["start_sample"] == DECODE_STATE["boundaries_samples"][2]
    assert p3["end_sample"] == DECODE_STATE["boundaries_samples"][3]
    assert p3["label"] == "part3"


# ------------------------------------------------------- repetition analyzer

def test_analyze_text_clean_text():
    text = ("Ich weiß nicht, ob das funktioniert. <spk:0> Ja, genau. "
            "<spk:1> Mmh, gut. <spk:0> Und dann? <spk:1> Dann schauen wir "
            "mal, was passiert. Das ist eine gute Frage. <spk:0> Okay, "
            "einverstanden, dann machen wir es so. <spk:1> Stimmt, genau.")
    r = analyze_text(text)
    assert r["n_words"] > 30
    assert r["trigram_repeat_rate"] < 0.2
    assert r["max_8gram_count"] <= 2
    assert r["max_tag_density_window"] < 0.2
    assert not r["loop_detected"]


def test_analyze_text_part2_style_loop():
    # synthetic replica of the observed part2 pathology: rigid
    # <spk:1> Hm. loop after a short healthy prefix; the 600-word tail is
    # pure loop, so the tail trigram rate must be near 1.0
    text = ("<spk:0> Ich weiß nicht, ob das funktioniert. "
            + "<spk:1> Hm. " * 3000).strip()
    r = analyze_text(text)
    assert r["trigram_repeat_rate"] > 0.95
    assert r["max_8gram_count"] > 300
    assert r["max_tag_density_window"] >= 0.5
    assert r["loop_detected"] is True


def test_analyze_text_counts_match():
    text = "<spk:0> a b c. <spk:1> d e f. <spk:0> g h i."
    r = analyze_text(text)
    assert r["n_words"] == 12
    assert r["speaker_tags"]["spk:0"] == 2
    assert r["speaker_tags"]["spk:1"] == 1


def test_analyze_text_empty():
    r = analyze_text("")
    assert r["n_words"] == 0
    assert r["loop_detected"] is False
    assert r["trigram_repeat_rate"] == 0.0


# ------------------------------------------------------------ live monitor

class _FakeStop:
    def __init__(self):
        self.called = 0

    def __call__(self):
        self.called += 1


def _monitor(**kw):
    return RepMonitor(**kw) if kw else RepMonitor()


def test_monitor_clean_stream_no_stop():
    m = _monitor()
    stop = _FakeStop()
    ids = list(range(1, 2000))  # all-distinct tokens, no tags
    for i in ids:
        m.on_token(i)
    report = m.report()
    assert stop.called == 0, "clean stream must not trigger a stop"
    assert not report["loop_detected"]
    assert report["n_tokens"] == 1999


def test_monitor_repeated_trigram_triggers_stop():
    m = _monitor()
    stop = _FakeStop()
    m.on_stop(stop)
    # rigid 4-token loop, repeated well past any sane threshold
    loop = [101, 202, 303, 404]
    for _ in range(400):
        for t in loop:
            m.on_token(t)
    report = m.report()
    assert stop.called >= 1, "obvious loop must request a stop"
    assert report["loop_detected"] is True
    assert report["stop_requested_at"] is not None
    # tokens after the stop are still counted but no further stops
    for t in loop:
        m.on_token(t)
    assert stop.called == 1


def test_monitor_tag_alternation_loop_triggers_stop():
    # the observed part2 pathology: <spk:1> Hm. <spk:1> Hm. ...
    m = _monitor()
    stop = _FakeStop()
    m.on_stop(stop)
    loop = [7, 1234, 7, 1234]
    for _ in range(500):
        for t in loop:
            m.on_token(t)
    assert stop.called >= 1, "tag+filler alternation loop must trigger a stop"
    assert m.report()["loop_detected"] is True


def test_monitor_natural_short_repeats_do_not_trigger():
    # realistic speech cadence: some repeated function words and short
    # phrases, but no rigid loop. Must NOT stop.
    m = _monitor()
    stop = _FakeStop()
    m.on_stop(stop)
    base = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    i = 100
    for _ in range(300):
        for t in base:
            m.on_token(t)
            m.on_token(i)  # one fresh token per cycle keeps trigram novelty
            i += 1
    assert stop.called == 0, f"natural repetition must not stop: {m.report()}"


def test_monitor_report_shape():
    m = _monitor()
    for t in [5, 6, 7, 5, 6, 7, 8, 9, 10]:
        m.on_token(t)
    r = m.report()
    for k in ("n_tokens", "trigram_repeat_rate", "max_8gram_count",
              "max_tag_density_window", "loop_detected", "stop_requested_at"):
        assert k in r, f"report missing key {k}"


def test_monitor_threshold_validation():
    with pytest.raises(ValueError):
        RepMonitor(trigram_window=0)
    with pytest.raises(ValueError):
        RepMonitor(tag_window=0)
