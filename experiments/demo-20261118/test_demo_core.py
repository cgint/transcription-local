import json
from demo_core import parse_time, words_from_tokens, order_speakers, assign_word, load_names, agreement


def test_parse_time():
    assert parse_time(630) == 630 and parse_time("10:30") == 630 and parse_time("1:00:05") == 3605 and parse_time("12.5") == 12.5


def test_words_from_tokens():
    toks = [{"t": " Hel", "s": 0, "e": 1}, {"t": "lo", "s": 1, "e": 2}, {"t": " you", "s": 2, "e": 3}]
    assert words_from_tokens(toks) == [("Hello", 0, 2), ("you", 2, 3)]


def test_order_and_drop():
    segs = [{"s": 5, "e": 9, "spk": 7}, {"s": 1, "e": 4, "spk": 3}, {"s": 2, "e": 2.2, "spk": 9}]
    mp, kept = order_speakers(segs, 1.0)
    assert mp == {3: 1, 7: 2} and [g["spk"] for g in kept] == [1, 2]


def test_assign_overlap_nearest_none():
    segs = [{"s": 0, "e": 2, "spk": 1}, {"s": 1.5, "e": 5, "spk": 2}]
    assert assign_word(1.4, 2.4, segs) == 2  # 0.6 s of spk2 vs 0.6 of spk1 -> tie? spk1 overlap 0.6, spk2 0.9
    assert assign_word(0.1, 0.5, segs) == 1
    assert assign_word(5.5, 5.9, segs) == 2  # nearest within 1 s
    assert assign_word(9, 9.5, segs) is None


def test_names(tmp_path):
    p = tmp_path / "n.json"
    p.write_text(json.dumps(["A", "B"]))
    assert load_names(str(p), 3) == {1: "A", 2: "B", 3: "Speaker 3"}
    p.write_text(json.dumps({"S2": "X"}))
    assert load_names(str(p), 2) == {1: "Speaker 1", 2: "X"}
    assert load_names(None, 1) == {1: "Speaker 1"}


def test_agreement_perfect_with_relabel():
    a = [{"s": 0, "e": 2, "spk": 1}, {"s": 3, "e": 5, "spk": 2}]
    b = [{"s": 0, "e": 2, "spk": 9}, {"s": 3, "e": 5, "spk": 4}]
    r = agreement(a, b, 6)
    assert r["speech_frame_agree"] == 1.0 and r["mapping_ours_to_ref"] == {1: 9, 2: 4}


def test_crop_shift_context_segments():
    from demo_core import crop_shift
    segs = [{"s": 1, "e": 4, "spk": 0}, {"s": 9, "e": 12, "spk": 1}, {"s": 20, "e": 22, "spk": 2}]
    # excerpt = context seconds 3..13 -> relative 0..10
    assert crop_shift(segs, 3, 10) == [{"s": 0, "e": 1, "spk": 0}, {"s": 6, "e": 9, "spk": 1}]


def test_probs_fallback_prefers_kept_speaker_with_evidence():
    """'Ja' case: word overlaps only a dropped slot; the kept speaker with the higher probability wins,
    not the nearest kept segment."""
    import numpy as np
    from demo_core import assign_word_probs
    fs = 0.01
    p = np.zeros((300, 4))
    p[0:70, 1] = 0.93            # Speaker B (raw 1) until 0.70 s
    p[80:105, 2] = 0.65          # dropped slot (raw 2)
    p[80:105, 3] = 0.17          # Alice (raw 3), kept
    raw_to_idx = {0: 1, 1: 2, 3: 3}
    assert assign_word_probs(0.96, 1.44, p, fs, raw_to_idx) == 3
    assert assign_word_probs(2.0, 2.5, p, fs, raw_to_idx) is None  # no evidence


def test_head_span_uses_word_start():
    """Parakeet stretches word ends into the following pause; attribution looks at the word's first half."""
    from demo_core import head_span
    segs = [{"s": 10.01, "e": 12.73, "spk": 2}, {"s": 12.8, "e": 13.05, "spk": 3}]
    s, e = head_span(12.64, 12.96)          # "oder?"
    assert assign_word(s, e, segs, near=0.0) == 2
    s, e = head_span(12.96, 13.44)          # "Ja."
    assert assign_word(s, e, segs, near=0.0) == 3
    assert head_span(1.0, 1.1) == (1.0, 1.1)  # short words keep at least 0.1 s


def test_tie_keeps_previous_speaker():
    segs = [{"s": 47.43, "e": 53.84, "spk": 2}, {"s": 51.8, "e": 52.05, "spk": 1}]
    assert assign_word(51.92, 52.0, segs, near=0.0, prefer=2) == 2   # "dann" mid-sentence, overlap tie
    assert assign_word(51.92, 52.0, segs, near=0.0, prefer=3) == 1   # prefer not among tied -> unchanged
