import speaker_score as ss


def test_words_from_tokens_joins_subwords():
    toks = [{"t": " Hal", "s": 0.0, "e": 0.2}, {"t": "lo", "s": 0.2, "e": 0.4}, {"t": " du.", "s": 0.5, "e": 0.7}]
    assert ss.words_from_tokens(toks) == [("hallo", 0.0, 0.4), ("du", 0.5, 0.7)]


def test_assign_speaker_max_overlap_and_gap():
    segs = [{"s": 0.0, "e": 1.0, "spk": 0}, {"s": 0.9, "e": 3.0, "spk": 1}]
    assert ss.assign_speaker(0.1, 0.5, segs) == 0
    assert ss.assign_speaker(0.8, 1.5, segs) == 1
    assert ss.assign_speaker(5.0, 5.2, segs) is None


def test_best_mapping_one_to_one():
    pairs = [("L:0", 1)] * 5 + [("L:1", 1)] * 2 + [("L:1", 0)] * 3
    m = ss.best_mapping(pairs)
    assert m == {"L:0": 1, "L:1": 0}


def test_speaker_accuracy_per_leaf_mapping():
    # hyp tokens == ref tokens; leaf L1 labels swapped vs ref -> still 100% after mapping
    ref_tok = ["a", "b", "c", "d"]; ref_spk = [0, 0, 1, 1]
    hyp_tok = ["a", "b", "c", "d"]; hyp_lab = ["L1:1", "L1:1", "L1:0", "L1:0"]
    per = ss.per_ref_word(hyp_tok, hyp_lab, ref_tok, ref_spk)
    assert [p["word_ok"] for p in per] == [True] * 4
    assert [p["spk_ok"] for p in per] == [True] * 4
