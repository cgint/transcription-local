import llm_align as la


def test_parse_output_labels_leaf_local():
    toks, labs = la.parse_output("<spk:0> Hallo, du. <spk:1> Ja!", "L7")
    assert toks == ["hallo", "du", "ja"]
    assert labs == ["L7:0", "L7:0", "L7:1"]


def test_untagged_prefix_gets_first_label():
    toks, labs = la.parse_output("Hallo <spk:1> ja", "L")
    assert labs == ["L:1", "L:1"]


def test_localize_tags():
    assert la.localize("<spk:leaf-a:0> x <spk:leaf-a:2> y") == "<spk:0> x <spk:2> y"


def test_spans_by_leaf_contiguous():
    surface = [("A", ["a"]), (",", []), ("B", ["b"]), ("C", ["c"])]
    labels = ["L1:0", "L1:1", "L2:0"]
    spans = la.spans_by_leaf(surface, labels)
    assert [(leaf, [w for w, _ in s]) for leaf, s in spans] == [("L1", ["A", ",", "B"]), ("L2", ["C"])]


def test_sentences_split_on_end_punct():
    surface = [("Hallo", ["hallo"]), ("du.", ["du"]), ("Ja?", ["ja"]), ("gut", ["gut"])]
    assert la.sentences(surface) == [[0, 1], [2], [3]]


def test_parse_sentence_labels_fills_missing():
    labs, missing = la.parse_sentence_labels("1\t0\n3\t1\n", 3, "L")
    assert labs == ["L:0", "L:0", "L:1"] and missing == 1
