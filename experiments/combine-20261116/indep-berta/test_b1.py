import pytest

from b1 import (blocks_for_alignment, normalize, parse_mlx, transfer, wer_alignment,
                bootstrap_ci, leaf_monotonic, turn_count)


def test_normalization_filler_and_markup():
    assert normalize('## header\n- model: x\n--- part 3 ---\nÄhm, HELLO—Welt! mhm') == ['hello', 'welt']


def test_mlx_tag_namespace_and_ignored_header():
    data = '# title\n- model: private\n---\n\n## [0–1]\n<spk:abc:0> Hi ähm <spk:abc:1> Hallo!\n'
    words, labels, leaf_order = parse_mlx(data)
    assert words == ['hi', 'hallo']
    assert labels == ['abc:0', 'abc:1']
    assert leaf_order == ['abc']


def test_known_truth_substitutions_insertions_deletions_and_fillers():
    source = normalize('start uh äh one two three four end')
    source_labels = ['L:0', 'L:0', 'L:0', 'L:0', 'L:1', 'L:1', 'L:1']
    target = normalize('start uh one insert TWO changed four end')
    expected = ['L:0', 'L:0', 'L:0', 'L:0', 'L:0', 'L:1', 'L:1', 'L:1']
    out = transfer(source, source_labels, target)
    assert out.labels == expected
    assert out.direct == [True, True, True, False, True, True, True, True]
    assert out.roundtrip_agree == len(source)
    assert out.roundtrip_total == len(source)


def test_nearest_fill_ties_left_and_ends():
    out = transfer(['a', 'z'], ['L:0', 'L:1'], ['prefix', 'a', 'middle', 'z', 'suffix'])
    assert out.labels == ['L:0', 'L:0', 'L:0', 'L:1', 'L:1']
    assert out.direct == [False, True, False, True, False]


def test_reverse_recovers_deletion_or_reports_loss():
    out = transfer(['a', 'vanished', 'b'], ['L:0', 'L:1', 'L:0'], ['a', 'b'])
    assert out.roundtrip_agree == 2
    assert out.roundtrip_total == 3


def test_wer_edit_counts_and_reference_blocks():
    ref = ['a', 'b', 'c', 'd']
    hyp = ['z', 'a', 'x', 'd', 'end']
    metric, ops = wer_alignment(ref, hyp)
    assert metric == {'reference_words': 4, 'hypothesis_words': 5, 'S': 3, 'D': 0, 'I': 1, 'errors': 4, 'wer': 1.0}
    blocks = blocks_for_alignment(ref, hyp, ops, 2)
    assert [b['reference_words'] for b in blocks] == [2, 2]
    assert sum(b['errors'] for b in blocks) == metric['errors']
    assert sum(b['I'] for b in blocks) == 1


def test_bootstrap_is_paired_and_seeded():
    a = [{'reference_words': 1, 'errors': 1}, {'reference_words': 1, 'errors': 2}]
    b = [{'reference_words': 1, 'errors': 0}, {'reference_words': 1, 'errors': 1}]
    assert bootstrap_ci(a, b, n=100, seed=20261116) == (1.0, 1.0)


def test_leaf_order_and_turns():
    assert leaf_monotonic(['x:0', 'x:1', 'y:0'])
    assert not leaf_monotonic(['x:0', 'y:0', 'x:1'])
    assert turn_count(['x:0', 'x:0', 'x:1', 'y:0']) == 2
