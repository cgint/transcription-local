"""Small synthetic cases for speaker cross-check, without private data."""
from speaker_crosscheck import concordance, tokens


def test_bijection_and_unmatched_speakers():
    ref = (['a', 'b', 'c', 'd'], [0, 0, 1, 1])
    cand = (['a', 'b', 'c', 'd'], [2, 2, 1, 3])
    result = concordance(ref, cand)
    assert result['tagged_matched_words'] == 4
    assert result['best_agree'] == 3


def test_unaligned_and_untagged_are_not_scored():
    ref = (['a', 'b', 'c'], [None, 1, 1])
    cand = (['a', 'c', 'd'], [2, 2, 2])
    result = concordance(ref, cand)
    assert result['matched_words'] == 2
    assert result['untagged_matched_words'] == 1
    assert result['best_agree'] == 1
    assert result['candidate_words'] == 3


def test_unicode_and_tag_scope(tmp_path):
    path = tmp_path / 'x.md'
    path.write_text('header\n---\n<spk:1> Grüß dich! <spk:2> yes.')
    assert tokens(path) == (['grüss', 'dich', 'yes'], [1, 1, 2])
