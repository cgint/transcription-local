import numpy as np
import pytest
import live_core as lc


def tok(t, s, e):
    return {"t": t, "s": s, "e": e}


def test_words_from_tokens_keeps_surface_and_times():
    ws = lc.words_from_tokens([tok(" Hal", 0.0, 0.2), tok("lo,", 0.2, 0.4), tok(" du", 0.5, 0.7)])
    assert ws == [("Hallo,", 0.0, 0.4), ("du", 0.5, 0.7)]


def test_committer_commits_only_stable_new_words():
    c = lc.WordCommitter(stable_margin=1.5)
    # window decoded up to audio time 5.0: words ending <= 3.5 are stable
    new, partial = c.update([("a", 0.0, 1.0), ("b", 1.0, 3.4), ("c", 3.6, 4.0)], window_end=5.0)
    assert [w for w, _, _ in new] == ["a", "b"] and [w for w, _, _ in partial] == ["c"]
    # next window re-decodes overlapping audio: already committed words are not repeated
    new, partial = c.update([("b", 1.05, 3.4), ("c", 3.6, 4.0), ("d", 4.2, 4.5)], window_end=6.0)
    assert [w for w, _, _ in new] == ["c", "d"] and partial == []
    assert c.committed_until == 4.5


def test_speaker_track_majority_and_pending():
    st = lc.SpeakerTrack(frame_s=0.1, n_spk=4)
    p = np.zeros((20, 4)); p[:10, 0] = 0.9; p[10:, 2] = 0.8
    st.add(p)
    assert st.covered_until == 2.0
    assert st.speaker_for(0.1, 0.8) == 0
    assert st.speaker_for(1.1, 1.9) == 2
    assert st.speaker_for(1.9, 2.5) is lc.PENDING   # not yet covered
    q = np.zeros((10, 4)); st.add(q)
    assert st.speaker_for(2.1, 2.9) is None        # covered, but silence


def test_name_finder_german_english():
    nf = lc.NameFinder()
    assert nf.find("Hallo, ich bin Alice und mache heute") == "Alice"
    assert nf.find("Mein Name ist Bob Meyer.") == "Bob Meyer"
    assert nf.find("Hi, I'm Tom.") == "Tom"
    assert nf.find("ich bin mir nicht sicher") is None


def test_agreement_committer_commits_common_prefix_only():
    c = lc.AgreementCommitter(force_after=4.0)
    new, partial = c.update([("hallo", 0.0, 0.5), ("wie", 0.6, 0.8), ("geht", 0.9, 1.2)], window_end=1.5)
    assert new == [] and [w for w, _, _ in partial] == ["hallo", "wie", "geht"]   # nothing confirmed yet
    new, partial = c.update([("Hallo,", 0.0, 0.5), ("wie", 0.6, 0.8), ("gehts", 0.9, 1.3), ("dir", 1.4, 1.6)], window_end=2.5)
    assert [w for w, _, _ in new] == ["Hallo,", "wie"]                            # agreed prefix (normalized)
    assert [w for w, _, _ in partial] == ["gehts", "dir"]
    new, _ = c.update([("gehts", 0.9, 1.3), ("dir", 1.4, 1.6), ("so", 1.7, 1.9)], window_end=3.5)
    assert [w for w, _, _ in new] == ["gehts", "dir"]


def test_agreement_committer_forces_old_words():
    c = lc.AgreementCommitter(force_after=2.0)
    c.update([("a", 0.0, 0.5)], window_end=1.0)
    new, _ = c.update([("b", 0.0, 0.5), ("c", 1.0, 1.5)], window_end=3.0)  # disagree, but 'b' is old
    assert [w for w, _, _ in new] == ["b"]


def test_agreement_committer_no_duplicates_when_timing_drifts():
    c = lc.AgreementCommitter(force_after=4.0)
    d1 = [("my", 0.5, 0.8), ("name", 0.9, 1.2), ("is", 1.3, 1.4)]
    c.update(d1, window_end=2.0)
    new, _ = c.update(d1, window_end=2.5)                    # agree -> commit my name is
    assert [w for w, _, _ in new] == ["my", "name", "is"]
    # re-decode: same words, timestamps shifted later so midpoints pass committed_until
    d2 = [("name", 1.25, 1.35), ("is", 1.45, 1.55), ("Alex.", 1.6, 2.1)]
    c.update(d2, window_end=3.0)
    new, _ = c.update(d2, window_end=3.5)
    assert [w for w, _, _ in new] == ["Alex."]


def test_speaker_track_reports_confidence():
    st = lc.SpeakerTrack(frame_s=0.1, n_spk=2)
    p = np.zeros((10, 2)); p[:5, 0] = 0.9; p[5:, 0] = 0.3
    st.add(p)
    assert st.speaker_for(0.0, 0.5) == 0
    assert st.speaker_for(0.5, 1.0) is None                  # below threshold -> nobody (background)


def test_agreement_committer_drops_time_overlapping_repeat():
    c = lc.AgreementCommitter(force_after=4.0)
    d1 = [("ja", 0.0, 0.3), ("genau", 0.4, 0.62)]
    c.update(d1, window_end=1.0); c.update(d1, window_end=1.5)          # commit ja genau (until 0.62)
    d2 = [("Genau.", 0.6, 0.84), ("weiter", 1.0, 1.3)]                   # re-decoded copy, anchor text differs in context
    c.update(d2, window_end=2.0)
    new, _ = c.update(d2, window_end=2.5)
    assert [w for w, _, _ in new] == ["weiter"]


def test_agreement_committer_keeps_real_repetition():
    c = lc.AgreementCommitter(force_after=4.0)
    d1 = [("können", 0.0, 0.3)]
    c.update(d1, window_end=1.0); c.update(d1, window_end=1.5)
    d2 = [("können", 0.5, 0.8), ("wir", 0.9, 1.0)]                       # spoken twice, no time overlap
    c.update(d2, window_end=2.0)
    new, _ = c.update(d2, window_end=2.5)
    assert [w for w, _, _ in new] == ["können", "wir"]


def test_agreement_committer_drops_overlapping_copy_when_anchor_fails():
    c = lc.AgreementCommitter(force_after=4.0)
    d1 = [("eins", 0.0, 0.3), ("das", 0.5, 0.66)]
    c.update(d1, window_end=1.0); c.update(d1, window_end=1.5)           # committed until 0.66
    # new decode: older word with different text breaks the prefix anchor, then an overlapping copy of "das"
    d2 = [("einst", 0.05, 0.3), ("das", 0.62, 0.9), ("ist", 1.0, 1.2)]
    c.update(d2, window_end=2.0)
    new, _ = c.update(d2, window_end=2.5)
    assert [w for w, _, _ in new] == ["ist"]


def test_level_gate_relative_to_foreground():
    g = lc.LevelGate(gap_db=35, default_ref_db=-20, min_words=3)
    assert g.is_background(-60) and not g.is_background(-40)       # default ref -20 -> threshold -55
    for d in (-30, -32, -31, -29):
        g.add(d)                                                    # quieter close-mic speaker
    assert g.threshold == -29.3 - 35 or abs(g.threshold - (-29.3 - 35)) < 0.5
    assert not g.is_background(-60) and g.is_background(-66)


def test_word_db_with_padding():
    a = np.zeros(16000, dtype=np.float32); a[8000:9600] = 0.1    # 0.1 s burst at 0.5 s
    assert lc.word_db(a, 16000, 0.5, 0.6, pad=0.0) > -21
    assert lc.word_db(a, 16000, 0.0, 0.1, pad=0.0) < -100


def test_neighbour_speaker_prefers_closer_within_gap():
    w = {"s": 2.0, "e": 2.2}
    assert lc.neighbour_speaker(w, prev={"e": 1.9, "spk": 0}, nxt={"s": 2.9, "spk": 1}) == 0   # prev 0.1 s, next 0.7 s
    assert lc.neighbour_speaker(w, prev={"e": 0.5, "spk": 0}, nxt={"s": 2.4, "spk": 1}) == 1   # prev too far
    assert lc.neighbour_speaker(w, prev={"e": 0.5, "spk": 0}, nxt={"s": 3.5, "spk": 1}) is None
    assert lc.neighbour_speaker(w, prev=None, nxt={"s": 2.3, "spk": -1}) is None               # background is no anchor


def test_agreement_committer_flush_commits_prefix_up_to_time():
    c = lc.AgreementCommitter(force_after=4.0)
    new, partial = c.update([("hallo", 0.0, 0.5), ("wie", 0.6, 0.8), ("geht", 0.9, 1.2)], window_end=1.5)
    assert new == []                                           # one decode: nothing agreed yet
    extra, rest = c.flush(partial, upto=0.85)                  # pause after "wie"
    assert [w for w, _, _ in extra] == ["hallo", "wie"] and [w for w, _, _ in rest] == ["geht"]
    assert c.committed_until == 0.8
    # the next decode re-decodes the flushed words: they are not committed twice
    new, partial = c.update([("hallo", 0.0, 0.5), ("wie", 0.6, 0.8), ("geht", 0.9, 1.2), ("es", 1.3, 1.4)], window_end=2.0)
    assert [w for w, _, _ in new] == ["geht"] and [w for w, _, _ in partial] == ["es"]   # hallo/wie not repeated
    new, _ = c.update([("hallo", 0.0, 0.5), ("wie", 0.6, 0.8), ("geht", 0.9, 1.2), ("es", 1.3, 1.4)], window_end=2.5)
    assert [w for w, _, _ in new] == ["es"]


def test_neighbour_speaker_next_only_and_custom_gap():
    w = {"s": 2.0, "e": 2.2}
    assert lc.neighbour_speaker(w, prev=None, nxt={"s": 2.8, "spk": 1}, max_gap=0.5) is None
    assert lc.neighbour_speaker(w, prev=None, nxt={"s": 2.7, "spk": 1}, max_gap=0.5) == 1


def test_speaker_track_skip_is_an_offset_view():
    """Priming: the first `skip` frames are priming audio; live times (and covered_until) start after them."""
    st = lc.SpeakerTrack(frame_s=0.1, n_spk=4)
    p = np.zeros((30, 4)); p[:10, 3] = 0.9; p[10:20, 0] = 0.9; p[20:, 2] = 0.9   # 1 s priming (slot 3), then live
    st.add(p[:12]); st.skip = 10                         # priming ended; two live frames already emitted
    assert st.covered_until == 0.2 and st.live_p.shape == (2, 4)
    assert st.speaker_for(0.0, 0.2) == 0
    assert st.speaker_for(0.0, 0.5) is lc.PENDING
    st.add(p[12:])
    assert st.covered_until == 2.0
    assert st.speaker_for(0.1, 0.9) == 0 and st.speaker_for(1.1, 1.9) == 2


def test_speaker_track_skip_larger_than_frames_is_not_covered():
    st = lc.SpeakerTrack(frame_s=0.1, n_spk=4)
    st.add(np.zeros((5, 4))); st.skip = 10               # diarizer lag: priming tail not emitted yet
    assert st.covered_until == 0.0 and st.live_p.shape == (0, 4)
    assert st.speaker_for(0.0, 0.1) is lc.PENDING
    st.add(np.zeros((8, 4)))                              # 13 frames in total -> 3 live frames
    assert st.covered_until == pytest.approx(0.3)


def test_speaker_track_default_skip_is_identity():
    st = lc.SpeakerTrack(frame_s=0.1, n_spk=2)
    st.add(np.ones((7, 2)) * 0.9)
    assert st.skip == 0 and st.live_p is st.p or np.array_equal(st.live_p, st.p)
    assert st.covered_until == 0.7
