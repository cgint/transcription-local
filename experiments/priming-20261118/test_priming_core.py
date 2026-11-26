import numpy as np
import pytest

import priming_core as pc

FRAME = 0.08
SR = pc.SR


class Res:
    def __init__(self, p):
        self.speaker_probs = p


class StubDiar:
    """Scripted diarizer: slot_at(t) -> slot or None at audio time t; emits frames with a lag like the real one."""

    def __init__(self, slot_at, lag=0.8, n=4):
        self.slot_at, self.lag, self.n = slot_at, lag, n
        self.finals = []

    def init_streaming_state(self):
        return {"fed": 0, "emitted": 0}

    def feed(self, chunk, state, sr, final=False):
        self.finals.append(final)
        state = dict(state, fed=state["fed"] + len(chunk))
        upto = int(max(0.0, state["fed"] / sr - self.lag) / FRAME)
        rows = []
        for i in range(state["emitted"], upto):
            row = np.zeros(self.n, dtype=np.float32)
            s = self.slot_at(i * FRAME)
            if s is not None:
                row[s] = 0.95
            rows.append(row)
        state["emitted"] = max(state["emitted"], upto)
        return Res(np.array(rows, dtype=np.float32).reshape(-1, self.n)), state


def clip(sec):
    return np.full(int(sec * SR), 0.1, dtype=np.float32)


def run(slot_of_clip, gap=1.0, trail=2.0, lens=(10, 8, 6)):
    """Clips A, B, C of lens seconds; slot_of_clip(k) = slot the stub gives clip k."""
    names = ["A", "B", "C"]
    bounds, t = [], 0.0
    for k, n in enumerate(lens):
        t += gap if k else 0
        bounds.append((t, t + n)); t += n

    def slot_at(t):
        for k, (a, b) in enumerate(bounds):
            if a <= t < b:
                return slot_of_clip(k)
        return None
    d = StubDiar(slot_at)
    return d, pc.prime(d, [(n, clip(s)) for n, s in zip(names, lens)], gap_s=gap, trail_s=trail, frame_s=FRAME, n_spk=4)


def test_prime_clip_k_gets_slot_k():
    d, r = run(lambda k: k)
    assert r.ok and r.assumed_ok
    assert r.slot_to_name == {0: "A", 1: "B", 2: "C"}
    assert [x["slot"] for x in r.report] == [0, 1, 2]
    assert not any(d.finals)                       # never final=True


def test_prime_permuted_slots_keep_observed_map_but_not_assumed():
    _, r = run(lambda k: [2, 0, 1][k])
    assert r.ok and not r.assumed_ok
    assert r.slot_to_name == {2: "A", 0: "B", 1: "C"}


def test_prime_collision_is_failure_not_rename():
    _, r = run(lambda k: 0 if k < 2 else 1)
    assert not r.ok and any(i.startswith("collision:A+B") for i in r.issues)
    assert r.slot_to_name == {0: "A", 1: "C"}      # the first clip keeps the slot; the collision is reported, not renamed


def test_prime_clip_without_active_frames():
    _, r = run(lambda k: None if k == 1 else k)
    assert not r.ok and "no_slot:B" in r.issues
    assert r.report[1]["slot"] is None and r.report[1]["active_s"] == 0.0


def test_prime_short_clip_below_min_active_seconds_has_no_slot():
    _, r = run(lambda k: k, lens=(10, 2.5, 6))
    assert "no_slot:B" in r.issues


def test_prime_offset_includes_gaps_and_trailing_silence():
    _, r = run(lambda k: k, gap=1.0, trail=2.0, lens=(10, 8, 6))
    assert r.offset_s == pytest.approx(10 + 1 + 8 + 1 + 6 + 2)
    assert [(n, round(a, 2), round(b, 2)) for n, a, b in r.clip_spans] == [("A", 0, 10), ("B", 11, 19), ("C", 20, 26)]


def test_prime_zero_gap():
    _, r = run(lambda k: k, gap=0.0)
    assert r.offset_s == pytest.approx(26)  # 10+8+6 + 2 trailing
    assert r.assumed_ok


def test_prime_flags_clip_not_covered_when_trailing_silence_too_short():
    _, r = run(lambda k: k, trail=0.0)              # last clip's frames still in the diarizer lag
    assert "not_covered:C" in r.issues


def test_stream_continues_same_state_and_adds_to_track():
    d, r = run(lambda k: k)
    t0 = pc.stream(d, r, clip(5))
    assert t0 == pytest.approx(r.offset_s)
    assert r.fed_s == pytest.approx(t0 + 5)
    assert r.track.covered_until > t0                # frames of the excerpt arrive after priming


def test_split_dominant_slot_below_share_has_no_slot():
    p = np.zeros((100, 4), dtype=np.float32)
    p[:80, 1] = 0.9; p[80:, 2] = 0.9                  # 80 % slot 1, 20 % slot 2
    assert pc.clip_slot(p, 0.1, 0, 10)[0] is None
    assert pc.clip_slot(p, 0.1, 0, 10, min_share=0.75)[0] == 1


# --- selection ---

def seg(s, e, spk):
    return {"s": s, "e": e, "spk": spk}


def test_clean_spans_merge_same_speaker_and_respect_margin():
    segs = [seg(0, 4, 0), seg(4.3, 9, 0), seg(9.2, 12, 1), seg(20, 23, 0), seg(23.6, 25, 0), seg(40, 42, 0), seg(41, 41.5, 1)]
    # first span 0-9 touches id 1 at 9.2 (margin 0.5) -> not clean; 20-25 clean; 40-42 overlaps id 1
    assert pc.clean_spans(segs, 0) == [(20, 25)]


def test_select_clip_long_span_is_cut_to_cap():
    assert pc.select_clip([seg(100, 160, 0)], 0) == [(100, 130)]


def test_select_clip_concatenates_longest_spans_and_widens_window():
    segs = [seg(10, 16, 1), seg(100, 106, 1), seg(300, 305, 1)] + [seg(1300, 1307, 1), seg(1500, 1509, 1)]
    # window 1200: 6+6+5 = 17 s >= 15 -> done (target 20 not reached, all three used), time order
    assert pc.select_clip(segs, 1) == [(10, 16), (100, 106), (300, 305)]
    few = [seg(10, 14, 1), seg(100, 104, 1), seg(1300, 1307, 1), seg(1500, 1509, 1)]
    got = pc.select_clip(few, 1)                      # 8 s in 20 min -> widen to 30 min: 9 + 7 + 4 = 20 s
    assert got == [(100, 104), (1300, 1307), (1500, 1509)] or sorted(got) == got and sum(b - a for a, b in got) >= 15


def test_concat_spans_inserts_silence():
    wav = pc.concat_spans(lambda a, b: np.ones(int((b - a) * SR), dtype=np.float32), [(0, 1), (5, 7)], gap_s=0.3)
    assert len(wav) == int(3.3 * SR) and wav[int(1.1 * SR)] == 0 and wav[0] == 1


# --- scoring ---

def rows_of(spec):
    return [{"w": "x", "t": float(i), "slot": s, "ref": r} for i, (s, r) in enumerate(spec)]


def test_agreement_fixed_counts_unmapped_slot_as_wrong_and_skips_unlabelled():
    rows = rows_of([(0, "A"), (0, "A"), (1, "B"), (3, "B"), (None, "A"), ("pending", "B"), (1, None)])
    assert pc.agreement(rows, {0: "A", 1: "B"}) == (0.75, 4)
    assert pc.unlabelled_share(rows) == pytest.approx(1 / 5)


def test_best_mapping_finds_permutation():
    rows = rows_of([(2, "A")] * 5 + [(0, "B")] * 4 + [(1, "C")] * 2 + [(0, "C")])
    m, a, n = pc.best_mapping(rows, ["A", "B", "C"])
    assert m == {2: "A", 0: "B", 1: "C"} and n == 12 and a == pytest.approx(11 / 12)


def test_best_mapping_is_injective():
    rows = rows_of([(0, "A")] * 3 + [(0, "B")] * 2)       # one slot cannot be two names
    m, a, _ = pc.best_mapping(rows, ["A", "B"])
    assert m == {0: "A"} and a == pytest.approx(0.6)


def test_per_speaker_needs_min_words():
    rows = rows_of([(0, "A")] * 20 + [(1, "B")] * 5)
    ps = pc.per_speaker(rows, {0: "A", 1: "B"}, ["A", "B"])
    assert ps["A"] == (1.0, 20) and ps["B"] == (None, 5)


def test_block_rows_splits_by_time():
    rows = [{"t": t, "slot": 0, "ref": "A", "w": "x"} for t in (0, 100, 299, 300, 650)]
    assert [len(b) for b in pc.block_rows(rows, 0, 300)] == [3, 1, 1]


def test_word_rows_uses_offset_and_reference_midpoint():
    class T:  # speaker_for(s, e) in the timeline
        def speaker_for(self, s, e):
            return 1 if s >= 30 else (None if s >= 20 else pc.lc.PENDING if s < 10 else 0)
    segs = [{"s": 100, "e": 105, "spk": 3}, {"s": 105, "e": 107, "spk": 2}]
    rows = pc.word_rows([("a", 101, 102), ("b", 106, 106.5)], T(), 29.0, segs, {3: "S2"}, t0=100.0)
    # word a: timeline 30..31 -> slot 1; b: 35..35.5 -> slot 1, but its segment id 2 is ignored
    assert [(r["slot"], r["ref"]) for r in rows] == [(1, "S2"), (1, None)]


def test_gate_replay_gates_quiet_words_and_skips_unlabelled():
    audio = np.zeros(SR * 12, dtype=np.float32)
    words = [("w", i + 0.2, i + 0.8) for i in range(10)] + [("q", 10.2, 10.8)]
    for i in range(10):
        audio[int((i + 0.2) * SR):int((i + 0.8) * SR)] = 0.1          # -20 dBFS
    audio[int(10.2 * SR):int(10.8 * SR)] = 0.0001                     # -80 dBFS
    out = pc.gate_replay(audio, words + [("n", 11.0, 11.5)], [0] * 11 + [None])
    assert out[:10] == [False] * 10 and out[10] is True and out[11] is None


def test_prime_aligned_offset_is_whole_frames_and_sets_skip():
    d = StubDiar(lambda t: 0 if t < 7.0 else None)
    r = pc.prime(d, [("A", clip(7.03))], gap_s=1.0, trail_s=2.0, frame_s=FRAME, n_spk=4, align_frames=True)
    frames = r.offset_s / FRAME
    assert abs(frames - round(frames)) < 1e-6 and r.offset_s >= 7.03 + 2.0
    assert r.track.skip == round(frames) and r.ok


def test_prime_default_leaves_skip_zero_and_offset_unchanged():
    d = StubDiar(lambda t: 0 if t < 7.0 else None)
    r = pc.prime(d, [("A", clip(7.03))], gap_s=1.0, trail_s=2.0, frame_s=FRAME, n_spk=4)
    assert r.track.skip == 0 and r.offset_s == pytest.approx(9.03)
