import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import expc


def test_transfer_times_direct_and_interpolated():
    v3 = [("a", 0.0, 1.0), ("b", 1.0, 2.0), ("c", 3.0, 4.0)]
    tgt = ["a", "x", "b", "c"]  # x inserted
    times, direct = expc.transfer_times(v3, tgt)
    assert direct == [True, False, True, True]
    assert times[0] == (0.0, 1.0) and times[2] == (1.0, 2.0)
    assert 1.0 <= times[1][0] <= times[1][1] <= 1.0 + 1e-9  # squeezed between a.end and b.start


def test_speakers_fill_and_count():
    segs = [{"s": 0.0, "e": 1.5, "spk": 0}, {"s": 2.5, "e": 4.0, "spk": 1}]
    labs, unassigned = expc.speakers([(0.2, 0.8), (1.8, 2.2), (3.0, 3.5)], segs)
    assert labs == [0, 0, 1] and unassigned == 1


def test_global_agreement_permutation_invariant():
    assert expc.global_agreement([0, 0, 1, 1, 2], [5, 5, 7, 7, 9]) == 1.0
    assert expc.global_agreement([0, 0, 1, 1], [5, 5, 5, 7]) == 0.75
