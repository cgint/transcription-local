"""Experiment C: Parakeet Ultra words + v3 timestamps + one global diarizer."""
import pathlib
import sys

from rapidfuzz.distance import Levenshtein

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "spkref"))
import speaker_score as ss  # noqa: E402


def transfer_times(v3_words, tgt):
    """Times for tgt tokens from aligned v3 words; unaligned tokens are squeezed into the gap."""
    src = [w for w, _, _ in v3_words]
    times = [None] * len(tgt); direct = [False] * len(tgt)
    for op in Levenshtein.opcodes(src, tgt):
        if op.tag in ("equal", "replace"):
            for k in range(op.dest_end - op.dest_start):
                _, s, e = v3_words[op.src_start + k]
                times[op.dest_start + k] = (s, e); direct[op.dest_start + k] = True
    j = 0
    while j < len(tgt):
        if times[j] is not None:
            j += 1; continue
        k = j
        while k < len(tgt) and times[k] is None:
            k += 1
        lo = times[j - 1][1] if j > 0 else (times[k][0] if k < len(tgt) else 0.0)
        hi = times[k][0] if k < len(tgt) else lo
        hi = max(hi, lo); n = k - j
        for m in range(n):
            times[j + m] = (lo + (hi - lo) * m / n, lo + (hi - lo) * (m + 1) / n)
        j = k
    return times, direct


def speakers(times, segs):
    labs = [ss.assign_speaker(s, e, segs) for s, e in times]
    unassigned = sum(1 for x in labs if x is None)
    prev = next((x for x in labs if x is not None), None)
    for i, x in enumerate(labs):
        labs[i] = prev = x if x is not None else prev
    return labs, unassigned


def global_agreement(l1, l2):
    m = ss.best_mapping(list(zip(l1, l2)))
    return sum(1 for a, b in zip(l1, l2) if m.get(a) == b) / len(l1)
