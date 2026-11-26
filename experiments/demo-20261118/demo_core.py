"""Pure helpers for the demo pipeline (no MLX import, unit-tested)."""
from __future__ import annotations

PALETTE = ["#4ea1ff", "#ffa24a", "#5ed19a", "#e56bd6", "#f2d44e", "#9d8cff"]  # colour-blind-friendly on dark
UNLABELLED = "#8a8f98"


def parse_time(x) -> float:
    """Seconds as number, or [[h:]m:]s string -> float seconds."""
    if isinstance(x, (int, float)):
        return float(x)
    parts = [float(p) for p in str(x).strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def words_from_tokens(toks):
    """Join subword tokens (leading space = new word) into (surface word, start, end).
    Same rule as experiments/live-20261116/live_core.py:words_from_tokens (copied to stay independent)."""
    words, cur, s, e = [], "", None, None
    for tk in toks:
        if tk["t"].startswith(" ") and cur:
            words.append((cur, s, e))
            cur = ""
        if not cur:
            s = tk["s"]
        cur += tk["t"].strip()
        e = tk["e"]
    if cur:
        words.append((cur, s, e))
    return words


def order_speakers(segments, min_seconds=1.0):
    """Raw diarization ids -> 1..N by first appearance; speakers with < min_seconds total are dropped.
    Returns (mapping raw_id -> idx(1-based), kept_segments with 'spk' = idx)."""
    tot, first = {}, {}
    for g in segments:
        tot[g["spk"]] = tot.get(g["spk"], 0.0) + g["e"] - g["s"]
        first[g["spk"]] = min(first.get(g["spk"], 1e18), g["s"])
    keep = sorted((k for k in tot if tot[k] >= min_seconds), key=lambda k: first[k])
    mp = {raw: i + 1 for i, raw in enumerate(keep)}
    kept = [{"s": g["s"], "e": g["e"], "spk": mp[g["spk"]]} for g in segments if g["spk"] in mp]
    kept.sort(key=lambda g: (g["s"], g["spk"]))
    return mp, kept


def assign_word(s, e, segments, near=1.0, prefer=None):
    """Speaker (idx) with max time overlap (on a tie: `prefer`, e.g. the previous word's speaker);
    else nearest segment within `near` seconds; else None."""
    best, best_ov = None, 0.0
    ov = {}
    for g in segments:
        o = min(e, g["e"]) - max(s, g["s"])
        if o > 0:
            ov[g["spk"]] = ov.get(g["spk"], 0.0) + o
    for k in sorted(ov):
        if ov[k] > best_ov + 1e-9:
            best, best_ov = k, ov[k]
    if best is not None:
        if prefer in ov and ov[prefer] >= best_ov - 1e-6:
            return prefer
        return best
    bd = near
    for g in segments:
        d = max(g["s"] - e, s - g["e"], 0.0)
        if d <= bd and (best is None or d < bd):
            best, bd = g["spk"], d
    return best


def head_span(s, e, min_len=0.1):
    """First half of a word (at least min_len): Parakeet word ends often run into the next pause,
    so the start is the more reliable anchor for speaker attribution."""
    return s, min(e, s + max(min_len, (e - s) / 2))


def crop_shift(segments, offset, dur):
    """Segments from a context run (diarization over more audio than the excerpt) -> excerpt-relative, cropped to [0, dur]."""
    out = []
    for g in segments:
        s, e = max(g["s"] - offset, 0.0), min(g["e"] - offset, dur)
        if e > s:
            out.append({"s": round(s, 3), "e": round(e, 3), "spk": g["spk"]})
    return out


def assign_word_probs(s, e, probs, frame_s, raw_to_idx, floor=0.05):
    """Fallback for a word without a kept segment: kept speaker with the highest diarizer probability
    inside the word span (max over frames), if >= floor; else None. Probabilities of dropped slots are ignored."""
    a, b = int(s / frame_s), max(int(s / frame_s) + 1, int(e / frame_s) + 1)
    win = probs[a:b]
    if not len(win):
        return None
    best, bp = None, floor
    for raw, idx in sorted(raw_to_idx.items()):
        if raw < win.shape[1]:
            v = float(win[:, raw].max())
            if v >= bp:
                best, bp = idx, v
    return best


def load_names(path, n):
    """Names file: JSON list (names in order of first appearance) or object {"1": name, ...} / {"S1": name}.
    Missing -> 'Speaker k'."""
    names = {}
    if path:
        import json
        raw = json.load(open(path, encoding="utf-8"))
        if isinstance(raw, list):
            names = {i + 1: str(v) for i, v in enumerate(raw)}
        else:
            for k, v in raw.items():
                names[int(str(k).lstrip("Ss"))] = str(v)
    return {i: names.get(i, f"Speaker {i}") for i in range(1, n + 1)}


def frames(segments, n_spk, dur, step=0.05):
    """Boolean activity matrix [spk][frame]."""
    n = int(dur / step) + 1
    act = [[False] * n for _ in range(n_spk + 1)]
    for g in segments:
        for f in range(int(g["s"] / step), min(n, int(g["e"] / step) + 1)):
            act[g["spk"]][f] = True
    return act


def agreement(ours, ref, dur, step=0.05):
    """Compare two segment lists (spk ids may differ). Best 1:1 speaker mapping by overlap, then:
    - active_set_equal: share of ALL frames with identical active-speaker sets
    - speech_frame_agree: share of frames where either side has speech and sets are identical
    - per-speaker IoU. Returns dict incl. mapping ours->ref."""
    import itertools
    ids_o = sorted({g["spk"] for g in ours})
    ids_r = sorted({g["spk"] for g in ref})
    ao, ar = frames(ours, max(ids_o), dur, step), frames(ref, max(ids_r), dur, step)
    n = len(ao[1])
    ov = {(o, r): sum(1 for f in range(n) if ao[o][f] and ar[r][f]) for o in ids_o for r in ids_r}
    best, bs = {}, -1
    k = min(len(ids_o), len(ids_r))
    for rs in itertools.permutations(ids_r, k):
        sc = sum(ov[(o, r)] for o, r in zip(ids_o, rs))
        if sc > bs:
            bs, best = sc, dict(zip(ids_o, rs))
    mo = {o: best.get(o) for o in ids_o}
    eq = either = eq_speech = 0
    for f in range(n):
        so = frozenset(mo[o] for o in ids_o if ao[o][f] and mo[o] is not None)
        sr = frozenset(r for r in ids_r if ar[r][f])
        eq += so == sr
        if so or sr:
            either += 1
            eq_speech += so == sr
    iou = {}
    for o, r in mo.items():
        if r is None:
            continue
        inter = ov[(o, r)]
        uni = sum(1 for f in range(n) if ao[o][f] or ar[r][f])
        iou[o] = round(inter / uni, 3) if uni else None
    return {"mapping_ours_to_ref": mo, "active_set_equal_all_frames": round(eq / n, 4),
            "speech_frame_agree": round(eq_speech / either, 4) if either else None, "speaker_iou": iou}
