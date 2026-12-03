"""Helpers for the HTML/MP4 demo builder and reference-diarization accuracy check.

The combined Parakeet Ultra + Nemotron-3-Diarization pipeline itself has been
extracted to the standalone CLI tool `diarscribe`:
https://github.com/cgint/diarscribe (local checkout: ~/dev/diarscribe)
"""
from __future__ import annotations

import itertools

PALETTE = ["#4ea1ff", "#ffa24a", "#5ed19a", "#e56bd6", "#f2d44e", "#9d8cff"]  # colour-blind-friendly on dark
UNLABELLED = "#8a8f98"


def to_demo_json(
    data: dict,
    *,
    title: str = "",
    source: str = "",
    start: str = "0",
    end: str = "",
) -> dict:
    """Adapt `diarscribe --format json` output into the compact `demo.json` schema used by build_page.py."""
    meta = dict(data.get("meta", {}))
    meta.update(
        {
            "title": title,
            "source": source or meta.get("source", ""),
            "start": start,
            "end": end,
            "unlabelled_color": UNLABELLED,
        }
    )
    speakers = [
        {
            "id": int(s["id"]),
            "name": s["name"],
            "color": PALETTE[(int(s["id"]) - 1) % len(PALETTE)],
        }
        for s in data.get("speakers", [])
    ]
    segments = [
        {"s": g["start"], "e": g["end"], "spk": g["speaker_id"]}
        for g in data.get("segments", [])
    ]
    words = [
        {"w": w["word"], "s": w["start"], "e": w["end"], "spk": w["speaker_id"]}
        for w in data.get("words", [])
    ]
    return {"meta": meta, "speakers": speakers, "segments": segments, "words": words}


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
    - active_set_equal_all_frames: share of ALL frames with identical active-speaker sets
    - speech_frame_agree: share of frames where either side has speech and sets are identical
    - speaker_iou: per-speaker IoU. Returns dict incl. mapping ours->ref."""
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
    return {
        "mapping_ours_to_ref": mo,
        "active_set_equal_all_frames": round(eq / n, 4),
        "speech_frame_agree": round(eq_speech / either, 4) if either else None,
        "speaker_iou": iou,
    }
