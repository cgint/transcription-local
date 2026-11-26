"""Score sim_client outputs (`--out x.md` writes x.json) of the live server for the only-me view. Counts only; no audio, no text.

  uv run python verify_only_me.py 170614 RUN.json     # also 172345, 175114: truth by time (frozen in docs/live-lanes.md, "Only-me switch")
  uv run python verify_only_me.py meeting RUN.json    # excerpt 85:00-88:00; me = offline id 3 (S2); others = ids 0 / 1
  uv run python verify_only_me.py pool A.json=170614 B.json=172345   # kept / leaked summed over sessions

kept   = my words (truth) with `me` true / all my words (background / unlabelled words are LOST, they stay in the denominator)
leaked = other people's words (truth) with `me` true.   Variants: shipped (`me` as the server sent it, fills count),
strict (`me` and not `filled`), both-sides (a filled word only if the previous AND the next word are in my slot).
"""
import json
import pathlib
import sys

import verify_priming as vp

HERE = pathlib.Path(__file__).resolve().parent

# truth by midpoint time (s) in the session audio: {"me": [(a, b)], "other": [(a, b)]}; anything else is unscored
TRUTH = {
    "170614": {"me": [(0.0, 5.0), (28.0, 1e9)], "other": [(8.0, 27.0)]},
    "172345": {"me": [(0.5, 3.0), (24.5, 29.5), (36.5, 41.6), (47.9, 53.0)], "other": [(8.0, 18.2)]},
    "175114": {"me": [(0.3, 4.1), (16.8, 22.5), (35.5, 38.5)], "other": [(5.3, 16.5), (23.6, 31.9), (39.0, 42.4)]},
}


def classify_time(truth, w):
    mid = (w["s"] + w["e"]) / 2
    for cls, spans in truth.items():
        if any(a <= mid < b for a, b in spans):
            return cls
    return None


def classify_meeting(segs):
    def f(w):
        sid = vp.off_spk(segs, vp.START + (w["s"] + w["e"]) / 2)
        return None if sid is None or sid == 2 else "me" if sid == vp.USER_ID else "other"
    return f


def variants(words, slot):
    """{variant: [bool per word]}"""
    out = {"shipped": [bool(w.get("me")) for w in words], "strict": [bool(w.get("me")) and not w.get("filled") for w in words]}
    both = []
    for i, w in enumerate(words):
        ok = bool(w.get("me"))
        if ok and w.get("filled"):
            ok = i > 0 and i + 1 < len(words) and words[i - 1].get("spk") == slot and words[i + 1].get("spk") == slot
        both.append(ok)
    out["both-sides"] = both
    return out


def score(words, classify, slot):
    cls = [classify(w) for w in words]
    n_me, n_other = cls.count("me"), cls.count("other")
    res = {"words": len(words), "my_words": n_me, "other_words": n_other, "unscored": cls.count(None)}
    for name, flags in variants(words, slot).items():
        kept = sum(f and c == "me" for f, c in zip(flags, cls))
        leaked = sum(f and c == "other" for f, c in zip(flags, cls))
        res[name] = {"kept": kept, "leaked": leaked, "kept_pct": round(100 * kept / n_me, 1) if n_me else None,
                     "leaked_pct": round(100 * leaked / n_other, 1) if n_other else None}
    me = [w for w, c in zip(words, cls) if c == "me"]
    res["my_words_lost_as"] = {"background": sum(w.get("spk") == -1 for w in me), "unlabelled": sum(w.get("spk") is None for w in me),
                               "other_slot": sum(w.get("spk") not in (None, -1, slot) for w in me)}
    res["leaked_words_filled"] = sum(1 for w, c in zip(words, cls) if c == "other" and w.get("me") and w.get("filled"))
    return res


def run(kind, path):
    d = json.load(open(path))
    assert d.get("me"), "no primed voice in this run"
    slot = d["me"]["slot"]
    if kind == "meeting":
        segs = json.load(open(vp.TR / "test-ot-combine-expC-nemodiar.json"))["segments"]
        return score(d["words"], classify_meeting(segs), slot)
    return score(d["words"], lambda w: classify_time(TRUTH[kind], w), slot)


def pool(items):
    tot = {}
    for path, kind in items:
        r = run(kind, path)
        for v in ("shipped", "strict", "both-sides"):
            t = tot.setdefault(v, {"kept": 0, "leaked": 0, "my": 0, "other": 0})
            t["kept"] += r[v]["kept"]; t["leaked"] += r[v]["leaked"]; t["my"] += r["my_words"]; t["other"] += r["other_words"]
    for t in tot.values():
        t["kept_pct"] = round(100 * t["kept"] / t["my"], 1); t["leaked_pct"] = round(100 * t["leaked"] / t["other"], 1)
    return tot


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        print(json.dumps(pool([a.split("=") for a in sys.argv[2:]]), indent=1))
    else:
        print(json.dumps(run(sys.argv[1], sys.argv[2]), indent=1))
