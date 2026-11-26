"""Score sim_client outputs (`--out x.md` writes x.json) of the live server with and without --prime. Counts only; no audio.

  uv run python verify_priming.py meeting RUN.json [--slot 0]        # excerpt 85:00-88:00 of the meeting; S2 (offline id 3) = the user
  uv run python verify_priming.py same A.json B.json                 # same words, same labels? (text identical between two runs)
  uv run python verify_priming.py session 175114 RUN.json [--slot 0] # user + Speaker 2: labels of the saved live session = truth
  uv run python verify_priming.py nextroom 170614 RUN.json [--slot 0]# user + faint next-room call: where do the next-room words go?

Agreement as in docs/live-lanes.md (best 1:1 slot -> offline id map over labelled words with a reference, as eval_turns.compare);
`--slot` additionally fixes that slot = the primed user (offline id 3 = S2) before the greedy map for the rest.
"""
import argparse
import difflib
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TR = HERE.parent.parent / "transcripts"
START, USER_ID = 5100.0, 3


def norm(w):
    return re.sub(r"[^\w]+", "", w.casefold())


def off_spk(segs, t):
    for sg in segs:
        if sg["s"] <= t <= sg["e"]:
            return sg["spk"]
    return None


def greedy_map(pairs, fixed=None):
    votes = {}
    for k in pairs:
        votes[k] = votes.get(k, 0) + 1
    mp = dict(fixed or {})
    for (a, b), c in sorted(votes.items(), key=lambda kv: -kv[1]):
        if a not in mp and b not in mp.values():
            mp[a] = b
    return mp


def meeting(path, slot=None):
    segs = json.load(open(TR / "test-ot-combine-expC-nemodiar.json"))["segments"]
    d = json.load(open(path))
    ws = d["words"]
    pairs = [(w["spk"], off_spk(segs, START + (w["s"] + w["e"]) / 2)) for w in ws if w["spk"] is not None and w["spk"] >= 0]
    pairs = [(a, b) for a, b in pairs if b is not None]
    out = {"words": len(ws), "labelled_with_ref": len(pairs), "background": sum(w["spk"] == -1 for w in ws), "unlabelled": sum(w["spk"] is None for w in ws),
           "names": d.get("names")}
    mp = greedy_map(pairs)
    out["agreement_best_map"] = round(sum(mp.get(a) == b for a, b in pairs) / len(pairs), 4)
    if slot is not None:
        mp2 = greedy_map(pairs, {slot: USER_ID})
        out["agreement_slot_fixed_to_S2"] = round(sum(mp2.get(a) == b for a, b in pairs) / len(pairs), 4)
        s2 = [a for a, b in pairs if b == USER_ID]
        oth = [a for a, b in pairs if b != USER_ID]
        out["S2_words_in_primed_slot"] = f"{sum(a == slot for a in s2)}/{len(s2)}"
        out["other_words_in_primed_slot"] = f"{sum(a == slot for a in oth)}/{len(oth)}"
    out["map"] = {str(k): v for k, v in mp.items()}
    return out


def same(a, b):
    wa, wb = json.load(open(a))["words"], json.load(open(b))["words"]
    ta, tb = [norm(w["w"]) for w in wa if norm(w["w"])], [norm(w["w"]) for w in wb if norm(w["w"])]
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    diff = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
    return {"words": [len(wa), len(wb)], "text_identical": ta == tb, "differing_words": diff,
            "words_and_labels_identical": [(w["w"], w["spk"]) for w in wa] == [(w["w"], w["spk"]) for w in wb],
            "words_and_times_identical": [(w["w"], w["s"], w["e"]) for w in wa] == [(w["w"], w["s"], w["e"]) for w in wb]}


def truth_by_time(session, run_words):
    """Saved live words of the session (their labels = truth, user-confirmed) matched to the run's words by text and time."""
    saved = json.load(open(TR / "live-sessions" / f"live-20261116-{session}.json"))["words"]
    out = []
    for w in run_words:
        mid = (w["s"] + w["e"]) / 2
        c = [s for s in saved if norm(s["w"]) == norm(w["w"]) and abs((s["s"] + s["e"]) / 2 - mid) < 0.6]
        out.append(min(c, key=lambda s: abs((s["s"] + s["e"]) / 2 - mid)) if c else None)
    return out


def session(sid, path, slot=None):
    d = json.load(open(path))
    ws = d["words"]
    cnt, unmatched = {}, 0
    for w, s in zip(ws, truth_by_time(sid, ws)):
        if s is None:
            unmatched += 1
            continue
        who = "user" if (s["spk"] == 0 or (sid == "175114" and s["w"] == "Er")) else "speaker2" if s["spk"] == 1 else "other"
        k = w["spk"] if w["spk"] is not None else "none"
        cnt.setdefault(who, {}).setdefault(str(k), 0)
        cnt[who][str(k)] += 1
    return {"run_words": len(ws), "unmatched_to_saved": unmatched, "lane_counts_per_person": cnt, "names": d.get("names"), "primed_slot": slot}


def nextroom(sid, path, slot=None):
    """Truth by TIME (the Ultra model words differ from the saved ones for the faint next-room speech): 170614 = the user says
    the user introduces themselves in English (< 5 s), a faint next-room call is audible 8-27 s, the user speaks German again from 28 s."""
    ws = json.load(open(path))["words"]
    cnt = {"user": {}, "nextroom": {}}
    for w in ws:
        mid = (w["s"] + w["e"]) / 2
        who = "user" if (mid < 5.0 or mid >= 28.0) else "nextroom" if 8.0 <= mid < 27.0 else None
        if who:
            cnt[who].setdefault(str(w["spk"]), 0)
            cnt[who][str(w["spk"])] += 1
    return {"lane_counts": cnt, "names": json.load(open(path)).get("names"), "primed_slot": slot,
            "nextroom_words_in_slot": cnt["nextroom"].get(str(slot), 0) if slot is not None else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["meeting", "same", "session", "nextroom"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--slot", type=int)
    a = ap.parse_args()
    if a.cmd == "meeting":
        r = meeting(a.args[0], a.slot)
    elif a.cmd == "same":
        r = same(*a.args)
    elif a.cmd == "session":
        r = session(a.args[0], a.args[1], a.slot)
    else:
        r = nextroom(a.args[0], a.args[1], a.slot)
    print(json.dumps(r, ensure_ascii=False))
