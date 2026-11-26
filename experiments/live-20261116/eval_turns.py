"""Offline evaluation of the turn-taking signal (Kuroko vs pause rules) on saved sessions.

Private data stays under transcripts/ (gitignored test-ot-*); this script prints/saves stats only.

  uv run python eval_turns.py diar            # stage 1: streaming diarization probabilities per dataset (MLX, one process)
  uv run python eval_turns.py run NAME VARIANT   # stage 2: run turn engine (CPU/ONNX) -> events json
  uv run python eval_turns.py report          # stage 3: metrics per use (rules fixed in docs/live-lanes.md)
"""
import argparse
import json
import pathlib
import sys
import time
import wave

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TR = ROOT / "transcripts"
CACHE = TR / "test-ot-turns-cache"
SR = 16000

MEETING = (TR / "mlx4-slices" / "full-16k.wav", 5100.0, 5280.0)


def load_wav(path, a=0.0, b=None):
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        n = w.getnframes()
        w.setpos(int(a * sr))
        x = np.frombuffer(w.readframes(int(((b if b is not None else n / sr) - a) * sr)), dtype=np.int16)
    return x.astype(np.float32) / 32768


def datasets():
    """name -> (wav path, start, end). Sessions: saved live recordings; 'meeting': 85:00-88:00 excerpt;
    clips: the human-checked speaker-change clips (30 s lead-in so the diarizer has context)."""
    ds = {"meeting": MEETING}
    for p in sorted((TR / "live-sessions").glob("live-*.wav")):
        ds["s" + p.stem.split("-")[-1]] = (p, 0.0, None)
    clips = json.load((TR / "test-ot-spotcheck-c-clips" / "clips.json").open())["clips"]
    for name, a, b in clips:
        ds["clip" + name[:2]] = (MEETING[0], max(0.0, a - 30.0), b)
    return ds


# ---------------------------------------------------------------- stage 1
def stage_diar(only=None):
    import mlx.core as mx  # noqa: F401  (MLX import before mlx_audio)
    from mlx_audio.vad import load as load_vad
    diar = load_vad("mlx-community/Nemotron-3-Diarization")
    diar.set_streaming_config("low")
    proc = diar._processor_config
    frame_s = proc.hop_length / diar.sample_rate * diar.config.output_subsampling_factor
    CACHE.mkdir(exist_ok=True)
    for name, (path, a, b) in datasets().items():
        if only and name not in only:
            continue
        out = CACHE / f"{name}.npz"
        if out.exists():
            continue
        x = load_wav(path, a, b)
        state = diar.init_streaming_state()
        probs = []
        t0 = time.time()
        step = int(0.1 * SR)  # same chunking as the sim client / browser
        for i in range(0, len(x), step):
            r, state = diar.feed(x[i:i + step], state, SR, final=False)
            probs.append(np.array(r.speaker_probs))
        r, state = diar.feed(np.zeros(0, np.float32), state, SR, final=True)
        probs.append(np.array(r.speaker_probs))
        p = np.concatenate([q for q in probs if len(q)])
        np.savez(out, p=p, frame_s=frame_s, start=a, dur=len(x) / SR)
        print(f"{name}: {len(x) / SR:.0f}s -> {len(p)} frames ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------- stage 2
VARIANTS = {  # name -> TurnEngine kwargs
    "P": dict(mode="masked", use_model=False),
    "K": dict(mode="masked", use_model=True),
    "PR": dict(mode="room", use_model=False),
    "KR": dict(mode="room", use_model=True),
    # model-health knobs (only these two may be tuned, on the meeting excerpt, see docs)
    "K_floor1e-10": dict(mode="masked", use_model=True, floor="default"),
    "K_nosmooth": dict(mode="masked", use_model=True, smooth=1),
}


def run_variant(name, variant):
    sys.path.insert(0, str(HERE))
    from turn_models import TurnEngine
    path, a, b = datasets()[name]
    x = load_wav(path, a, b)
    z = np.load(CACHE / f"{name}.npz")
    p, frame_s = z["p"], float(z["frame_s"])
    eng = TurnEngine(p.shape[1], **VARIANTS[variant])
    t0 = time.time()
    eng.advance(x, p, frame_s, len(p) * frame_s)
    cost = (time.time() - t0) / max(1e-9, eng.t_done)
    tr = eng.trace
    np.savez(CACHE / f"{name}.{variant}.trace.npz", t=np.array([t[0] for t in tr]),
             sound=np.array([t[1] for t in tr], dtype=bool),
             claim=np.array([t[2] for t in tr], np.float32) if tr and tr[0][2] is not None else np.zeros(0),
             hold=np.array([t[3] for t in tr], np.float32) if tr and tr[0][3] is not None else np.zeros(0),
             voice=np.array([t[4] for t in tr], np.float32) if tr and tr[0][4] is not None else np.zeros(0))
    (CACHE / f"{name}.{variant}.events.json").write_text(json.dumps(eng.events))
    kinds = {}
    for e in eng.events:
        kinds[e["type"]] = kinds.get(e["type"], 0) + 1
    print(f"{name}/{variant}: {eng.t_done:.0f}s audio, cpu {cost:.3f}x real time, events {kinds}", flush=True)
    return eng


def health(name="meeting", variants=("K", "K_floor1e-10", "K_nosmooth")):
    """Model-health check (docs): Kuroko voice answer vs Silero on the own channel, agreement over ticks where the slot exists."""
    for v in variants:
        run_variant(name, v)
        z = np.load(CACHE / f"{name}.{v}.trace.npz")
        voice, sound = z["voice"], z["sound"]
        live = sound.any(0) | (voice.max(0) > 0)
        agree = ((voice > 0.5) == sound)[:, live]
        print(f"health {v}: voice-vs-VAD agreement {agree.mean():.3f} on slots {np.flatnonzero(live).tolist()}")


# ---------------------------------------------------------------- stage 3: report (rules in docs/live-lanes.md)
LEX = {"mhm", "hm", "hmm", "mm", "mmh", "ja", "jaja", "okay", "ok", "genau", "yeah", "yes", "right", "aha", "stimmt"}


def _norm(w):
    import re
    return re.sub(r"[^\w]+", "", w.casefold())


def load_words(name):
    """Words with times (dataset time), speaker slot (diarizer slot of the cached run) and level; spk -1 = Background."""
    import live_core as lc
    if name == "meeting":
        ws = json.load((TR / "test-ot-kuroko-base-1.json").open())["words"]
        ws = [dict(w, db=None) for w in ws]
    elif name.startswith("s"):
        f = next((TR / "live-sessions").glob(f"live-*-{name[1:]}.json"))
        ws = json.load(f.open())["words"]
    else:
        return []
    z = np.load(CACHE / f"{name}.npz")
    tk = lc.SpeakerTrack(float(z["frame_s"]), z["p"].shape[1])
    tk.add(z["p"])
    # map stored speaker ids to the cached run's slots (same model; ids can differ between runs) by max overlap
    votes = {}
    for w in ws:
        if w["spk"] is not None and w["spk"] >= 0:
            sp = tk.speaker_for(w["s"], w["e"])
            if sp is not None and sp is not lc.PENDING:
                votes[(w["spk"], sp)] = votes.get((w["spk"], sp), 0) + 1
    mp = {}
    for (a, b), c in sorted(votes.items(), key=lambda kv: -kv[1]):
        if a not in mp and b not in mp.values():
            mp[a] = b
    for w in ws:
        if w["spk"] is not None and w["spk"] >= 0:
            w["spk"] = mp.get(w["spk"], w["spk"])
    return ws


def load_events(name, variant):
    f = CACHE / f"{name}.{variant}.events.json"
    return json.load(f.open()) if f.exists() else None


def q(a, pct):
    return float(np.percentile(a, pct)) if len(a) else float("nan")


def turn_ends_from_words(ws, min_gap=0.6):
    """Reference turn/pause ends on words: last word before a gap >= min_gap or a speaker change."""
    fg = [w for w in ws if w["spk"] is not None and w["spk"] >= 0]
    out = []
    for a, b in zip(fg, fg[1:]):
        if b["s"] - a["e"] >= min_gap or b["spk"] != a["spk"]:
            out.append(a)
    return out


def quiet_times(name, variant):
    """Times at which all channels have been quiet for >= 0.26 s (VAD), as 'ticks' array of such times."""
    z = np.load(CACHE / f"{name}.{variant}.trace.npz")
    t, snd = z["t"], z["sound"].any(1)
    run = np.zeros(len(t))
    r = 0
    for i, v in enumerate(snd):
        r = 0 if v else r + 1
        run[i] = r * 0.04
    return t[run >= 0.26], t


def use1(names=("meeting", "s175114")):
    print("\n== USE 1  flush trigger delay after last word of a turn/pause (audio time, s) ==")
    for name in names:
        ws = load_words(name)
        ends = turn_ends_from_words(ws)
        for pv, kv in (("P", "K"), ("PR", "KR")):
            qt, _ = quiet_times(name, pv)
            ev = load_events(name, kv) or []
            claim_ends = [e for e in ev if e["type"] == "turn_end" and e["reason"] == "claim"]
            dp, dk = [], []
            for w in ends:
                tp = qt[qt >= w["e"]]
                if not len(tp):
                    continue
                tp = tp[0]
                tk_ = tp
                for e in claim_ends:
                    if w["e"] - 0.3 <= e["stop"] <= w["e"] + 0.3 and w["e"] <= e["t"] < tk_:
                        tk_ = e["t"]
                dp.append(tp - w["e"]); dk.append(tk_ - w["e"])
            dp, dk = np.array(dp), np.array(dk)
            print(f"{name:9s} {pv:2s} vs {kv:2s}: n={len(dp):3d}  P median {q(dp, 50):.2f} p95 {q(dp, 95):.2f} | K median {q(dk, 50):.2f} p95 {q(dk, 95):.2f} | K earlier in {int((dk < dp - 1e-9).sum())} of {len(dp)}")


def use2(names=("meeting", "s175114")):
    import turn_core as tc
    print("\n== USE 2  paragraph breaks (no ground truth) ==")
    for name in names:
        ws = [w for w in load_words(name) if w["spk"] is not None]
        res = {}
        for v in ("P", "K"):
            ev = load_events(name, v) or []
            res[v] = set(tc.paragraph_breaks(ws, ev))
        res["pause"] = set(tc.pause_breaks(ws, 1.0))
        j = len(res["P"] & res["K"]) / max(1, len(res["P"] | res["K"]))
        print(f"{name:9s} breaks: P {len(res['P'])}  K {len(res['K'])}  pause/speaker rule {len(res['pause'])} | P&K {len(res['P'] & res['K'])}  K-only {len(res['K'] - res['P'])}  P-only {len(res['P'] - res['K'])}  (Jaccard {j:.2f}) of {len(ws)} words")


def use3():
    import live_core as lc
    print("\n== USE 3  quiet first word (Background below gate -> speaker) ==")
    pos_words = {"Er", "Hi"}
    rows, seen = [], set()
    for name in [n for n in datasets() if n.startswith("s")]:
        ws = load_words(name)
        sig = (len(ws) // 10, " ".join(w["w"] for w in ws[:8]))
        if len(ws) > 400 or sig in seen or not any(w.get("db") is not None for w in ws):
            continue  # replays of the meeting excerpt / of an already-used session / sessions saved before levels were recorded
        seen.add(sig)
        gate = lc.LevelGate(gap_db=35.0)
        for i, w in enumerate(ws):
            if w["spk"] == -1:
                th = gate.threshold
                nxt = next((x for x in ws[i + 1:i + 3] if x["spk"] is not None and x["spk"] >= 0 and 0 <= x["s"] - w["e"] <= 0.5), None)
                rows.append((name, w, th, nxt))
            elif w["spk"] is not None and w["spk"] >= 0 and not w.get("filled") and w.get("db") is not None:
                gate.add(w["db"])
    for variant in ("PR", "KR", "P", "K"):
        got = {"pos": [], "neg": []}
        for name, w, th, nxt in rows:
            if nxt is None or w.get("db") is None or not (th - 12 <= w["db"] < th):
                continue
            ev = [e for e in (load_events(name, variant) or []) if e["type"] == "turn_start" and w["s"] - 0.2 <= e["onset"] <= w["s"] + 0.3]
            if variant in ("P", "K"):
                ev = [e for e in ev if e["spk"] == nxt["spk"]]
            if ev:
                got["pos" if w["w"] in pos_words else "neg"].append(f"{name}:{w['w']}({w['db']:.0f}dB,gate {th:.0f})")
        print(f"{variant:3s} attaches positives {got['pos']}  negatives {got['neg']}")
    # post-hoc (NOT pre-registered): window widened after diagnosing that VAD onset lags the quiet word
    for variant in ("PR", "KR", "P", "K"):
        got = {"pos": [], "neg": []}
        for name, w, th, nxt in rows:
            if nxt is None or w.get("db") is None or not (th - 12 <= w["db"] < th):
                continue
            ev = [e for e in (load_events(name, variant) or []) if e["type"] == "turn_start" and w["s"] - 0.2 <= e["onset"] <= w["e"] + 0.5]
            if variant in ("P", "K"):
                ev = [e for e in ev if e["spk"] == nxt["spk"]]
            if ev:
                got["pos" if w["w"] in pos_words else "neg"].append(f"{name}:{w['w']}({w['db']:.0f}dB,gate {th:.0f})")
        print(f"post-hoc window [-0.2, +0.5 after word end] {variant:3s} positives {got['pos']}  negatives {got['neg']}")
    allbg = [(n, w["w"], w.get("db"), round(th, 1), nxt is not None) for n, w, th, nxt in rows if w["w"] in pos_words]
    print("candidate positives in data (name, word, dB, gate, has next word <=0.5 s):", allbg)
    print(f"Background words total {len(rows)}; within 12 dB below gate and followed within 0.5 s: "
          f"{sum(1 for n, w, th, nxt in rows if nxt is not None and w.get('db') is not None and th - 12 <= w['db'] < th)}")


def utterances(ws, gap=0.5):
    out, cur = [], []
    for w in ws:
        if w["spk"] is None or w["spk"] < 0:
            continue
        if cur and (w["spk"] != cur[-1]["spk"] or w["s"] - cur[-1]["e"] > gap):
            out.append(cur); cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def use4(names=("meeting", "s175114")):
    print("\n== USE 4  backchannels (lexical proxy reference) ==")
    for name in names:
        ws = load_words(name)
        us = utterances(ws)
        ref = []
        for i, u in enumerate(us):
            if len(u) <= 2 and all(_norm(w["w"]) in LEX for w in u):
                spk = u[0]["spk"]
                before = next((x for x in reversed(us[:i]) if x[0]["spk"] != spk), None)
                after = next((x for x in us[i + 1:] if x[0]["spk"] != spk), None)
                if before and after and before[0]["spk"] == after[0]["spk"] and u[0]["s"] - before[-1]["e"] <= 2.0 and after[0]["s"] - u[-1]["e"] <= 2.0:
                    ref.append(u)
        print(f"{name}: lexical reference backchannels: {len(ref)} -> {[' '.join(w['w'] for w in u) for u in ref]}")
        for v in ("P", "K"):
            evs = [e for e in (load_events(name, v) or []) if e["type"] == "backchannel"]
            hit = sum(any(e["spk"] == u[0]["spk"] and e["start"] - 0.3 <= u[-1]["e"] and e["end"] + 0.3 >= u[0]["s"] for e in evs) for u in ref)
            nw = [len([w for w in ws if w["spk"] == e["spk"] and w["e"] > e["start"] - 0.1 and w["s"] < e["end"] + 0.1]) for e in evs]
            print(f"   {v}: events {len(evs)}  recall {hit}/{len(ref)}  with 0 words {sum(n == 0 for n in nw)}, 1-3 words {sum(1 <= n <= 3 for n in nw)}, >=4 words (wrong mark) {sum(n >= 4 for n in nw)}")


def diar_changes(p, frame_s, th=0.5, merge=0.3, max_gap=1.0):
    """Speaker segments from diarizer probabilities -> list of changes (time of the new speaker's start)."""
    act = p > th
    segs = []
    for s in range(p.shape[1]):
        on = np.flatnonzero(np.diff(np.concatenate([[0], act[:, s].astype(int), [0]])))
        for a, b in zip(on[::2], on[1::2]):
            segs.append([a * frame_s, b * frame_s, s])
    segs.sort()
    merged = []
    for a, b, s in segs:
        for m in reversed(merged):
            if m[2] == s and a - m[1] <= merge:
                m[1] = max(m[1], b)
                break
        else:
            merged.append([a, b, s])
    merged.sort()
    return [dict(id=i, s=a, e=b, spk=s) for i, (a, b, s) in enumerate(merged) if b - a >= 0.2]


def use5():
    import turn_core as tc
    print("\n== USE 5  suspicious speaker changes ==")
    clips = [c for c in json.load((TR / "test-ot-spotcheck-c-clips" / "clips.json").open())["clips"] if c[0][:2] in {f"{i:02d}" for i in range(4, 16)}]
    for v in ("P", "K"):
        tot = flagged = 0
        for cname, a, b in clips:
            name = "clip" + cname[:2]
            lead = min(30.0, a)
            z = np.load(CACHE / f"{name}.npz")
            segs = diar_changes(z["p"], float(z["frame_s"]))
            fl = set(tc.suspicious_changes(segs, load_events(name, v) or []))
            lo, hi = lead, lead + (b - a)
            prev = None
            for sg in segs:
                if prev is not None and prev["spk"] != sg["spk"] and sg["s"] - prev["e"] <= 1.0 and lo <= sg["s"] <= hi:
                    tot += 1; flagged += sg["id"] in fl
                prev = sg
        print(f"{v}: verified-window changes {tot}, flagged suspicious {flagged} ({100 * flagged / max(1, tot):.0f} %)")
    # positives on the meeting excerpt: words where live labels differ from the offline reference
    off = json.load((TR / "test-ot-combine-expC-nemodiar.json").open())["segments"]
    ws = [w for w in load_words("meeting") if w["spk"] is not None and w["spk"] >= 0]
    base = MEETING[1]
    def off_spk(t):
        for sg in off:
            if sg["s"] <= base + t <= sg["e"]:
                return sg["spk"]
        return None
    votes = {}
    for w in ws:
        o = off_spk((w["s"] + w["e"]) / 2)
        if o is not None:
            votes[(w["spk"], o)] = votes.get((w["spk"], o), 0) + 1
    mp = {}
    for (a, b), c in sorted(votes.items(), key=lambda kv: -kv[1]):
        if a not in mp and b not in mp.values():
            mp[a] = b
    bad = [w for w in ws if (off_spk((w["s"] + w["e"]) / 2) is not None and mp.get(w["spk"]) != off_spk((w["s"] + w["e"]) / 2))]
    print(f"meeting: words where live != offline label: {len(bad)} of {len(ws)} ({' '.join(w['w'] for w in bad[:20])})")
    z = np.load(CACHE / "meeting.npz")
    segs = diar_changes(z["p"], float(z["frame_s"]))
    for v in ("P", "K"):
        fl = set(tc.suspicious_changes(segs, load_events("meeting", v) or []))
        flagged_times = [sg["s"] for sg in segs if sg["id"] in fl]
        near = sum(any(abs(w["s"] - t) <= 1.0 for t in flagged_times) for w in bad)
        print(f"   {v}: flagged changes {len(flagged_times)} of {len(segs) - 1}; disagreeing words within 1 s of a flag: {near}/{len(bad)}")


def compare(modes=("base-2", "off", "pause", "kuroko", "pause+flush", "kuroko+flush", "pause+flush0.5", "kuroko+flush0.5")):
    """Meeting excerpt through the server in each --turns mode vs the unchanged baseline run (docs: global guard)."""
    import difflib
    off = json.load((TR / "test-ot-combine-expC-nemodiar.json").open())["segments"]
    base = [w for w in json.load((TR / "test-ot-kuroko-base-1.json").open())["words"]]

    def off_spk(t):
        for sg in off:
            if sg["s"] <= MEETING[1] + t <= sg["e"]:
                return sg["spk"]
        return None

    def agree(ws):
        votes = {}
        pairs = [(w["spk"], off_spk((w["s"] + w["e"]) / 2)) for w in ws if w["spk"] is not None and w["spk"] >= 0]
        pairs = [(a, b) for a, b in pairs if b is not None]
        for k in set(pairs):
            votes[k] = pairs.count(k)
        mp = {}
        for (a, b), c in sorted(votes.items(), key=lambda kv: -kv[1]):
            if a not in mp and b not in mp.values():
                mp[a] = b
        return sum(mp.get(a) == b for a, b in pairs) / max(1, len(pairs)), len(pairs)

    def text(ws):
        return [_norm(w["w"]) for w in ws if _norm(w["w"])]
    bt = text(base)
    import live_core as lc
    tok = json.load((TR / "test-ot-combine-spkref-parakeetv3-tokens.json").open())["tokens"]
    ref = text([{"w": w} for w, a, b in lc.words_from_tokens(tok) if MEETING[1] <= a and b <= MEETING[2]])

    def vs_ref(ws):
        sm = difflib.SequenceMatcher(None, ref, text(ws), autojunk=False)
        return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal") / len(ref)
    for m in modes:
        f = TR / f"test-ot-kuroko-{m}.json"
        if not f.exists():
            continue
        d = json.load(f.open())
        ws = d["words"]
        st = json.load((TR / f"test-ot-kuroko-{m}.stats.json").open()) if (TR / f"test-ot-kuroko-{m}.stats.json").exists() else {}
        sm = difflib.SequenceMatcher(None, bt, text(ws), autojunk=False)
        diffw = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")
        a, n = agree(ws)
        bg = sum(1 for w in ws if w["spk"] == -1)
        print(f"{m:8s} words {len(ws)}  text delay median/p95 {st.get('text_delay_after_word_end_s')}  speaker agreement {100 * a:.1f} % of {n}  background {bg}  word diff vs base-1: {diffw} ({100 * diffw / max(1, len(bt)):.1f} %)  | vs offline Parakeet v3 (same 3 min): {100 * vs_ref(ws):.1f} %")


def report():
    sys.path.insert(0, str(HERE))
    use1(); use2(); use3(); use4(); use5()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diar"); d.add_argument("names", nargs="*")
    r = sub.add_parser("run"); r.add_argument("name"); r.add_argument("variant")
    sub.add_parser("health")
    sub.add_parser("report")
    sub.add_parser("compare")
    args = ap.parse_args()
    if args.cmd == "run":
        run_variant(args.name, args.variant)
    elif args.cmd == "health":
        health()
    elif args.cmd == "report":
        report()
    elif args.cmd == "compare":
        compare()
    if args.cmd == "diar":
        stage_diar(set(args.names) or None)


if __name__ == "__main__":
    main()
