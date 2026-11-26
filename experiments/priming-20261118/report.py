"""Tables for docs/live-lanes.md from the saved runs in transcripts/test-ot-priming/ (rules: 'Voice priming — decision rules')."""
import json
import math

import priming_core as pc
from run_priming import BLOCK_S, EXC, OUT

NAMES = ["S1", "S2", "S3"]
REV = {"0": "S3", "1": "S2", "2": "S1"}


def load(exc, order, gap):
    f = OUT / f"t1-{exc}-{order.replace(',', '')}-g{gap:g}.json"
    return json.load(open(f)) if f.exists() else None


def fixed_map(run):
    return {int(k): v for k, v in run["map"].items()}


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"


def per_spk_str(ps):
    return " / ".join(f"{n}:{pct(a) if a is not None else 'n<20'}({k})" for n, (a, k) in ps.items())


def per_speaker_ok(ps_primed, ps_base):
    """Rule 2: no speaker with >= 20 scored words below min(90 %, baseline per-speaker - 5 pp)."""
    bad = []
    for n, (a, k) in ps_primed.items():
        if a is None:
            continue
        b = ps_base[n][0]
        thr = 0.90 if b is None else min(0.90, b - 0.05)
        if a < thr:
            bad.append(n)
    return bad


def excerpt_table():
    print("\n## Test 1 (b)/(c): excerpts X1, X2 — word agreement\n")
    print("| excerpt | run | map (slot→name) | agreement % (n) | baseline best-map % | Δ pp | unlabelled % (base) | per speaker | verdict |")
    print("|---|---|---|---|---|---|---|---|---|")
    for exc in ("X1", "X2"):
        base = load(exc, "none", 0)
        bm, ba, bn = pc.best_mapping(base["rows"], NAMES)
        bps = pc.per_speaker(base["rows"], bm, NAMES)
        print(f"| {exc} | no priming (best 1:1 map {bm}) | – | {pct(ba)} ({bn}) | {pct(ba)} | 0 | {pct(pc.unlabelled_share(base['rows']))} | {per_spk_str(bps)} | baseline |")
        for order, gap in (("S1,S2,S3", 1.0), ("S3,S2,S1", 1.0), ("S1,S2,S3", 0.0), ("S1,S2,S3", 2.0)):
            run = load(exc, order, gap)
            if not run:
                continue
            m = fixed_map(run)
            a, n = pc.agreement(run["rows"], m)
            ps = pc.per_speaker(run["rows"], m, NAMES)
            ul, ulb = pc.unlabelled_share(run["rows"]), pc.unlabelled_share(base["rows"])
            bad = per_speaker_ok(ps, bps)
            ok = a >= ba - 0.02 and ul <= ulb + 0.02 and not bad
            sec = "" if (order, gap) in (("S1,S2,S3", 1.0), ("S3,S2,S1", 1.0)) else " (secondary)"
            print(f"| {exc} | {order.replace(',', '')} gap {gap:g}{sec} | {m} | {pct(a)} ({n}) | {pct(ba)} | {100 * (a - ba):+.1f} | {pct(ul)} ({pct(ulb)}) | {per_spk_str(ps)} | {'pass' if ok else 'FAIL ' + ','.join(bad)} |")


def block_table():
    base = load("L", "none", 0)
    t0 = EXC["L"][0]
    print("\n## Test 1 (d): L = 40:00–60:00, per 5-min block\n")
    print("| run | block | words scored | agreement % | baseline (block best map) % | threshold % | per speaker (fixed map) | verdict |")
    print("|---|---|---|---|---|---|---|---|")
    for order in ("S1,S2,S3", "S3,S2,S1"):
        run = load("L", order, 1.0)
        if not run:
            continue
        m = fixed_map(run)
        verdicts = []
        for i, (rb, bb) in enumerate(zip(pc.block_rows(run["rows"], t0, BLOCK_S), pc.block_rows(base["rows"], t0, BLOCK_S))):
            a, n = pc.agreement(rb, m)
            bm, ba, bn = pc.best_mapping(bb, NAMES)
            bps = pc.per_speaker(bb, bm, NAMES)
            ps = pc.per_speaker(rb, m, NAMES)
            thr = min(0.95, ba - 0.02)
            bad = per_speaker_ok(ps, bps)
            ok = n >= 100 and a >= thr and not bad
            verdicts.append("n<100" if n < 100 else ok)
            print(f"| {order.replace(',', '')} | {i * 5}–{i * 5 + 5} min | {n} | {pct(a)} | {pct(ba)} | {pct(thr)} | {per_spk_str(ps)} | {'pass' if ok else ('not decidable' if n < 100 else 'FAIL ' + ','.join(bad))} |")
        print(f"| {order.replace(',', '')} | **all blocks** | | | | | | **{'pass' if all(v is True for v in verdicts) else 'not all pass'}** |")


def a_table():
    a = json.load(open(OUT / "a.json"))
    print("\n## Test 1 (a): slot assignment during priming\n")
    print("| order | gap s | slots (clip order) | dominant-slot share | collision/issues | k→k |")
    print("|---|---|---|---|---|---|")
    for k, v in a.items():
        o, g = k.split("|")
        print(f"| {o.replace(',', '')} | {g} | {[r['slot'] for r in v['report']]} | {[r['share'] for r in v['report']]} | {v['issues'] or '–'} | {'yes' if v['assumed_ok'] else 'NO'} |")


def t2_table():
    print("\n## Test 2: cross-session (clip = 172345 36–57 s, user only)\n")
    print("| stream | prime | user clip's slot u | user words in u (gated) | user words in u (raw) | other-person words in u (gated / raw) | other person's main slot | unlabelled % | verdict |")
    print("|---|---|---|---|---|---|---|---|---|")
    for session, start in (("175114", 0), ("175114", 4.8), ("170614", 0)):
        for pr in ("user", "none", "user170614"):
            f = OUT / f"t2-{session}-from{start:g}-{pr}.json"
            if not f.exists():
                continue
            d = json.load(open(f))
            ws = d["words"]
            truth = []
            for w in ws:
                if session == "170614":
                    truth.append("user" if (w["s"] < 4 or w["s"] > 28) else ("other" if 8 <= w["s"] <= 26 else "user"))
                else:
                    t = "user" if (w["live"] == 0 or (w["w"] == "Er" and w["live"] == -1)) else "other"
                    truth.append(t)
            u = d["report"][0]["slot"] if d["report"] else None
            if pr == "none":
                # control: the slot that holds most user words (arrival order)
                from collections import Counter
                u = Counter(w["slot"] for w, t in zip(ws, truth) if t == "user" and isinstance(w["slot"], int)).most_common(1)[0][0]
            lab = [(w, t) for w, t in zip(ws, truth) if isinstance(w["slot"], int)]
            ungated = [(w, t) for w, t in lab if not w["gated"]]

            def cnt(pairs, who, inu):
                return sum(1 for w, t in pairs if t == who and (w["slot"] == u) == inu)
            uw_g, uw_r = [p for p in ungated if p[1] == "user"], [p for p in lab if p[1] == "user"]
            fr_g = f"{cnt(ungated, 'user', True)}/{len(uw_g)}"
            fr_r = f"{cnt(lab, 'user', True)}/{len(uw_r)}"
            ot_g, ot_r = cnt(ungated, "other", True), cnt(lab, "other", True)
            from collections import Counter
            oc = Counter(w["slot"] for w, t in ungated if t == "other")
            main = oc.most_common(1)[0] if oc else None
            ml = f"slot {main[0]} ({main[1]}/{sum(oc.values())})" if main else "–"
            unl = sum(w["slot"] is None for w in ws) / len(ws)
            ok = (cnt(ungated, "user", True) >= 0.95 * len(uw_g) and ot_g <= 1)
            if session != "170614" and main:
                ok = ok and main[0] != u and main[1] >= 0.9 * sum(oc.values())
            guard = unl <= 0.10
            label = f"{session} from {start:g}s"
            verdict = "control" if pr == "none" else ("extra (post-hoc)" if pr != "user" else ("pass" if ok and guard else ("counts ok, **guard FAIL**" if ok else "FAIL")))
            print(f"| {label} | {pr} | {u} | {fr_g} | {fr_r} | {ot_g} / {ot_r} | {ml} | {pct(unl)} | {verdict} |")


def extras_table():
    print("\n## Extras (post-hoc, not in the verdict): shorter clips, first N seconds of each clip, gap 1 s\n")
    print("| excerpt | order | clip length | map | slots by clip | agreement % (n) | baseline % |")
    print("|---|---|---|---|---|---|---|")
    for exc in ("X1", "X2"):
        base = load(exc, "none", 0)
        ba = pc.best_mapping(base["rows"], NAMES)[1]
        for order in ("S1,S2,S3", "S3,S2,S1"):
            for c in (10, 5):
                f = OUT / f"t1-{exc}-{order.replace(',', '')}-g1-c{c}.json"
                if not f.exists():
                    continue
                run = json.load(open(f))
                a, n = pc.agreement(run["rows"], fixed_map(run))
                print(f"| {exc} | {order.replace(',', '')} | {c} s | {fixed_map(run)} | {[r['slot'] for r in run['report']]} | {pct(a)} ({n}) | {pct(ba)} |")


def main():
    for f in (a_table, excerpt_table, block_table, t2_table, extras_table):
        try:
            f()
        except FileNotFoundError as e:
            print(f"({f.__name__}: missing {e.filename})")
