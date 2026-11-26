"""Score persisted Rumble runs vs the Gemini reference. Prints stats only (no transcript text).

Excerpts M (85:00-88:00) and D (10:30-12:00): reference span as in earlier baselines (gemini_span). Parakeet v3 comparators:
standalone clip (this env, chunk 120/15) and the full-file v3 word timeline restricted to the window.
Full meeting: reference = whole Gemini text; baselines = real Parakeet v3 (full-file token timeline) and Parakeet Ultra (Hex transcript P_PATH of run_b1); paired block bootstrap.
"""
import json, re, sys, collections
import score as sc
c, gs = sc.c, sc.gs

P_PATH = sc.T / "sample-meeting_transcript.md"
FILL = c.FILLERS


def load(tag):
    return json.load(open(sc.T / f"test-ot-rumble-{tag}.json"))


def toks(run, drop=FILL):
    return c.norm_tokens(" ".join(ch["text"] for ch in run["chunks"]), drop)


def digit_share(tokens):
    return round(sum(1 for t in tokens if re.search(r"\d", t)) / max(1, len(tokens)), 4)


def langs(run):
    return dict(collections.Counter(ch["lang"] for ch in run["chunks"]))


def excerpt_table():
    rows = []
    for name, (a, b) in {"M": (5100, 5280), "D": (630, 720)}.items():
        ref = gs.span(a, b)
        v3_clip = c.norm_tokens((sc.T / f"test-ot-rumble-v3-{name}.txt").read_text(), FILL)
        out = {"ref_words": len(ref), "v3_demo_json": demo_json_v3_D() if name == "D" else None, "v3_clip": sc.wer(v3_clip, ref), "v3_fullfile_window": sc.wer(sc.v3_window(a, b), ref)}
        for tag in (f"{name}-German-c30", f"{name}-auto-c30", f"{name}-German-single", f"{name}-auto-single",
                    f"{name}-German-c30-filler", f"{name}-German-c30-nodigits", f"{name}-German-c10", f"{name}-German-c5",
                    f"{name}-German-c30-torch"):
            try:
                run = load(tag)
            except FileNotFoundError:
                continue
            res = sc.wer(toks(run), ref)
            res.update(rtf=run["meta"]["rtf"], hit_max=run["meta"]["n_hit_max"], digit_share=digit_share(toks(run)), langs=langs(run))
            out[tag] = res
        out["digit_share_ref"] = digit_share(ref)
        out["digit_share_v3_clip"] = digit_share(v3_clip)
        rows.append((name, out))
    return rows


def demo_json_v3_D():
    """Parakeet v3 words of the demo excerpt (transcripts/demo/meeting-630-720-v2/demo.json) vs the D reference span."""
    d = json.load(open(sc.T / "demo/meeting-630-720-v2/demo.json"))
    toks = c.norm_tokens(" ".join(w["w"] for w in d["words"]), FILL)
    return sc.wer(toks, gs.span(630, 720))


def full_table():
    """Full meeting vs the whole Gemini text. Baselines: real Parakeet v3 (full-file token timeline) and Parakeet Ultra (Hex transcript, P_PATH)."""
    g_raw = c.strip_meta(gs.GEMINI_REF.read_text(encoding="utf-8"))
    ref = c.norm_tokens(g_raw)
    ref_f = c.norm_tokens(g_raw, set())
    base = {"v3": (sc.v3_window(0, 1e9), sc.v3_window(0, 1e9, set())),
            "ultra": (c.norm_tokens(c.strip_meta(P_PATH.read_text(encoding="utf-8"))), c.norm_tokens(c.strip_meta(P_PATH.read_text(encoding="utf-8")), set()))}
    out = {"ref_words": len(ref), "digit_share_ref": digit_share(ref)}
    for name, (h, h_f) in base.items():
        out[name] = sc.wer(h, ref)
        out[name + "_fillers_kept"] = sc.wer(h_f, ref_f)
        out["digit_share_" + name] = digit_share(h)
    blk = {n: c.block_errors(h, ref, 50) for n, (h, _) in base.items()}
    for tag in ("full-German-c30", "full-auto-c30", "full-German-c30-filler"):
        try:
            run = load(tag)
        except FileNotFoundError:
            continue
        h = toks(run)
        res = sc.wer(h, ref)
        b_r = c.block_errors(h, ref, 50)
        for name in base:
            lo, hi = c.bootstrap_diff_ci(b_r, blk[name])
            res[f"diff_vs_{name}"] = round(res["wer"] - out[name]["wer"], 4)
            res[f"ci95_vs_{name}"] = [round(lo, 4), round(hi, 4)]
            res[f"blocks_rumble_better_vs_{name}"] = sum(1 for x, y in zip(b_r, blk[name]) if x[0] < y[0])
            res[f"blocks_{name}_better"] = sum(1 for x, y in zip(b_r, blk[name]) if y[0] < x[0])
        res.update(fillers_kept=sc.wer(toks(run, set()), ref_f), digit_share=digit_share(h), hit_max=run["meta"]["n_hit_max"], langs=langs(run),
                   rtf=run["meta"]["rtf"], load_s=run["meta"]["load_s"], peak_rss_gib=run["meta"]["peak_rss_gib"], n_chunks=run["meta"]["n_chunks"], words=len(h))
        out[tag] = res
    return out


if __name__ == "__main__":
    json.dump({"excerpts": dict(excerpt_table()), "full": full_table()}, sys.stdout, indent=1, ensure_ascii=False)
