"""CTC-head results: greedy WER vs Gemini (same method) and CTC word-timing offsets vs Parakeet v3 word starts (no ground truth for timings)."""
import json, statistics, sys
from rapidfuzz.distance import Levenshtein
import score as sc
c, gs = sc.c, sc.gs


def ctc_words(tag):
    run = json.load(open(sc.T / f"test-ot-rumble-ctc-{tag}.json"))
    ws = []
    for ch in run["chunks"]:
        for w in ch["words"]:
            n = c.norm_word(w["w"])
            if len(n) == 1:
                ws.append((n[0], w["s"], w["e"]))
    return run, ws


def v3_single(t0, t1):
    out = []
    for w, s, e in sc.v3_words():
        n = c.norm_word(w)
        if len(n) == 1 and t0 <= s < t1:
            out.append((n[0], s, e))
    return out


def offsets(a, b):
    """equal-word pairs between a (ctc) and b (v3): signed start offsets ctc - v3."""
    d = []
    for op in Levenshtein.opcodes([x[0] for x in a], [x[0] for x in b]):
        if op.tag == "equal":
            for k in range(op.src_end - op.src_start):
                d.append(a[op.src_start + k][1] - b[op.dest_start + k][1])
    return d


def summ(d):
    ad = sorted(abs(x) for x in d)
    return {"n_pairs": len(d), "median_signed_s": round(statistics.median(d), 3), "median_abs_s": round(statistics.median(ad), 3),
            "p95_abs_s": round(ad[int(0.95 * len(ad))], 3), "within_0.2s": round(sum(1 for x in ad if x <= 0.2) / len(ad), 3),
            "within_0.5s": round(sum(1 for x in ad if x <= 0.5) / len(ad), 3)}


def main():
    res = {}
    for tag, (a, b) in {"D-c30": (630, 720), "M-c30": (5100, 5280)}.items():
        run, ws = ctc_words(tag)
        ref = gs.span(a, b)
        text = c.norm_tokens(" ".join(ch["text"] for ch in run["chunks"]))
        res[tag] = {"wer": sc.wer(text, ref), "rtf": run["meta"]["rtf"], "timing_vs_v3": summ(offsets(ws, v3_single(a, b)))}
    try:
        run, ws = ctc_words("full-c30")
        ref = c.norm_tokens(c.strip_meta(gs.GEMINI_REF.read_text(encoding="utf-8")))
        text = c.norm_tokens(" ".join(ch["text"] for ch in run["chunks"]))
        res["full-c30"] = {"wer": sc.wer(text, ref), "rtf": run["meta"]["rtf"], "peak_rss_gib": run["meta"]["peak_rss_gib"], "load_s": run["meta"]["load_s"],
                           "timing_vs_v3": summ(offsets(ws, v3_single(0, 1e9)))}
    except FileNotFoundError:
        pass
    return res


if __name__ == "__main__":
    json.dump(main(), sys.stdout, indent=1)
