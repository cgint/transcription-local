"""Forced-aligner word timings for Rumble text vs Parakeet v3 word starts (agreement only; no ground-truth timings)."""
import json, sys
import score as sc, score_ctc as sct
c = sc.c


def words(tag):
    run = json.load(open(sc.T / f"test-ot-rumble-align-{tag}.json"))
    ws = []
    for ch in run["chunks"]:
        for w in ch["words"]:
            n = c.norm_word(w["w"])
            if len(n) == 1:
                ws.append((n[0], w["s"], w["e"]))
    return run["meta"], ws


def main():
    res = {}
    for tag, (a, b) in {"D-German-c30": (630, 720), "M-German-c30": (5100, 5280), "full-German-c30": (0, 1e9)}.items():
        try:
            meta, ws = words(tag)
        except FileNotFoundError:
            continue
        res[tag] = {"rtf": meta["rtf"], "peak_rss_gib": meta["peak_rss_gib"], "timing_vs_v3": sct.summ(sct.offsets(ws, sct.v3_single(a, b)))}
    return res


if __name__ == "__main__":
    json.dump(main(), sys.stdout, indent=1)
