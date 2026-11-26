"""Table of the LLM-correction evaluation from the private result files (transcripts/test-ot-llm-<label>[-E]-<ctx>.json).
Prints counts only (no meeting text). Usage: uv run python summarize_llm.py q9b q4b q2b"""
import json
import pathlib
import statistics
import sys

T = pathlib.Path(__file__).resolve().parents[2] / "transcripts"


def cell(label, ctx):
    out = {}
    for tag, suffix in (("MD", ""), ("E", "-E")):
        f = T / f"test-ot-llm-{label}{suffix}-{ctx}.json"
        if f.exists():
            out[tag] = json.load(open(f))
    return out


def row(label, ctx):
    c = cell(label, ctx)
    ex = {}
    lat = []
    for d in c.values():
        for x, r in d["excerpts"].items():
            ex[x] = r
            lat += r["llm"]["latency_s"]
    if not ex:
        return None
    g = lambda keys: [ex[k] for k in keys if k in ex]
    def agg(keys):
        rs = g(keys)
        s = lambda f: sum(f(r) for r in rs)
        rej = {}
        for r in rs:
            for k, v in r["llm"]["rejected"].items():
                rej[k] = rej.get(k, 0) + v
        return {"fixed": s(lambda r: r["after_live"]["fixed"]), "broken": s(lambda r: r["after_live"]["broken"]),
                "applied": s(lambda r: r["llm"]["applied"]), "proposed": s(lambda r: r["llm"]["proposed"]),
                "guard_rej": rej.get("similarity", 0), "parse_fail": s(lambda r: r["llm"]["parse_fail"]),
                "wer_base": round(100 * s(lambda r: r["after_live"]["wer_base"] * r["after_live"]["n_ref"]) / max(1, s(lambda r: r["after_live"]["n_ref"])), 2),
                "wer_new": round(100 * s(lambda r: r["after_live"]["wer_new"] * r["after_live"]["n_ref"]) / max(1, s(lambda r: r["after_live"]["n_ref"])), 2),
                "slices_worse": sum(1 for r in rs if r["after_live"]["broken"] > r["after_live"]["fixed"]), "n": len(rs)}
    return {"MD": agg(["M", "D"]), "E": agg([f"E{i}" for i in range(1, 7)]), "all": agg(list(ex)),
            "lat_med": round(statistics.median(lat), 2) if lat else None}


if __name__ == "__main__":
    print("| model | context | set | fixed | broken | applied/proposed | guard-rej | WER base→new | slices with broken>fixed | median s/run |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label in sys.argv[1:]:
        for ctx in ("none", "terms-repo.txt"):
            r = row(label, ctx)
            if not r:
                continue
            for k in ("MD", "E", "all"):
                a = r[k]
                if a["n"]:
                    print(f"| {label} | {'terms' if ctx != 'none' else 'none'} | {k} | {a['fixed']} | {a['broken']} | {a['applied']}/{a['proposed']} | {a['guard_rej']} | {a['wer_base']}→{a['wer_new']} % | {a['slices_worse']}/{a['n']} | {r['lat_med'] if k == 'all' else ''} |")
