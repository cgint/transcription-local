"""Run B2 (LLM ALIGN per 30B leaf) and score vs A and B1. Prints stats only."""
import json
import pathlib
import sys
import time

import combine as c
import llm_align as la
import run_b1 as r1

RAW = r1.ROOT / "transcripts/test-ot-combine-b2-raw"
OUT_B2 = r1.ROOT / "transcripts/test-ot-combine-b2-parakeet-mlx4tags-llm.md"
OUT_JSON = pathlib.Path(__file__).with_name("results-b2.json")


def main(limit=None):
    a_text = r1.A_PATH.read_text(encoding="utf-8")
    a_tok, a_lab = c.parse_tagged(a_text)
    surface = c.surface_tokens(r1.P_PATH.read_text(encoding="utf-8"))
    p_tok = [t for _, ts in surface for t in ts]
    b1_lab, _ = c.transfer(a_tok, a_lab, p_tok)
    a_leaf = la.leaf_texts(a_text)
    spans = la.spans_by_leaf(surface, b1_lab)
    RAW.mkdir(exist_ok=True)
    b2_lab, per_leaf = [], []
    for n, (leaf, span) in enumerate(spans):
        if limit is not None and n >= limit:
            break
        span_tok = [t for _, ts in span for t in ts]
        f = RAW / f"{n:02d}.json"
        if f.exists():
            rec = json.loads(f.read_text())
        else:
            b = " ".join(w for w, _ in span)
            t0 = time.time()
            out, finish, usage = la.ask(a_leaf[leaf], b, max_tokens=4 * len(b.split()) + 256)
            rec = {"leaf": leaf, "out": out, "finish": finish, "usage": usage,
                   "secs": round(time.time() - t0, 1), "settings": la.SETTINGS}
            f.write_text(json.dumps(rec, ensure_ascii=False))
        o_tok, o_lab = la.parse_output(rec["out"], leaf)
        preserved = o_tok == span_tok and None not in o_lab
        if preserved:
            labs = o_lab
        else:  # counted as failure; labels repaired by alignment for scoring
            o_lab = [l if l is not None else f"{leaf}:?" for l in o_lab]
            labs, _ = c.transfer(o_tok, o_lab, span_tok) if o_tok else ([f"{leaf}:?"] * len(span_tok), None)
        b2_lab += labs
        per_leaf.append({"n": n, "words": len(span_tok), "preserved": preserved,
                         "finish": rec["finish"], "secs": rec["secs"],
                         "tok_diff": c.wer_counts(o_tok, span_tok)[:3] if not preserved else [0, 0, 0]})
        print(json.dumps(per_leaf[-1]), flush=True)
    n_tok = len(b2_lab)
    b1_part = b1_lab[:n_tok]
    a_part_end = None
    res = {"leaves_done": len(per_leaf),
           "leaves_preserved": sum(p["preserved"] for p in per_leaf),
           "agreement_b2_vs_b1": sum(x == y for x, y in zip(b2_lab, b1_part)) / n_tok,
           "turns_b1_part": c.turns(b1_part), "turns_b2": c.turns(b2_lab),
           "per_leaf": per_leaf}
    if n_tok == len(p_tok):
        back, _ = c.transfer(p_tok, b2_lab, a_tok)
        res["roundtrip_agreement"] = sum(x == y for x, y in zip(back, a_lab)) / len(a_lab)
        OUT_B2.write_text("# B2 — Parakeet words + 30B MLX 4-bit tags (LLM ALIGN, local Qwen3.6-27B)\n\n"
                          "- experiment: docs/combine-experiment.md\n\n" + c.render(surface, b2_lab),
                          encoding="utf-8")
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_leaf"}, indent=2))


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else None))
