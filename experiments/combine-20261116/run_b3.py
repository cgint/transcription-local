"""Run B3 (LLM ALIGN, constrained: speaker per numbered Parakeet sentence). Stats only."""
import json
import pathlib
import sys
import time

import combine as c
import llm_align as la
import run_b1 as r1

RAW = r1.ROOT / "transcripts/test-ot-combine-b3-raw"
OUT_B3 = r1.ROOT / "transcripts/test-ot-combine-b3-parakeet-mlx4tags-llm-sent.md"
OUT_JSON = pathlib.Path(__file__).with_name("results-b3.json")


def main():
    a_text = r1.A_PATH.read_text(encoding="utf-8")
    a_tok, a_lab = c.parse_tagged(a_text)
    surface = c.surface_tokens(r1.P_PATH.read_text(encoding="utf-8"))
    p_tok = [t for _, ts in surface for t in ts]
    b1_lab, _ = c.transfer(a_tok, a_lab, p_tok)
    a_leaf = la.leaf_texts(a_text)
    RAW.mkdir(exist_ok=True)
    b3_lab, per_leaf = [], []
    for n, (leaf, span) in enumerate(la.spans_by_leaf(surface, b1_lab)):
        sents = la.sentences(span)
        b = "\n".join(f"{i + 1}. " + " ".join(span[k][0] for k in s) for i, s in enumerate(sents))
        f = RAW / f"{n:02d}.json"
        if f.exists():
            rec = json.loads(f.read_text())
        else:
            t0 = time.time()
            out, finish, usage = la.ask_prompt(la.PROMPT_SENT.format(a=a_leaf[leaf], b=b),
                                               max_tokens=8 * len(sents) + 64)
            rec = {"leaf": leaf, "out": out, "finish": finish, "usage": usage,
                   "secs": round(time.time() - t0, 1), "settings": la.SETTINGS}
            f.write_text(json.dumps(rec, ensure_ascii=False))
        s_lab, missing = la.parse_sentence_labels(rec["out"], len(sents), leaf)
        for s, lab in zip(sents, s_lab):
            b3_lab += [lab] * sum(len(span[k][1]) for k in s)
        per_leaf.append({"n": n, "sentences": len(sents), "missing": missing,
                         "finish": rec["finish"], "secs": rec["secs"]})
        print(json.dumps(per_leaf[-1]), flush=True)
    assert len(b3_lab) == len(p_tok)
    back, _ = c.transfer(p_tok, b3_lab, a_tok)
    res = {"sentences": sum(p["sentences"] for p in per_leaf),
           "missing_sentence_labels": sum(p["missing"] for p in per_leaf),
           "roundtrip_agreement": sum(x == y for x, y in zip(back, a_lab)) / len(a_lab),
           "agreement_b3_vs_b1": sum(x == y for x, y in zip(b3_lab, b1_lab)) / len(p_tok),
           "turns_b3": c.turns(b3_lab), "turns_b1": c.turns(b1_lab),
           "leaf_monotonic": c.leaf_monotonic(b3_lab, list(a_leaf)),
           "secs_total": round(sum(p["secs"] for p in per_leaf), 1), "per_leaf": per_leaf}
    OUT_B3.write_text("# B3 — Parakeet words + 30B MLX 4-bit tags (LLM ALIGN per sentence, local Qwen3.6-27B)\n\n"
                      "- experiment: docs/combine-experiment.md\n\n" + c.render(surface, b3_lab), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "per_leaf"}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
