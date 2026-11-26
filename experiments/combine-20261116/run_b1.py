"""Run B1 (algorithmic ALIGN) and score A vs B1. Prints stats only."""
import json
import os
import pathlib
import re
import sys

import combine as c

ROOT = pathlib.Path(__file__).resolve().parents[2]
A_PATH = ROOT / "transcripts/test-ot-mlx4-meeting-combined-validated-91m.md"
P_PATH = ROOT / "transcripts/sample-meeting_transcript.md"
R_PATH = pathlib.Path(os.environ.get(
    "GEMINI_REF", "transcripts/gemini-reference.md"))
BF16_PATH = ROOT / "transcripts/test-ot-meeting-nemotron30b-bf16-speakers-adaptive-combined.md"
OUT_B1 = ROOT / "transcripts/test-ot-combine-b1-parakeet-mlx4tags.md"
OUT_JSON = pathlib.Path(__file__).with_name("results-b1.json")


def main():
    a_text = A_PATH.read_text(encoding="utf-8")
    a_tok, a_lab = c.parse_tagged(a_text)
    leaves = []
    for lab in a_lab:
        leaf = c.leaf_of(lab)
        if not leaves or leaves[-1] != leaf:
            leaves.append(leaf)
    surface = c.surface_tokens(P_PATH.read_text(encoding="utf-8"))
    p_tok = [t for _, ts in surface for t in ts]
    ref = c.norm_tokens(c.strip_meta(R_PATH.read_text(encoding="utf-8")))

    b_lab, direct = c.transfer(a_tok, a_lab, p_tok)
    back, _ = c.transfer(p_tok, b_lab, a_tok)

    sa, da, ia, n = c.wer_counts(a_tok, ref)
    sb, db, ib, _ = c.wer_counts(p_tok, ref)
    blk_a = c.block_errors(a_tok, ref, 50)
    blk_b = c.block_errors(p_tok, ref, 50)
    lo, hi = c.bootstrap_diff_ci(blk_a, blk_b)

    res = {
        "n_ref": n, "n_a": len(a_tok), "n_b": len(p_tok),
        "unlabelled_a_tokens": sum(1 for l in a_lab if l == "?"),
        "leaves": len(leaves),
        "wer_a": (sa + da + ia) / n, "sdi_a": [sa, da, ia],
        "wer_b": (sb + db + ib) / n, "sdi_b": [sb, db, ib],
        "wer_diff_a_minus_b": (sa + da + ia - sb - db - ib) / n,
        "ci95_diff": [lo, hi],
        "blocks_b_better": sum(1 for x, y in zip(blk_a, blk_b) if y[0] < x[0]),
        "blocks_a_better": sum(1 for x, y in zip(blk_a, blk_b) if x[0] < y[0]),
        "direct_coverage": sum(direct) / len(direct),
        "roundtrip_agreement": sum(x == y for x, y in zip(back, a_lab)) / len(a_lab),
        "leaf_monotonic": c.leaf_monotonic(b_lab, leaves),
        "turns_a": c.turns(a_lab), "turns_b": c.turns(b_lab),
    }
    # Robustness (added after first run, per reviewer; decision rule unchanged)
    keep = set()
    ref_f = c.norm_tokens(c.strip_meta(R_PATH.read_text(encoding="utf-8")), keep)
    a_f, _ = c.parse_tagged(a_text, keep)
    p_f = c.norm_tokens(c.strip_meta(P_PATH.read_text(encoding="utf-8")), keep)
    def w(h, r):
        s_, d_, i_, n_ = c.wer_counts(h, r)
        return round((s_ + d_ + i_) / n_, 4)
    f_tok, f_lab = c.parse_tagged(BF16_PATH.read_text(encoding="utf-8"))
    bf_b_lab, bf_direct = c.transfer(f_tok, f_lab, p_tok)
    bf_back, _ = c.transfer(p_tok, bf_b_lab, f_tok)
    res["robust"] = {
        "wer_fillers_kept": {"A": w(a_f, ref_f), "B": w(p_f, ref_f)},
        "wer_bf16_alone": w(f_tok, ref),
        "bf16_tags_on_parakeet": {
            "direct_coverage": round(sum(bf_direct) / len(bf_direct), 4),
            "roundtrip_agreement": round(sum(x == y for x, y in zip(bf_back, f_lab)) / len(f_lab), 4),
            "turns_src": c.turns(f_lab), "turns_b": c.turns(bf_b_lab)},
        "substitutions_only_rate": {"A": round(sa / n, 4), "B": round(sb / n, 4)},
    }
    OUT_B1.write_text("# B1 — Parakeet words + 30B MLX 4-bit tags (algorithmic ALIGN)\n\n"
                      "- tags chunk-local (<spk:{leaf}:N>), transferred by word-level Levenshtein alignment\n"
                      "- experiment: docs/combine-experiment.md\n\n" + c.render(surface, b_lab),
                      encoding="utf-8")
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    sys.exit(main())
