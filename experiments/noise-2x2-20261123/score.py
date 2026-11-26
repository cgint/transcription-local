"""Score every 2x2 noise cell (raw & Inworld-isolated) x (Ultra, Fluid) vs the
Gemini reference spans.

Inputs (all private):
  transcripts/noise-2x2/ref-{M,D}.txt                  Gemini reference spans
  transcripts/noise-2x2/dec/{EX}-{COND}-{variant}.json  ASR decodes
  transcripts/noise-2x2/smoke.json                      20 s clean-speech retention
Outputs:
  experiments/noise-2x2-20261123/results.json          numeric only
  prints a summary table

Variants: ultra, fluid, inworld-ultra, inworld-fluid.
Normalisation, WER and S/D/I come from the combine experiment
(c.norm_tokens, c.wer_counts). wer_counts(hyp, ref) -> (S, D, I, n_ref):
D = ref word missing from hyp (foreground deletion), I = extra hyp word.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/combine-20261116"),
                str(ROOT / "experiments/combine-20261116/spkref")]
import combine as c  # noqa: E402

DUR = {"M": 180.0, "D": 90.0}
VARIANTS = ("ultra", "fluid", "inworld-ultra", "inworld-fluid")


def cell(p):
    d = json.load(open(p))
    hyp = c.norm_tokens(d.get("text", ""))
    decode_s = float(d.get("decode_s") or 0)
    return d, hyp, decode_s


def main():
    dec = ROOT / "transcripts/noise-2x2/dec"
    rows = {}
    for ex in ("M", "D"):
        ref = c.norm_tokens((ROOT / f"transcripts/noise-2x2/ref-{ex}.txt").read_text(encoding="utf-8").strip())
        for cond in ("clean", "babble10", "babble5"):
            for var in VARIANTS:
                p = dec / f"{ex}-{cond}-{var}.json"
                if not p.exists():
                    print("missing", p.name)
                    continue
                d, hyp, decode_s = cell(p)
                S, D, I, n = c.wer_counts(hyp, ref)
                rows[f"{ex}/{cond}/{var}"] = {
                    "ref_words": n,
                    "hyp_words": len(hyp),
                    "substitutions": S,
                    "deletions": D,
                    "insertions": I,
                    "wer_pct": round(100 * (S + D + I) / n, 2),
                    "deletion_pct": round(100 * D / n, 2),
                    "insertion_pct": round(100 * I / n, 2),
                    "decode_s": round(decode_s, 2),
                    "rtf": round(decode_s / DUR[ex], 4),
                    "repo": d.get("repo"),
                    "bits": d.get("bits"),
                }
    # derivations: deltas vs the Raw Ultra cell per (excerpt, condition)
    for ex in ("M", "D"):
        base = f"{ex}/clean/ultra"
        for cond in VARIANTS and ("clean", "babble10", "babble5"):
            for var in VARIANTS:
                key = f"{ex}/{cond}/{var}"
                if key not in rows:
                    continue
                rows[key]["delta_wer_vs_raw_ultra_pp"] = round(
                    rows[key]["wer_pct"] - rows[base]["wer_pct"], 2)
                rows[key]["delta_deletion_vs_raw_ultra_pp"] = round(
                    rows[key]["deletion_pct"] - rows[base]["deletion_pct"], 2)
    out = Path(__file__).resolve().parent / "results.json"
    payload = {"rows": rows}
    smoke_p = Path(__file__).resolve().parent / "smoke-20s.json"
    if smoke_p.exists():
        payload["smoke_20s_clean_speech"] = json.load(open(smoke_p))
    iso_p = ROOT / "transcripts/noise-2x2/isolator.json"
    if iso_p.exists():
        payload["isolator"] = json.load(open(iso_p))
    json.dump(payload, open(out, "w"), ensure_ascii=False, indent=2)
    print("wrote", out)
    # summary table
    for ex in ("M", "D"):
        print(f"\n=== Excerpt {ex} (ref {rows[f'{ex}/clean/ultra']['ref_words']} words) ===")
        print(f"{'cell':<24}{'WER%':>8}{'D%':>7}{'I%':>7}{'ΔWER vs rawUltra':>20}{'Δdel':>8}{'RTF':>8}")
        for cond in ("clean", "babble10", "babble5"):
            for var in VARIANTS:
                r = rows.get(f"{ex}/{cond}/{var}")
                if not r:
                    continue
                print(f"{ex}/{cond}/{var:<12}{r['wer_pct']:>8.2f}{r['deletion_pct']:>7.2f}"
                      f"{r['insertion_pct']:>7.2f}{r['delta_wer_vs_raw_ultra_pp']:>20.2f}"
                      f"{r['delta_deletion_vs_raw_ultra_pp']:>8.2f}{r['rtf']:>8.3f}")


if __name__ == "__main__":
    main()
