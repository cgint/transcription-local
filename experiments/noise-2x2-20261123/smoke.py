"""20 s clean-speech retention smoke test (step 3) — scorer only.

The decodes are produced by the pinned decoders in separate processes
(see run_smoke.sh): raw and isolated 20 s clips through Ultra MLX and Fluid
8-bit. This reads those JSONs and reports word count, RTF, and whether
Inworld dropped real words (Trelis failed by dropping 28.5%).

Writes experiments/noise-2x2-20261123/smoke-20s.json (numeric only).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/combine-20261116"),
                str(ROOT / "experiments/combine-20261116/spkref")]
import combine as c  # noqa: E402

DEC = ROOT / "transcripts/noise-2x2/dec"
DUR = 20.0
OUT = Path(__file__).resolve().parent / "smoke-20s.json"


def words(text):
    return [w for w in c.norm_tokens(text) if w]


def main():
    res = {}
    for label in ("20s-raw", "20s-inworld"):
        row = {}
        for var in ("ultra", "fluid"):
            p = DEC / f"{label}-{var}.json"
            d = json.load(open(p))
            hyp = words(d.get("text", ""))
            decode_s = float(d.get("decode_s") or 0)
            row[var] = {"n_words": len(hyp), "decode_s": round(decode_s, 2),
                        "rtf": round(decode_s / DUR, 4)}
        res[label] = row
    # dropped-word delta on Ultra: raw words absent from the isolated decode
    ru = words(json.load(open(DEC / "20s-raw-ultra.json"))["text"])
    iu = words(json.load(open(DEC / "20s-inworld-ultra.json"))["text"])
    dropped = sum(1 for w in ru if w not in iu)
    res["dropped_raw_words_ultra"] = dropped
    res["dropped_raw_word_pct_ultra"] = round(100 * dropped / max(len(ru), 1), 2)
    # WER between the two decodes (normalised), raw as reference
    S, D, I, n = c.wer_counts(words(json.load(open(DEC / "20s-inworld-ultra.json"))["text"]),
                              words(json.load(open(DEC / "20s-raw-ultra.json"))["text"]))
    res["wer_isolated_vs_raw_ultra_pct"] = round(100 * (S + D + I) / n, 2)
    out = Path(__file__).resolve().parent / "smoke-20s.json"
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
