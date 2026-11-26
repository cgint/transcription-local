"""compare_bf16_parakeet.py — private cross-model comparison, counts only.

Compares the BF16 Nemotron output (run 1, bf16_mps.txt) against the existing
Parakeet 20s segment transcript (seg_parakeet_172945.txt), both under agent/scratch
(private). Normalizes words (lowercase, strip punctuation), then reports:
  - per-model unique + total word counts
  - word-overlap Jaccard and the raw symmetric-difference sizes
  - a word-level Levenshtein similarity (edit distance over the word sequences)
Prints ONLY counts and ratios — never the transcript content. This is NOT a
ground-truth accuracy metric; both are model outputs on the same 20s clip.
"""
import json
import re
import sys
from pathlib import Path

from paths import EVIDENCE, PRIVATE_OUT

BF16 = PRIVATE_OUT / "bf16_mps.txt"
PARAKEET = PRIVATE_OUT / "seg_parakeet_172945.txt"


def normalize_words(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return [w for w in text.split() if w]


def levenshtein(a: list[str], b: list[str]) -> int:
    """Word-level edit distance (insert/delete/substitute), O(len(a)*len(b))."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i]
        for j, wb in enumerate(b, 1):
            cost = 0 if wa == wb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def main() -> int:
    if not BF16.exists() or not PARAKEET.exists():
        print(json.dumps({"error": f"missing {BF16 if not BF16.exists() else PARAKEET}"}))
        return 1
    a = normalize_words(BF16.read_text())
    b = normalize_words(PARAKEET.read_text())
    sa, sb = set(a), set(b)
    inter = sa & sb
    union = sa | sb
    dist = levenshtein(a, b)
    max_len = max(len(a), len(b))
    metrics = {
        "bf16_nemotron_words": len(a),
        "bf16_nemotron_unique": len(sa),
        "parakeet_words": len(b),
        "parakeet_unique": len(sb),
        "common_unique_words": len(inter),
        "only_in_bf16": len(sa - sb),
        "only_in_parakeet": len(sb - sa),
        "jaccard_unique": round(len(inter) / len(union), 4) if union else 0.0,
        "word_edit_distance": dist,
        "max_len": max_len,
        "word_similarity": round(1 - dist / max_len, 4) if max_len else 0.0,
        "note": "NOT a ground-truth accuracy metric; both are model outputs on the same 20s clip",
    }
    out = EVIDENCE / "compare_bf16_parakeet.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
