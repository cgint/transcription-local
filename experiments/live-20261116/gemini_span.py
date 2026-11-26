"""Gemini reference text for a time window of the meeting recording (private data stays in transcripts/).

Method as in earlier baselines (experiments/vps-bench-20261117/score_vps.py): the full-file Parakeet v3 token
timeline is aligned (word-level Levenshtein) to the Gemini text; the reference span is the Gemini words aligned
to v3 words that start inside [t0, t1). The Gemini text has no timestamps of its own.
"""
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/combine-20261116"), str(ROOT / "experiments/combine-20261116/spkref")]
import combine as c  # noqa: E402
import speaker_score as ss  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

GEMINI_REF = pathlib.Path(os.environ.get(
    "GEMINI_REF", "transcripts/gemini-reference.md"))
V3_TOKENS = ROOT / "transcripts/test-ot-combine-spkref-parakeetv3-tokens.json"


def span(t0, t1):
    """Normalised Gemini tokens for the window [t0, t1) of the recording."""
    v3 = ss.words_from_tokens(json.load(open(V3_TOKENS))["tokens"])
    g = c.norm_tokens(c.strip_meta(GEMINI_REF.read_text(encoding="utf-8")))
    idx = [i for i, (w, s, e) in enumerate(v3) if t0 <= s < t1]
    jmap = {}
    for op in Levenshtein.opcodes([w for w, _, _ in v3], g):
        if op.tag in ("equal", "replace"):
            for k in range(op.src_end - op.src_start):
                jmap[op.src_start + k] = op.dest_start + k
    j0 = jmap[min(k for k in jmap if k >= idx[0])]
    j1 = jmap[max(k for k in jmap if k <= idx[-1])]
    return g[j0:j1 + 1]


def norm(text):
    return c.norm_tokens(text)


def wer_counts(hyp, ref):
    return c.wer_counts(hyp, ref)


if __name__ == "__main__":
    for name, a, b in (("M", 5100, 5280), ("D", 630, 720)):
        s = span(a, b)
        out = ROOT / f"transcripts/test-ot-llm-ref-{name}.txt"
        out.write_text(" ".join(s) + "\n", encoding="utf-8")
        print(name, len(s), "ref words ->", out.name)
