"""Scoring helpers: same method as earlier baselines (gemini_span + combine.wer_counts). Private text never printed."""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/live-20261116"), str(ROOT / "experiments/combine-20261116"),
                str(ROOT / "experiments/combine-20261116/spkref")]
import combine as c            # noqa: E402
import gemini_span as gs       # noqa: E402
import speaker_score as ss     # noqa: E402

T = ROOT / "transcripts"


def v3_words():
    return ss.words_from_tokens(json.load(open(gs.V3_TOKENS))["tokens"])   # [(word, start, end)]


def v3_window(t0, t1, drop=c.FILLERS):
    toks = []
    for w, s, e in v3_words():
        if t0 <= s < t1:
            toks += c.norm_word(w, drop)
    return toks


def wer(hyp_tokens, ref_tokens):
    s, d, i, n = c.wer_counts(hyp_tokens, ref_tokens)
    return {"wer": round((s + d + i) / n, 4), "S": s, "D": d, "I": i, "n_ref": n}
