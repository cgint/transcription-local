"""Speaker outcome vs independent reference (Parakeet v3 word times + sherpa-onnx diarization)."""
import itertools
import re

from rapidfuzz.distance import Levenshtein

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import combine as c  # noqa: E402


def words_from_tokens(toks):
    """Join SentencePiece-like tokens (leading space = new word) into normalized words."""
    words, cur, s, e = [], "", None, None
    for tk in toks:
        if tk["t"].startswith(" ") and cur:
            words.append((cur, s, e)); cur = ""
        if not cur:
            s = tk["s"]
        cur += tk["t"].strip()
        e = tk["e"]
    if cur:
        words.append((cur, s, e))
    out = []
    for w, s, e in words:
        for t in c.norm_word(w):
            out.append((t, s, e))
    return out


def assign_speaker(s, e, segs):
    best, ov = None, 0.0
    for g in segs:
        o = min(e, g["e"]) - max(s, g["s"])
        if o > ov:
            best, ov = g["spk"], o
    return best


def best_mapping(pairs):
    """One-to-one hyp-label -> ref-speaker mapping maximizing matches (exhaustive)."""
    hl = sorted({h for h, _ in pairs}); rs = sorted({r for _, r in pairs})
    cnt = {}
    for h, r in pairs:
        cnt[(h, r)] = cnt.get((h, r), 0) + 1
    best, best_m = -1, {}
    k = min(len(hl), len(rs))
    for hs in itertools.combinations(hl, k):
        for perm in itertools.permutations(rs, k):
            sc = sum(cnt.get((h, r), 0) for h, r in zip(hs, perm))
            if sc > best:
                best, best_m = sc, dict(zip(hs, perm))
    return best_m


def per_ref_word(hyp_tok, hyp_lab, ref_tok, ref_spk):
    """For each ref word: is it exactly matched by hyp, and (if so) is the mapped speaker right?"""
    match = {}
    for op in Levenshtein.opcodes(hyp_tok, ref_tok):
        if op.tag == "equal":
            for k in range(op.src_end - op.src_start):
                match[op.dest_start + k] = op.src_start + k
    by_leaf = {}
    for j, i in match.items():
        if ref_spk[j] is not None:
            by_leaf.setdefault(c.leaf_of(hyp_lab[i]), []).append((hyp_lab[i], ref_spk[j]))
    maps = {leaf: best_mapping(p) for leaf, p in by_leaf.items()}
    out = []
    for j in range(len(ref_tok)):
        i = match.get(j)
        ok = i is not None
        spk_ok = None
        if ok and ref_spk[j] is not None:
            spk_ok = maps[c.leaf_of(hyp_lab[i])].get(hyp_lab[i]) == ref_spk[j]
        out.append({"word_ok": ok, "spk_ok": spk_ok, "has_spk": ref_spk[j] is not None})
    return out
