"""Combine experiment: transfer 30B speaker tags onto Parakeet words; score outcome.

Spec: docs/combine-experiment.md. No transcript text is printed.
"""
import random
import re

from rapidfuzz.distance import Levenshtein

FILLERS = {"äh", "ähm", "ähh", "öh", "öhm", "hm", "hmm", "mhm", "mh", "uh", "um", "uhm"}
TAG = re.compile(r"<spk:([^>]*)>")
WORD = re.compile(r"[^\w]+")


def norm_word(w, drop=FILLERS):
    return [t for t in WORD.sub(" ", w.casefold()).split() if t not in drop]


def norm_tokens(text, drop=FILLERS):
    return [t for w in text.split() for t in norm_word(w, drop)]


def strip_meta(text):
    """Drop markdown headings, metadata bullets and part separators."""
    keep = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#") or s.startswith("- ") or re.fullmatch(r"--- part \d+ ---|-{3,}", s):
            continue
        keep.append(line)
    return "\n".join(keep)


def parse_tagged(text, drop=FILLERS):
    """Return (tokens, labels); label = tag content, e.g. 'leaf:0'."""
    toks, labs, cur = [], [], "?"
    body = strip_meta(text)
    stray = [ln for ln in body.splitlines() if ln.strip() and not ln.lstrip().startswith("<spk:")]
    assert not stray, f"{len(stray)} untagged body lines"
    parts = TAG.split(body)
    # parts alternates: text, tag, text, tag, ...
    for k, part in enumerate(parts):
        if k % 2 == 1:
            cur = part
            continue
        for t in norm_tokens(part, drop):
            toks.append(t)
            labs.append(cur)
    return toks, labs


def surface_tokens(text):
    """Surface words of an untagged transcript plus their normalized tokens."""
    words = strip_meta(text).split()
    return [(w, norm_word(w)) for w in words]


def transfer(src, src_labels, tgt):
    """Label each tgt token from an optimal word-level Levenshtein alignment.

    Aligned (equal/substituted) tgt tokens take the src label ("direct");
    inserted tgt tokens take the previous direct label, else the next one.
    """
    out = [None] * len(tgt)
    direct = [False] * len(tgt)
    for op in Levenshtein.opcodes(src, tgt):
        if op.tag in ("equal", "replace"):
            for k in range(op.dest_end - op.dest_start):
                out[op.dest_start + k] = src_labels[op.src_start + k]
                direct[op.dest_start + k] = True
    prev = None
    for j in range(len(tgt)):
        if direct[j]:
            prev = out[j]
        elif prev is not None:
            out[j] = prev
    nxt = None
    for j in range(len(tgt) - 1, -1, -1):
        if out[j] is None:
            out[j] = nxt
        elif direct[j]:
            nxt = out[j]
    return out, direct


def wer_counts(hyp, ref):
    s = d = i = 0
    for op in Levenshtein.editops(hyp, ref):
        # editops transform hyp (src) into ref (dest)
        if op.tag == "replace":
            s += 1
        elif op.tag == "insert":   # ref word missing in hyp
            d += 1
        elif op.tag == "delete":   # extra hyp word
            i += 1
    return s, d, i, len(ref)


def block_errors(hyp, ref, nblocks=50):
    """Errors and ref-word counts per equal-size ref block: [(errors, nref)]."""
    size = max(1, -(-len(ref) // nblocks))
    nb = -(-len(ref) // size)
    err = [0] * nb
    nref = [0] * nb
    for j in range(len(ref)):
        nref[j // size] += 1
    for op in Levenshtein.editops(hyp, ref):
        j = min(op.dest_pos, len(ref) - 1)
        err[j // size] += 1
    return list(zip(err, nref))


def bootstrap_diff_ci(blocks_a, blocks_b, n=10000, seed=20261116):
    """95% CI of WER_a - WER_b, resampling paired ref blocks."""
    rnd = random.Random(seed)
    m = len(blocks_a)
    diffs = []
    for _ in range(n):
        idx = [rnd.randrange(m) for _ in range(m)]
        ea = sum(blocks_a[k][0] for k in idx)
        eb = sum(blocks_b[k][0] for k in idx)
        r = sum(blocks_a[k][1] for k in idx)
        diffs.append((ea - eb) / r)
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[min(n - 1, int(0.975 * n))]


def leaf_of(label):
    return label.rsplit(":", 1)[0]


def leaf_monotonic(labels, leaf_order):
    rank = {leaf: k for k, leaf in enumerate(leaf_order)}
    best = -1
    for lab in labels:
        r = rank[leaf_of(lab)]
        if r < best:
            return False
        best = r
    return True


def turns(labels):
    return sum(1 for a, b in zip(labels, labels[1:]) if a != b)


def render(surface, norm_labels):
    """Render surface words with a <spk:…> tag at each speaker change."""
    out, k, cur = [], 0, None
    for w, toks in surface:
        lab = norm_labels[k] if toks else (cur or norm_labels[min(k, len(norm_labels) - 1)])
        k += len(toks)
        if lab != cur:
            out.append(f"\n<spk:{lab}>")
            cur = lab
        out.append(w)
    return " ".join(out).strip() + "\n"
