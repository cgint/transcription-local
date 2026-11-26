"""Concrete Rumble-vs-Parakeet v3 differences on the full meeting (private text -> transcripts/test-ot-rumble-examples.md only).

Window = 6 consecutive reference words; 'rumble better' = Rumble has all 6 right and v3 >=2 wrong (and vice versa); 'both wrong' = both >=2 wrong.
  uv run python examples.py <run-tag> [v3|ultra] [out.md]   (baseline: real Parakeet v3 timeline, or the Parakeet Ultra Hex transcript)
"""
import random, sys
from rapidfuzz.distance import Levenshtein
import score_runs as sr
sc, c = sr.sc, sr.c
tag = sys.argv[1]
ref = c.norm_tokens(c.strip_meta(sc.gs.GEMINI_REF.read_text(encoding="utf-8")))
BASE = sys.argv[2] if len(sys.argv) > 2 else "v3"
v3 = sc.v3_window(0, 1e9) if BASE == "v3" else c.norm_tokens(c.strip_meta(sr.P_PATH.read_text(encoding="utf-8")))   # variable name 'v3' = the chosen baseline
rum = sr.toks(sr.load(tag))


def align(hyp):
    """per ref index: (ok, hyp index or None)."""
    ok, pos = [False] * len(ref), [None] * len(ref)
    for op in Levenshtein.opcodes(hyp, ref):
        if op.tag in ("equal", "replace"):
            for k in range(op.dest_end - op.dest_start):
                pos[op.dest_start + k] = op.src_start + k
                ok[op.dest_start + k] = op.tag == "equal"
    return ok, pos


def span_text(hyp, pos, j0, j1):
    ps = [p for p in pos[j0:j1] if p is not None]
    return " ".join(hyp[min(ps):max(ps) + 1]) if ps else "(nothing)"


okv, pv = align(v3)
okr, pr = align(rum)
W = 6
cand = {"rumble better": [], f"{BASE} better": [], "both wrong (different)": []}
for j in range(0, len(ref) - W, 3):
    ev = W - sum(okv[j:j + W]); er = W - sum(okr[j:j + W])
    if er == 0 and ev >= 2: cand["rumble better"].append(j)
    elif ev == 0 and er >= 2: cand[f"{BASE} better"].append(j)
    elif ev >= 2 and er >= 2 and span_text(v3, pv, j, j + W) != span_text(rum, pr, j, j + W): cand["both wrong (different)"].append(j)
rnd = random.Random(20261118)
out = [f"# Rumble vs Parakeet {BASE} examples (PRIVATE: contains meeting text; never commit)\n",
       f"run: {tag}; normalised tokens; windows of {W} reference words; {len(ref)} ref words\n",
       "counts: " + ", ".join(f"{k}: {len(v)} windows" for k, v in cand.items()) + "\n"]
for k, js in cand.items():
    out.append(f"\n## {k}\n")
    for j in sorted(rnd.sample(js, min(8, len(js)))):
        out.append(f"- ref idx {j}\n  - ref:    {' '.join(ref[j:j + W])}\n  - {BASE}:     {span_text(v3, pv, j, j + W)}\n  - rumble: {span_text(rum, pr, j, j + W)}\n")
path = sc.T / (sys.argv[3] if len(sys.argv) > 3 else f"test-ot-rumble-examples-{BASE}.md")
path.write_text("\n".join(out), encoding="utf-8")
print("counts", {k: len(v) for k, v in cand.items()}, "->", path.name)
