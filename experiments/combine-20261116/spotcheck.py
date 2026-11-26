"""Build a private listening sheet (gitignored) for speaker correctness."""
import random, re
import combine as c, run_b1 as r
from rapidfuzz.distance import Levenshtein

OUT = r.ROOT / "transcripts/test-ot-combine-spotcheck.md"
a_text = r.A_PATH.read_text(encoding="utf-8")
hdr = [(float(m.group(1)), float(m.group(2))) for m in re.finditer(r"^## \[([\d.]+)–([\d.]+) s\]", a_text, re.M)]
a_tok, a_lab = c.parse_tagged(a_text)
# A raw words with labels for display (surface form)
body = c.strip_meta(a_text)
leaves = []
for l in a_lab:
    if not leaves or leaves[-1] != c.leaf_of(l): leaves.append(c.leaf_of(l))
assert len(leaves) == len(hdr), (len(leaves), len(hdr))
span = {lf: [i for i, l in enumerate(a_lab) if c.leaf_of(l) == lf] for lf in leaves}
def t_est(i):
    lf = c.leaf_of(a_lab[i]); idx = span[lf]; s, e = hdr[leaves.index(lf)]
    return s + (i - idx[0]) / max(1, len(idx)) * (e - s)
def mmss(t): return f"{int(t//60):02d}:{int(t%60):02d}"
runs = []; s = 0
for i in range(1, len(a_lab) + 1):
    if i == len(a_lab) or a_lab[i] != a_lab[s]: runs.append((s, i)); s = i
rnd = random.Random(20261116)
changes = [k for k in range(1, len(runs)) if c.leaf_of(a_lab[runs[k][0]]) == c.leaf_of(a_lab[runs[k-1][0]]) and runs[k][1]-runs[k][0] >= 6 and runs[k-1][1]-runs[k-1][0] >= 6]
pick = sorted(rnd.sample(changes, 6))
surface = c.surface_tokens(r.P_PATH.read_text(encoding="utf-8"))
p_tok = [t for _, ts in surface for t in ts]
b_lab, _ = c.transfer(a_tok, a_lab, p_tok)
lines = ["# Speaker spot-check (private) — combine experiment 2026-11-16", "",
         "Times are ESTIMATES (±20 s; no word timestamps). Listen ~30 s around each time.",
         "Speakers: write a name per tag. Answer Y/N per item.", "",
         "## Part 1 — speaker changes (6 random, both turns ≥6 words)", ""]
for n, k in enumerate(pick, 1):
    (s0, e0), (s1, e1) = runs[k-1], runs[k]
    prev = " ".join(a_tok[max(s0, e0-12):e0]); nxt = " ".join(a_tok[s1:s1+12])
    lines += [f"{n}. ~{mmss(t_est(s1))} — `{a_lab[s0].split(':')[-1]}` → `{a_lab[s1].split(':')[-1]}`",
              f"   - before: …{prev}", f"   - after: {nxt}…",
              "   - Speaker change real? Y/N · who before / after: ____ / ____", ""]
# Part 2: A extra stretch 75-80 min (long insertions vs Gemini)
ref = c.norm_tokens(c.strip_meta(r.R_PATH.read_text(encoding="utf-8")))
ins = [op.src_pos for op in Levenshtein.editops(a_tok, ref) if op.tag == "delete"]
rs = []; st = pv = None
for i in ins:
    if pv is not None and i == pv + 1: pv = i; continue
    if st is not None: rs.append((st, pv))
    st = pv = i
rs.append((st, pv))
longest = sorted([x for x in rs if x[1]-x[0] >= 4], key=lambda x: -(x[1]-x[0]))[:3]
lines += ["## Part 2 — longest word runs that only the 30B MLX output has (absent in Gemini)", ""]
for n, (s, e) in enumerate(sorted(longest), 7):
    lines += [f"{n}. ~{mmss(t_est(s))} — {e-s+1} words: {' '.join(a_tok[s:min(e+1, s+25)])}…",
              "   - Really spoken? Y/N", ""]
lines += ["## Part 3 — overall", "", "10. In parts 1–2, how many speakers were in the meeting? ____ · Tag reliability gut feel (1–5): ____", ""]
OUT.write_text("\n".join(lines), encoding="utf-8")
print("items", 6 + len(longest), "->", OUT.relative_to(r.ROOT))
print("times:", [mmss(t_est(runs[k][0])) for k in pick], [mmss(t_est(s)) for s, _ in sorted(longest)])
