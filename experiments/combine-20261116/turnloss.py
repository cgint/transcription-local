import collections, pathlib, run_b1 as r, combine as c
a_tok, a_lab = c.parse_tagged(r.A_PATH.read_text(encoding="utf-8"))
surface = c.surface_tokens(r.P_PATH.read_text(encoding="utf-8"))
p_tok = [t for _, ts in surface for t in ts]
from rapidfuzz.distance import Levenshtein
amap = {}  # a index -> p index for equal/replace
for op in Levenshtein.opcodes(a_tok, p_tok):
    if op.tag in ("equal","replace"):
        for k in range(op.src_end-op.src_start): amap[op.src_start+k]=(op.dest_start+k, op.tag)
# A runs
runs=[]; s=0
for i in range(1,len(a_lab)+1):
    if i==len(a_lab) or a_lab[i]!=a_lab[s]: runs.append((s,i)); s=i
b_lab,_=c.transfer(a_tok,a_lab,p_tok)
lost=collections.Counter(); kept=collections.Counter(); lostw=0; lost_equal_none=0
for s,e in runs:
    L=e-s; b="1-2" if L<=2 else "3-5" if L<=5 else "6-15" if L<=15 else "16+"
    # survives if some p word carries this label
    hits=[amap[i][0] for i in range(s,e) if i in amap and b_lab[amap[i][0]]==a_lab[s]]
    eq=[i for i in range(s,e) if i in amap and amap[i][1]=="equal"]
    if hits: kept[b]+=1
    else:
        lost[b]+=1; lostw+=L
        if not eq: lost_equal_none+=1
print("A runs",len(runs)); print("kept",dict(kept)); print("lost",dict(lost)); print("lost words",lostw, "lost runs w/o any exact-matching word",lost_equal_none)
