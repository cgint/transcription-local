import collections, run_b1 as r, combine as c
from rapidfuzz.distance import Levenshtein
ref = c.norm_tokens(c.strip_meta(r.R_PATH.read_text(encoding="utf-8")))
a_tok,_ = c.parse_tagged(r.A_PATH.read_text(encoding="utf-8"))
p_tok = [t for _,ts in c.surface_tokens(r.P_PATH.read_text(encoding="utf-8")) for t in ts]
for name,h in (("A",a_tok),("B",p_tok)):
    ins=[op.src_pos for op in Levenshtein.editops(h,ref) if op.tag=="delete"]
    dup=sum(1 for i in ins if (i>0 and h[i-1]==h[i]) or (i+1<len(h) and h[i+1]==h[i]))
    # repeated bigram right before
    rep2=sum(1 for i in ins if i>=2 and h[i-2:i]==h[i:i+2])
    cnt=collections.Counter(h[i] for i in ins)
    top=sum(n for _,n in cnt.most_common(20))
    print(name,"insertions",len(ins),"adjacent-dup",dup,"bigram-repeat",rep2,"top20 types share",round(top/len(ins),2), "types",[w for w,_ in cnt.most_common(12)])
    # contiguous insertion runs length dist
    runs=[];prev=None;L=0
    for i in ins:
        if prev is not None and i==prev+1: L+=1
        else:
            if L: runs.append(L)
            L=1
        prev=i
    runs.append(L)
    print("  runs:",len(runs),"len>=5:",sum(1 for x in runs if x>=5),"words in len>=5:",sum(x for x in runs if x>=5))
# A long-insertion runs vs leaf boundaries
a_tok,a_lab = c.parse_tagged(r.A_PATH.read_text(encoding="utf-8"))
bounds=[i for i in range(1,len(a_lab)) if c.leaf_of(a_lab[i])!=c.leaf_of(a_lab[i-1])]
ins=[op.src_pos for op in Levenshtein.editops(a_tok,ref) if op.tag=="delete"]
runs=[];s=None;prev=None
for i in ins:
    if prev is not None and i==prev+1: prev=i; continue
    if s is not None: runs.append((s,prev))
    s=prev=i
runs.append((s,prev))
long=[(s,e) for s,e in runs if e-s+1>=5]
near=[x for x in long if any(b-15<=x[0]<=b+15 or b-15<=x[1]<=b+15 for b in bounds)]
print("A long runs",len(long),"near leaf boundary(±15 tok)",len(near),"words",sum(e-s+1 for s,e in near))
leafw=collections.Counter(c.leaf_of(a_lab[s]) for s,e in long for _ in range(e-s+1))
print("long-run words per leaf (top5):",[(k.split('-meeting-')[-1],v) for k,v in leafw.most_common(5)])
