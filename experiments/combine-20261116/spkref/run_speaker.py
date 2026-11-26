"""Score speaker outcome of A (MLX alone) and B1/B3 (Parakeet + MLX tags) vs R_spk. Stats only."""
import json, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import combine as c, run_b1 as r1, speaker_score as ss  # noqa: E402

T = r1.ROOT / "transcripts"
mode = sys.argv[1] if len(sys.argv) > 1 else "n3"
toks = json.load(open(T / "test-ot-combine-spkref-parakeetv3-tokens.json"))["tokens"]
segs = json.load(open(T / ("test-ot-combine-expC-nemodiar.json" if mode == "nemo" else f"test-ot-combine-spkref-sherpa-{mode}.json")))["segments"]
words = ss.words_from_tokens(toks)
ref_tok = [w for w, _, _ in words]
ref_spk = [ss.assign_speaker(s, e, segs) for _, s, e in words]

a_tok, a_lab = c.parse_tagged(r1.A_PATH.read_text(encoding="utf-8"))
surface = c.surface_tokens(r1.P_PATH.read_text(encoding="utf-8"))
p_tok = [t for _, ts in surface for t in ts]
b1_lab, _ = c.transfer(a_tok, a_lab, p_tok)
systems = {"A": (a_tok, a_lab), "B1": (p_tok, b1_lab)}
b3 = T / "test-ot-combine-b3-parakeet-mlx4tags-llm-sent.md"
if b3.exists():
    systems["B3"] = c.parse_tagged(b3.read_text(encoding="utf-8"))
per = {k: ss.per_ref_word(h, l, ref_tok, ref_spk) for k, (h, l) in systems.items()}

N = len(ref_tok); size = -(-N // 50)
def blocks(f):
    out = [[0, 0] for _ in range(-(-N // size))]
    for j in range(N):
        v = f(j)
        if v is not None:
            out[j // size][0] += v; out[j // size][1] += 1
    return out
def ci(bx, by, n=10000, seed=20261116):
    rnd = random.Random(seed); m = len(bx); d = []
    for _ in range(n):
        idx = [rnd.randrange(m) for _ in range(m)]
        nx = sum(bx[k][1] for k in idx); ny = sum(by[k][1] for k in idx)
        d.append(sum(bx[k][0] for k in idx) / nx - sum(by[k][0] for k in idx) / ny)
    d.sort(); return [round(d[int(.025 * n)], 4), round(d[min(n - 1, int(.975 * n))], 4)]

res = {"mode": mode, "ref_words": N, "ref_words_with_speaker": sum(x is not None for x in ref_spk),
       "ref_speakers": len({x for x in ref_spk if x is not None})}
common = [j for j in range(N) if all(per[k][j]["spk_ok"] is not None for k in per)]
res["common_words"] = len(common)
cs = set(common)
for k in per:
    pk = per[k]
    res[k] = {
        "word_match": round(sum(p["word_ok"] for p in pk) / N, 4),
        "spk_acc_own": round(sum(1 for p in pk if p["spk_ok"]) / max(1, sum(p["spk_ok"] is not None for p in pk)), 4),
        "spk_acc_common": round(sum(1 for j in common if pk[j]["spk_ok"]) / len(common), 4),
        "outcome_word_and_spk": round(sum(1 for p in pk if p["spk_ok"]) / res["ref_words_with_speaker"], 4),
    }
for k in [x for x in per if x != "A"]:
    res[f"ci_spk_common_{k}_minus_A"] = ci(blocks(lambda j, k=k: (1 if per[k][j]["spk_ok"] else 0) if j in cs else None),
                                          blocks(lambda j: (1 if per["A"][j]["spk_ok"] else 0) if j in cs else None))
    res[f"ci_outcome_{k}_minus_A"] = ci(blocks(lambda j, k=k: (1 if per[k][j]["spk_ok"] else 0) if ref_spk[j] is not None else None),
                                       blocks(lambda j: (1 if per["A"][j]["spk_ok"] else 0) if ref_spk[j] is not None else None))
# Non-tautological transfer test: words matched by B but not by A (labels come only from transfer)
for k in [x for x in per if x != "A"]:
    only_b = [j for j in range(N) if per[k][j]["spk_ok"] is not None and not per["A"][j]["word_ok"]]
    only_a = [j for j in range(N) if per["A"][j]["spk_ok"] is not None and not per[k][j]["word_ok"]]
    res[k]["spk_acc_only_this"] = round(sum(1 for j in only_b if per[k][j]["spk_ok"]) / max(1, len(only_b)), 4)
    res[k]["n_only_this"] = len(only_b)
    res[k]["A_spk_acc_only_A_vs_this"] = round(sum(1 for j in only_a if per["A"][j]["spk_ok"]) / max(1, len(only_a)), 4)
    res[k]["n_only_A_vs_this"] = len(only_a)
pathlib.Path(__file__).with_name(f"results-speaker-{mode}.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
