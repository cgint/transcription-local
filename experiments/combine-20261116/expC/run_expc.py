"""Run experiment C (global speakers on Parakeet Ultra words). Prints stats only."""
import collections, json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "spkref"))
import combine as c, expc, run_b1 as r1, speaker_score as ss  # noqa: E402

T = r1.ROOT / "transcripts"
surface = c.surface_tokens(r1.P_PATH.read_text(encoding="utf-8"))
p_tok = [t for _, ts in surface for t in ts]
v3 = ss.words_from_tokens(json.load(open(T / "test-ot-combine-spkref-parakeetv3-tokens.json"))["tokens"])
times, direct = expc.transfer_times(v3, p_tok)
a_tok, a_lab = c.parse_tagged(r1.A_PATH.read_text(encoding="utf-8"))
b1_lab, _ = c.transfer(a_tok, a_lab, p_tok)

diar = {"C-sherpa": T / "test-ot-combine-spkref-sherpa-n3.json", "C-nemo": T / "test-ot-combine-expC-nemodiar.json"}
labs, res = {}, {"words": len(p_tok), "time_direct": round(sum(direct) / len(direct), 4)}
for k, f in diar.items():
    if not f.exists():
        res[k] = "missing"; continue
    d = json.load(open(f))
    labs[k], unassigned = expc.speakers(times, d["segments"])
    cnt = collections.Counter(labs[k])
    res[k] = {"unassigned_filled": unassigned, "diar_secs": d.get("secs"), "peak_rss_gib": d.get("peak_rss_gib"),
              "speakers": len(cnt), "main_speakers_ge5pct": sum(1 for v in cnt.values() if v / len(p_tok) >= 0.05),
              "word_shares": sorted((round(v / len(p_tok), 3) for v in cnt.values()), reverse=True)[:6],
              "turns": c.turns(labs[k])}
    # agreement with B1 (chunk-local): best mapping per B1 leaf
    by_leaf = collections.defaultdict(list)
    for bl, x in zip(b1_lab, labs[k]):
        by_leaf[c.leaf_of(bl)].append((bl, x))
    ok = sum(sum(1 for bl, x in p if m.get(bl) == x) for p in by_leaf.values() for m in [ss.best_mapping(p)])
    res[k]["agree_with_B1_per_chunk"] = round(ok / len(p_tok), 4)
    names = {spk: f"S{n + 1}" for n, (spk, _) in enumerate(cnt.most_common())}
    (T / f"test-ot-combine-expC-{k[2:]}.md").write_text(
        f"# Experiment C — Parakeet Ultra words + global speakers ({k})\n\n- experiment: docs/combine-experiment.md\n\n"
        + c.render(surface, [names[x] for x in labs[k]]), encoding="utf-8")
if len(labs) == 2:
    res["cross_family_agreement_global"] = round(expc.global_agreement(labs["C-sherpa"], labs["C-nemo"]), 4)
(HERE / "results-expc.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
