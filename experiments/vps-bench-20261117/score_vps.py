import os
"""Score VPS outputs: WER vs Gemini span (85:00-88:00) and speaker agreement vs human-checked Mac labels."""
import json, pathlib, sys
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [f"{R}/experiments/combine-20261116", f"{R}/experiments/combine-20261116/spkref"]
import combine as c, run_b1 as r1, speaker_score as ss
from rapidfuzz.distance import Levenshtein
O = pathlib.Path(sys.argv[1]); T = pathlib.Path(R) / "transcripts"; t0, t1 = 5100.0, 5280.0

# --- Gemini span for the window, via the full-file Parakeet v3 alignment (same method as earlier baselines)
v3 = ss.words_from_tokens(json.load(open(T / "test-ot-combine-spkref-parakeetv3-tokens.json"))["tokens"])
g = c.norm_tokens(c.strip_meta(r1.R_PATH.read_text(encoding="utf-8")))
idx = [i for i, (w, s, e) in enumerate(v3) if t0 <= s < t1]
jmap = {}
for op in Levenshtein.opcodes([w for w, _, _ in v3], g):
    if op.tag in ("equal", "replace"):
        for k in range(op.src_end - op.src_start): jmap[op.src_start + k] = op.dest_start + k
j0 = jmap[min(k for k in jmap if k >= idx[0])]; j1 = jmap[max(k for k in jmap if k <= idx[-1])]
gspan = g[j0:j1 + 1]
def wer(toks):
    s, d, i, n = c.wer_counts(toks, gspan); return round((s + d + i) / n, 3), (s, d, i, n)
read = lambda p: c.norm_tokens(p.read_text(encoding="utf-8"))
res = {"gemini_span_words": len(gspan)}
for name, files in [("parakeet_v3_win10", sorted((O / "pk-win10").glob("*.txt"))),
                    ("parakeet_v3_win5", sorted((O / "pk-win5").glob("*.txt"))),
                    ("nemotron35_stream_160ms", sorted((O / "nemotron35-stream-de").glob("*.txt")))]:
    res[f"wer_{name}"] = wer([t for f in files for t in read(f)])
res["wer_baselines_mac"] = {"live_mlx": 0.329, "offline_v3_mlx": 0.354, "parakeet_ultra_hex": 0.299}

# --- speaker agreement, meeting: frames vs Mac offline Nemotron (human-checked 12/12)
def segs_txt(p, off=0.0):
    out = []
    for part in p.read_text().strip().split(";"):
        if part.strip():
            a, b, k = part.split(); out.append({"s": float(a) + off, "e": float(b) + off, "spk": int(k)})
    return out
ref = [g_ for g_ in json.load(open(T / "test-ot-combine-expC-nemodiar.json"))["segments"] if g_["e"] > t0 and g_["s"] < t1]
def frame_agree(hyp, ref, a, b, step=0.1):
    pairs, cov = [], 0
    t = a
    while t < b:
        rs = ss.assign_speaker(t, t + step, ref); hs = ss.assign_speaker(t, t + step, hyp)
        if rs is not None:
            cov += 1
            if hs is not None: pairs.append((hs, rs))
        t += step
    m = ss.best_mapping(pairs)
    return round(sum(1 for h, r in pairs if m.get(h) == r) / max(1, cov), 3)
for ch in (18, 36, 64):
    f = next((O / f"mtg-diar-c{ch}").glob("*.txt"))
    res[f"meeting_frame_agreement_vs_mac_offline_c{ch}"] = frame_agree(segs_txt(f, t0), ref, t0, t1)

# --- speaker agreement, two-person session: words vs the user-validated live labels
W = json.load(open(T / "live-sessions/live-20261116-175114.json"))["words"]
W = [w for w in W if w["spk"] is not None and w["spk"] >= 0]
for name in ("diar-c18", "diar-c36", "diar-c64", "diar-offline"):
    f = next((O / name).glob("*.txt")); hyp = segs_txt(f)
    pairs = [(ss.assign_speaker(w["s"], w["e"], hyp), w["spk"]) for w in W]
    known = [(h, r) for h, r in pairs if h is not None]; m = ss.best_mapping(known)
    res[f"twoperson_word_agreement_{name}"] = round(sum(1 for h, r in known if m.get(h) == r) / len(W), 3)
print(json.dumps(res, indent=1))

# --- Mac baselines re-scored on the SAME span
live = json.load(open(T / "test-ot-live-sim-5100.json"))["words"]
base = {"mac_live_sim": [t for w in live for t in c.norm_word(w["w"])],
        "mac_offline_v3": [v3[i][0] for i in idx]}
umap = {}
ultra = [t for _, ts in c.surface_tokens(r1.P_PATH.read_text(encoding="utf-8")) for t in ts]
for op in Levenshtein.opcodes(g, ultra):
    if op.tag in ("equal", "replace"):
        for k in range(op.src_end - op.src_start): umap[op.src_start + k] = op.dest_start + k
u0 = umap[min(k for k in umap if k >= j0)]; u1 = umap[max(k for k in umap if k <= j1)]
base["parakeet_ultra_hex"] = ultra[u0:u1 + 1]
print(json.dumps({k: wer(v)[0] for k, v in base.items()}))
