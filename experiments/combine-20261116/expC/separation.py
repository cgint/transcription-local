"""Acoustic check of a diarizer's partition: WeSpeaker embeddings per segment, cosine within vs between speakers."""
import json, random, sys, wave
import numpy as np
import sherpa_onnx as so

wav, diar_json, model = sys.argv[1], sys.argv[2], sys.argv[3]
ext = so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=model, num_threads=8))
with wave.open(wav) as w:
    sr = w.getframerate(); a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
segs = [g for g in json.load(open(diar_json))["segments"] if g["e"] - g["s"] >= 2.0]
rnd = random.Random(20261116)
by = {}
for g in segs: by.setdefault(g["spk"], []).append(g)
emb = {}
for spk, gs in by.items():
    if len(gs) < 5: continue
    vs = []
    for g in rnd.sample(gs, min(60, len(gs))):
        st = ext.create_stream(); st.accept_waveform(sr, a[int(g["s"] * sr):int(min(g["e"], g["s"] + 6) * sr)]); st.input_finished()
        v = np.array(ext.compute(st)); vs.append(v / np.linalg.norm(v))
    emb[spk] = np.stack(vs)
cent = {k: v.mean(0) / np.linalg.norm(v.mean(0)) for k, v in emb.items()}
out = {"speakers": {}, "centroid_cos": {}}
for k, v in emb.items():
    own = float(np.mean([(v[i] @ ((v.sum(0) - v[i]) / np.linalg.norm(v.sum(0) - v[i]))) for i in range(len(v))]))
    other = {str(j): round(float(np.mean(v @ cent[j])), 3) for j in cent if j != k}
    nearest_ok = float(np.mean([max(cent, key=lambda j: v[i] @ cent[j]) == k for i in range(len(v))]))
    out["speakers"][str(k)] = {"n": len(v), "within_cos": round(own, 3), "to_other_centroids": other, "nearest_centroid_is_own": round(nearest_ok, 3)}
ks = sorted(cent)
for i in ks:
    for j in ks:
        if i < j: out["centroid_cos"][f"{i}-{j}"] = round(float(cent[i] @ cent[j]), 3)
print(json.dumps(out))
