"""Independent diarization (pyannote-seg-3.0 + WeSpeaker ResNet34, clustering) via sherpa-onnx."""
import json, sys, time, wave
import numpy as np
import sherpa_onnx as so

wav, out, mode = sys.argv[1], sys.argv[2], sys.argv[3]  # mode: "n3" or "auto"
cfg = so.OfflineSpeakerDiarizationConfig(
    segmentation=so.OfflineSpeakerSegmentationModelConfig(
        pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
            model="models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"), num_threads=8),
    embedding=so.SpeakerEmbeddingExtractorConfig(model="models/emb.onnx", num_threads=8),
    clustering=so.FastClusteringConfig(num_clusters=3 if mode == "n3" else -1, threshold=0.5),
    min_duration_on=0.3, min_duration_off=0.5)
assert cfg.validate()
sd = so.OfflineSpeakerDiarization(cfg)
with wave.open(wav) as w:
    assert w.getframerate() == sd.sample_rate and w.getnchannels() == 1
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
t0 = time.time()
segs = sd.process(a).sort_by_start_time()
res = [{"s": s.start, "e": s.end, "spk": s.speaker} for s in segs]
json.dump({"segments": res, "secs": round(time.time() - t0, 1), "mode": mode}, open(out, "w"))
spk = {}
for r in res: spk[r["spk"]] = spk.get(r["spk"], 0) + r["e"] - r["s"]
print(mode, "segments", len(res), "speakers", {k: round(v) for k, v in sorted(spk.items())}, "secs", round(time.time() - t0, 1))
