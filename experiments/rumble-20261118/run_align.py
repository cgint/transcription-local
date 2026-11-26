"""Word timestamps for Rumble's decoder text via mlx-audio Qwen3-ForcedAligner (per 30 s chunk of a persisted run). Private output.

  uv run python run_align.py <asr-run-tag> [aligner repo]   -> transcripts/test-ot-rumble-align-<tag>.json
Offsets vs Parakeet v3 word starts: see score_align.py (there is no ground truth for timings).
"""
import json, sys, time
import mlx.core as mx
import audio, score as sc
from rumble import peak_rss_gib, SR
from mlx_audio.stt import load

tag = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "mlx-community/Qwen3-ForcedAligner-0.6B-8bit"
run = json.load(open(sc.T / f"test-ot-rumble-{tag}.json"))
t = time.time(); m = load(repo); load_s = time.time() - t
wav_path = sc.ROOT / "transcripts/mlx4-slices/full-16k.wav"
out, t_all, audio_s = [], time.time(), 0.0
for ch in run["chunks"]:
    seg = audio.read_slice(wav_path, ch["t0"], ch["t1"] - ch["t0"])
    audio_s += len(seg) / SR
    if not ch["text"].strip():
        continue
    r = m.generate(mx.array(seg), text=ch["text"], language="German")
    out.append({"t0": ch["t0"], "words": [{"w": it.text, "s": round(ch["t0"] + it.start_time, 3), "e": round(ch["t0"] + it.end_time, 3)} for it in r]})
total = time.time() - t_all
meta = {"asr_tag": tag, "aligner": repo, "load_s": round(load_s, 2), "align_s": round(total, 1), "audio_s": round(audio_s, 1),
        "rtf": round(total / audio_s, 4), "peak_rss_gib": round(peak_rss_gib(), 2)}
(sc.T / f"test-ot-rumble-align-{tag}.json").write_text(json.dumps({"meta": meta, "chunks": out}, ensure_ascii=False, indent=1))
print(json.dumps(meta))
