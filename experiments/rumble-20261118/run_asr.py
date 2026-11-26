"""Run Rumble-2-Flash on a slice of the meeting, chunked, and persist per-chunk hypotheses (private -> transcripts/test-ot-rumble-<tag>.json).

  uv run python run_asr.py --backend mlx --tag M-de-30 --start 5100 --end 5280 --chunk 30 --language German
  options: --chunk 0 = single pass; --language auto|German; --filler; --nodigits; --noverbatim; --dtype for torch
"""
import argparse, json, pathlib, time
import numpy as np
import audio
from rumble import MlxRumble, TorchRumble, split_chunks, peak_rss_gib, SR

ROOT = pathlib.Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["mlx", "torch"], default="mlx")
ap.add_argument("--model", default=None)
ap.add_argument("--wav", default=str(ROOT / "transcripts/mlx4-slices/full-16k.wav"))
ap.add_argument("--tag", required=True)
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--end", type=float, default=None)
ap.add_argument("--chunk", type=float, default=30.0)
ap.add_argument("--language", default="auto")
ap.add_argument("--filler", action="store_true")
ap.add_argument("--nodigits", action="store_true")
ap.add_argument("--noverbatim", action="store_true")
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--device", default="mps")
ap.add_argument("--limit", type=int, default=0, help="only first N chunks (smoke test)")
a = ap.parse_args()

end = a.end if a.end is not None else audio.duration(a.wav)
wav = audio.read_slice(a.wav, a.start, end - a.start)
spans = split_chunks(wav, a.chunk) if a.chunk > 0 else [(0.0, len(wav) / SR)]
if a.limit:
    spans = spans[:a.limit]
lang = None if a.language == "auto" else a.language
opts = dict(filler=a.filler, digits=not a.nodigits, verbatim=not a.noverbatim)
if a.backend == "mlx":
    r = MlxRumble(a.model or str(ROOT / "models/rumble-2-flash-mlx"))
else:
    r = TorchRumble(a.model or str(ROOT / "models/rumble-2-flash"), device=a.device, dtype=a.dtype)
rss_after_load = peak_rss_gib()
chunks, t_all = [], time.time()
for i, (t0, t1) in enumerate(spans):
    seg = wav[int(t0 * SR):int(t1 * SR)]
    t = time.time()
    dl, text, ntok = r.transcribe(seg, language=lang, max_tokens=a.max_tokens, **opts)
    chunks.append({"t0": round(a.start + t0, 2), "t1": round(a.start + t1, 2), "lang": dl, "text": text, "tokens": ntok,
                   "secs": round(time.time() - t, 2), "hit_max": ntok is not None and ntok >= a.max_tokens})
    if i % 10 == 0:
        print(f"[{i + 1}/{len(spans)}] {t1:.0f}s {time.time() - t_all:.0f}s elapsed", flush=True)
total = time.time() - t_all
audio_s = spans[-1][1] - spans[0][0]
meta = {"tag": a.tag, "backend": r.name, "start": a.start, "end": end, "chunk_s": a.chunk, "language": a.language, "opts": opts,
        "dtype": a.dtype if a.backend == "torch" else "bf16 (file)", "load_s": round(r.load_s, 2), "decode_s": round(total, 1),
        "audio_s": round(audio_s, 1), "rtf": round(total / audio_s, 4), "peak_rss_gib": round(peak_rss_gib(), 2),
        "rss_after_load_gib": round(rss_after_load, 2), "n_chunks": len(chunks), "n_hit_max": sum(c["hit_max"] for c in chunks),
        "heavy_gpu_jobs_running": None}
(ROOT / "transcripts" / f"test-ot-rumble-{a.tag}.json").write_text(json.dumps({"meta": meta, "chunks": chunks}, ensure_ascii=False, indent=1))
print(json.dumps(meta))
