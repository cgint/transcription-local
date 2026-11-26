"""CTC-head greedy transcript + word timings (13 frames/s) for Rumble-2-Flash, chunked like run_asr.py. Private output.

ctc_head.py is Reson8's file in models/rumble-2-flash/ (read before use; loaded from that path, not vendored here).
  uv run python run_ctc.py --tag M-c30 --start 5100 --end 5280 --chunk 30 [--device mps|cpu]
"""
import argparse, importlib.util, json, pathlib, time
import numpy as np, torch
import audio
from rumble import split_chunks, peak_rss_gib, SR

ROOT = pathlib.Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--end", type=float, default=None)
ap.add_argument("--chunk", type=float, default=30.0)
ap.add_argument("--device", default="mps")
ap.add_argument("--wav", default=str(ROOT / "transcripts/mlx4-slices/full-16k.wav"))
a = ap.parse_args()
M = ROOT / "models/rumble-2-flash"
spec = importlib.util.spec_from_file_location("ctc_head", M / "ctc_head.py")
ch = importlib.util.module_from_spec(spec); spec.loader.exec_module(ch)
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

t = time.time()
proc = AutoProcessor.from_pretrained(str(M))
model = Qwen3ASRForConditionalGeneration.from_pretrained(str(M), dtype=torch.bfloat16).to(a.device).eval()
ctc = ch.RumbleCTC.from_pretrained(str(M), model, proc)
load_s = time.time() - t
end = a.end if a.end is not None else audio.duration(a.wav)
wav = audio.read_slice(a.wav, a.start, end - a.start)
spans = split_chunks(wav, a.chunk) if a.chunk > 0 else [(0.0, len(wav) / SR)]
FPS = 13.0
tok = proc.tokenizer
chunks, t_all = [], time.time()
for i, (t0, t1) in enumerate(spans):
    seg = wav[int(t0 * SR):int(t1 * SR)]
    t = time.time()
    with torch.no_grad():
        lg = ctc.logits(ctc.ln_post_states(ctc.log_mel(seg)))
    best = lg.argmax(-1).cpu().tolist()
    prev, emitted = None, []
    for f, cls in enumerate(best):
        if cls != prev and cls != ctc.blank:
            emitted.append((f, ctc.token_ids[cls]))
        prev = cls
    # group into words: a token starts a new word if its decoded increment begins with a space (or it is the first)
    words, ids = [], []
    for f, tid in emitted:
        before = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        ids.append(tid)
        after = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        piece = after[len(before):] if after.startswith(before) else after
        if not words or piece.startswith(" "):
            words.append({"w": piece.strip(), "f0": f, "f1": f})
        else:
            words[-1]["w"] += piece; words[-1]["f1"] = f
    off = a.start + t0
    chunks.append({"t0": round(off, 2), "t1": round(a.start + t1, 2), "text": tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(),
                   "words": [{"w": w["w"], "s": round(off + w["f0"] / FPS, 3), "e": round(off + (w["f1"] + 1) / FPS, 3)} for w in words if w["w"]],
                   "frames": len(best), "secs": round(time.time() - t, 3)})
total = time.time() - t_all
audio_s = spans[-1][1] - spans[0][0]
meta = {"tag": a.tag, "device": a.device, "start": a.start, "end": end, "chunk_s": a.chunk, "load_s": round(load_s, 2), "decode_s": round(total, 1),
        "audio_s": round(audio_s, 1), "rtf": round(total / audio_s, 4), "peak_rss_gib": round(peak_rss_gib(), 2), "n_chunks": len(chunks)}
(ROOT / "transcripts" / f"test-ot-rumble-ctc-{a.tag}.json").write_text(json.dumps({"meta": meta, "chunks": chunks}, ensure_ascii=False, indent=1))
print(json.dumps(meta))
