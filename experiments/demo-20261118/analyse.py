"""ASR (Parakeet TDT v3, word timestamps) + offline diarization (Nemotron-3-Diarization) -> demo.json.

Usage: analyse.py WAV16K OUT_DEMO_JSON [--names names.json] [--source LABEL] [--start S] [--end E]
                  [--min-speaker-seconds 1.0] [--title TITLE]
All times in demo.json are seconds relative to the excerpt start. One MLX process, models run one after another.
"""
import argparse, json, pathlib, resource, subprocess, sys, time

import numpy as np

from demo_core import PALETTE, UNLABELLED, assign_word, assign_word_probs, crop_shift, head_span, load_names, order_speakers, parse_time, words_from_tokens


def duration(wav):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", wav]).decode())


ASR_MODELS = {"ultra": "selcukkubur/parakeet-ultra-mlx", "v3": "mlx-community/parakeet-tdt-0.6b-v3"}


def asr_words(wav, model="ultra"):
    from mlx_audio.stt import load
    t0 = time.time()
    m = load(ASR_MODELS.get(model, model))
    r = m.generate(wav, chunk_duration=120.0, overlap_duration=15.0)
    toks = [{"t": tk.text, "s": float(tk.start), "e": float(tk.end)} for s in r.sentences for tk in s.tokens]
    return words_from_tokens(toks), round(time.time() - t0, 1)


def diarize(wav):
    from mlx_audio.vad import load
    t0 = time.time()
    m = load("mlx-community/Nemotron-3-Diarization")
    r = m.generate(wav, threshold=0.5)
    fs = m._processor_config.hop_length / m.sample_rate * m.config.output_subsampling_factor
    segs = [{"s": float(s.start), "e": float(s.end), "spk": int(s.speaker)} for s in r.segments]
    return segs, np.array(r.speaker_probs).squeeze(), fs, round(time.time() - t0, 1)


def context_wav(src, start, end, ctx, out):
    """Cut [start-ctx, end+ctx] from the original so the diarizer learns the voices from more audio.
    Returns the offset of the excerpt inside the context wav."""
    c0 = max(0.0, start - ctx)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-ss", str(c0), "-i", src, "-vn", "-ac", "1", "-ar", "16000"]
    if end is not None:
        cmd[6:6] = ["-to", str(end + ctx)]
    subprocess.check_call(cmd + [out])
    return start - c0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("out")
    ap.add_argument("--names"); ap.add_argument("--source", default=""); ap.add_argument("--title", default="")
    ap.add_argument("--start", default="0"); ap.add_argument("--end", default="")
    ap.add_argument("--min-speaker-seconds", type=float, default=1.0)
    ap.add_argument("--asr", default="ultra", help="ultra (default, Parakeet Ultra MLX port) | v3 | any mlx-audio Parakeet repo id")
    ap.add_argument("--input", help="original recording; with --context, diarization runs on the excerpt plus context")
    ap.add_argument("--context", type=float, default=0.0, help="seconds of extra audio before/after the excerpt for diarization")
    a = ap.parse_args()
    dur = duration(a.wav)
    words, t_asr = asr_words(a.wav, a.asr)
    import mlx.core as mx
    mx.clear_cache()
    offset, dia_wav = 0.0, a.wav
    if a.input and a.context > 0:
        dia_wav = str(pathlib.Path(a.out).with_name("context.wav"))
        start = parse_time(a.start) if a.start not in ("", "-") else 0.0
        end = parse_time(a.end) if a.end not in ("", "-") else None
        offset = context_wav(a.input, start, end, a.context, dia_wav)
    raw_segs, probs, fs, t_dia = diarize(dia_wav)
    raw_segs = crop_shift(raw_segs, offset, dur)
    probs = probs[int(round(offset / fs)):]
    mp, segs = order_speakers(raw_segs, a.min_speaker_seconds)
    n = len(mp)
    names = load_names(a.names, n)
    speakers = [{"id": i, "name": names[i], "color": PALETTE[(i - 1) % len(PALETTE)], "raw_id": raw} for raw, i in mp.items()]
    speakers.sort(key=lambda s: s["id"])
    out_words, prev = [], None
    for w, s, e in words:
        hs, he = head_span(s, e)                            # word ends are stretched -> use the first half
        spk = assign_word(hs, he, segs, near=0.0, prefer=prev)  # 1) overlap with a kept speaker (tie: previous)
        if spk is None:
            spk = assign_word_probs(hs, he, probs, fs, mp)  # 2) kept speaker with diarizer evidence in the word
        if spk is None:
            spk = assign_word(s, e, segs)                   # 3) nearest kept segment within 1 s
        out_words.append({"w": w, "s": round(s, 3), "e": round(e, 3), "spk": spk})
        prev = spk
    meta = {"title": a.title, "source": a.source, "start": a.start, "end": a.end, "duration": round(dur, 2),
            "unlabelled_color": UNLABELLED, "asr": ASR_MODELS.get(a.asr, a.asr), "diarization": "mlx-community/Nemotron-3-Diarization",
            "secs_asr": t_asr, "secs_diarization": t_dia, "diarization_context_s": a.context if a.input else 0.0, "dropped_raw_speakers": sorted(set(g["spk"] for g in raw_segs) - set(mp)),
            "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)}
    pathlib.Path(a.out).write_text(json.dumps({"meta": meta, "speakers": speakers, "segments": [{**g, "s": round(g["s"], 3), "e": round(g["e"], 3)} for g in segs],
                                               "words": out_words}, ensure_ascii=False))
    unl = sum(1 for w in out_words if w["spk"] is None)
    print(f"words {len(out_words)} (unlabelled {unl}), speakers {n}, segments {len(segs)}, asr {t_asr}s, diarization {t_dia}s, dur {dur:.1f}s")


if __name__ == "__main__":
    main()
