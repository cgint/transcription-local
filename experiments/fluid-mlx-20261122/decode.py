#!/usr/bin/env python3
"""Fluid Speech Pro (official MLX loader) decoder.

Uses ONLY the official `load` from the HF snapshot's fluid_speech_mlx — no
custom model class, no strict=False. Records load/decode time, RSS peak
(macOS), and MLX peak memory.

Usage:
  uv run decode.py --input AUDIO --output OUT.json [--chunk 120.0] [--overlap 15.0] [--bits 8]
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

SNAP = str(Path.home() / ".cache/huggingface/hub/models--FluidVoice-Labs--fluid-speech-pro-mlx/snapshots/aeb1d4e43487586b15d86c0a1dd4511e1cf6b7a0")
sys.path.insert(0, SNAP)

import mlx.core as mx  # noqa: E402
from fluid_speech_mlx import load  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Fluid Speech Pro MLX decoder (official loader)")
    p.add_argument("--input", "-i", required=True, help="Input audio file (16 kHz mono)")
    p.add_argument("--output", "-o", required=True, help="Output JSON file")
    p.add_argument("--chunk", type=float, default=None, help="Chunk duration in seconds (None = whole file)")
    p.add_argument("--overlap", type=float, default=15.0, help="Overlap between chunks (default 15.0)")
    p.add_argument("--bits", type=int, default=8, choices=[8, 16], help="Weight bitness (default 8)")
    args = p.parse_args()

    t0 = time.time()
    model = load(SNAP, bits=args.bits, clean_mode=False)
    load_s = time.time() - t0

    kw = {"overlap_duration": args.overlap}
    if args.chunk is not None:
        kw["chunk_duration"] = args.chunk

    t1 = time.time()
    result = model.transcribe(args.input, **kw)
    mx.eval(mx.array([0.0]))  # force pending compute before timing
    decode_s = time.time() - t1

    tokens = [{"t": tok.text, "s": round(tok.start, 3), "e": round(tok.end, 3)}
              for sent in result.sentences
              for tok in sent.tokens]

    out = {
        "repo": "FluidVoice-Labs/fluid-speech-pro-mlx",
        "snapshot": "aeb1d4e43487586b15d86c0a1dd4511e1cf6b7a0",
        "bits": args.bits,
        "clean_mode": False,
        "chunk_s": args.chunk,
        "overlap_s": args.overlap,
        "load_s": round(load_s, 3),
        "decode_s": round(decode_s, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 1),
        "mlx_peak_mb": round(mx.get_peak_memory() / 1048576, 1),
        "text": result.text,
        "tokens": tokens,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"load={load_s:.2f}s decode={decode_s:.2f}s rss={out['peak_rss_mb']}MB mlx={out['mlx_peak_mb']}MB tokens={len(tokens)}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
