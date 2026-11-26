"""Slice retry driver for the part2 range (approved 2026-11-11).

Reprocesses ONLY the second original 1,832.42 s range as three equal
~610.8 s slices, sequentially, each through the identical fail-closed
supervised path as the original pipeline:

- sample-accurate slicing from the already-decoded full_16k.wav
  (boundaries from decode_state.json; no re-decode of the source)
- each slice is an independent supervised inference run (own model load,
  own RSS/swap/pressure/disk guards, preflight before launch)
- new unique output names (...-part2-slice{1,2,3}.md); the failed part2
  outputs are never re-run, overwritten, or edited
- a slice whose output is flagged `loop` or truncated halts the chain
  (no silent truncation, no presentation as complete)
- `part3` runs the original third range once all three slices are `done`

No retries of breached or degenerate runs. State in pipeline_state.json
under key "slices" (resumable like the original pipeline).
"""
import json
import os
import sys
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rep_monitor import plan_part2_slices, plan_part3_slice  # noqa: E402
from run_pipeline import save_state, load_state, run_label, log, AUDIO, PY  # noqa: E402

ROOT = str(pathlib.Path(__file__).resolve().parents[2]) if "pathlib" in globals() else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRANSCRIPTS = os.path.join(ROOT, "transcripts")
BASE = "test-ot-meeting-nemotron30b-bf16-speakers"
STATE_KEY = "slices"


def write_slice_wav(full_wav: str, dst: str, start_sample: int, end_sample: int):
    """Sample-accurate slice; resumable (existing file kept)."""
    if os.path.exists(dst):
        return
    tmp = dst + ".tmp"
    with wave.open(full_wav, "rb") as w_in, wave.open(tmp, "wb") as w_out:
        w_out.setnchannels(w_in.getnchannels())
        w_out.setsampwidth(w_in.getsampwidth())
        w_out.setframerate(w_in.getframerate())
        w_in.setpos(start_sample)
        remaining = end_sample - start_sample
        while remaining > 0:
            frames = w_in.readframes(min(1 << 20, remaining))
            if not frames:
                break
            w_out.writeframes(frames)
            remaining -= len(frames) // 2
    os.replace(tmp, dst)


def run_slice(sl: dict, st: dict) -> dict:
    full = os.path.join(AUDIO, "full_16k.wav")
    wav = os.path.join(AUDIO, f"{sl['label']}.wav")
    write_slice_wav(full, wav, sl["start_sample"], sl["end_sample"])
    return run_label(sl["label"], wav, sl["start_s"], sl["end_s"], st,
                     max_new_tokens=sl["max_new_tokens"])


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "slices"
    st = load_state()
    st.setdefault(STATE_KEY, {})
    with open(os.path.join(AUDIO, "decode_state.json")) as f:
        dec = json.load(f)

    if only in ("all", "slices"):
        for sl in plan_part2_slices(dec):
            r = run_slice(sl, st)
            if r["status"] != "done":
                log(f"STOP after {sl['label']}: status={r['status']} "
                    f"({r.get('error')}) — NOT presenting as complete")
                sys.exit(1)
            meta = {}
            if os.path.exists(r.get("meta", "")):
                with open(r["meta"]) as f:
                    meta = json.load(f)
            loop = meta.get("loop_stats", {}).get("loop_detected")
            log(f"{sl['label']}: done (eos); loop_detected={loop}; "
                f"finish={meta.get('finish')}")
            if loop:
                log(f"STOP after {sl['label']}: loop detected in output — "
                    f"NOT presenting as complete")
                sys.exit(1)
        log("ALL 3 SLICES DONE — proceeding to original part3")

    if only in ("all", "part3"):
        p3 = plan_part3_slice(dec)
        r = run_slice(p3, st)
        if r["status"] != "done":
            log(f"STOP after part3: {r.get('error')}")
            sys.exit(1)
    log("SLICE RETRY COMPLETE")


if __name__ == "__main__":
    main()
