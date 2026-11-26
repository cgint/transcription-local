"""Per-word attenuation by Trelis/voice-isolator vs the loudness gate, on user-confirmed truth (docs/live-lanes.md,
"Voice isolator as a background signal"). Prints statistics and word labels of the user's own test sessions only.

Usage (live env): uv run --project experiments/live-20261116 python experiments/voice-isolator-20261118/eval_words.py
"""
import json, pathlib, sys, wave
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/live-20261116"))
import live_core as lc  # noqa: E402

T, SR, REMOVE_DB = ROOT / "transcripts", 16000, -10.0
ONSET = {"hi", "hello", "aber", "was", "er"}


def read(p):
    if str(p).endswith("-iso.wav"):
        import soundfile as sf
        return sf.read(p, dtype="float32")[0]
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def norm(w):
    return w.lower().strip(".,?!")


def truth(sid, words):
    """True = real speech, False = next-room/background (user statements only), None = unknown (not scored)."""
    if sid == "170614":
        a = next(i for i, w in enumerate(words) if w["w"] == "but")
        b = next(i for i, w in enumerate(words) if w["w"] == "Und")
        return [not (a <= i < b) for i in range(len(words))]
    if sid == "172345":
        return [True if norm(w["w"]) in {"hello", "aber", "was"} else None for w in words]
    return [True] * len(words)          # 175114 (Speaker 2), 173334 (meeting excerpt)


rows = []
for sid in ("170614", "172345", "175114", "173334"):
    words = json.load(open(T / f"live-sessions/live-20261116-{sid}.json"))["words"]
    raw, iso = read(T / f"live-sessions/live-20261116-{sid}.wav"), read(T / f"test-ot-voiceiso/{sid}-iso.wav")
    gate = lc.LevelGate(gap_db=35.0)
    for w, real in zip(words, truth(sid, words)):
        d_raw, d_iso = lc.word_db(raw, SR, w["s"], w["e"]), lc.word_db(iso, SR, w["s"], w["e"])
        gated = gate.is_background(d_raw)
        if not gated:
            gate.add(d_raw)
        rows.append({"sid": sid, "w": w["w"], "real": real, "raw": round(d_raw, 1), "att": round(d_iso - d_raw, 1),
                     "iso_removes": d_iso - d_raw <= REMOVE_DB, "gate_removes": gated})

def show(r):
    return f"{r['w']}(raw {r['raw']}, att {r['att']})"

bg = [r for r in rows if r["real"] is False]
real = [r for r in rows if r["real"] is True]
print(f"170614 next-room words: {len(bg)} | isolator removes {sum(r['iso_removes'] for r in bg)} | gate removes {sum(r['gate_removes'] for r in bg)}")
print("  next-room:", " ".join(f"{show(r)}{'[I]' if r['iso_removes'] else ''}{'[G]' if r['gate_removes'] else ''}" for r in bg))
for sid in ("170614", "175114", "173334", "172345"):
    rr = [r for r in real if r["sid"] == sid]
    print(f"{sid} real words: {len(rr)} | isolator removes {sum(r['iso_removes'] for r in rr)} | gate removes {sum(r['gate_removes'] for r in rr)}"
          f" | att median {np.median([r['att'] for r in rr]):.1f} dB, p5 {np.percentile([r['att'] for r in rr], 5):.1f}")
    lost = [r for r in rr if r["iso_removes"]]
    if lost and sid != "173334":
        print("   isolator removes:", " ".join(show(r) for r in lost))
tot = len(real); iso_l = sum(r["iso_removes"] for r in real if r["sid"] != "172345")
print(f"real words removed by isolator: {iso_l}/{tot - sum(1 for r in real if r['sid']=='172345')} = {iso_l / max(1, tot - sum(1 for r in real if r['sid']=='172345')):.2%}")
on = [r for r in real if norm(r["w"]) in ONSET]
print("onset words:", " ".join(f"{r['sid']}:{show(r)}{'[I]' if r['iso_removes'] else ''}{'[G]' if r['gate_removes'] else ''}" for r in on))
print("next-room att median", np.median([r["att"] for r in bg]), "| real att median", np.median([r["att"] for r in real]))
