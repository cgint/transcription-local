"""Review page for the user: short clips around Kuroko backchannel events (+ the quiet turn-start words).

Audio + speaker timeline per clip, event marked on the timeline. Output is private (transcripts/test-ot-*).
Usage: uv run python review_turns.py  -> transcripts/test-ot-turns-review.html
"""
import base64
import io
import json
import wave

import numpy as np

import eval_turns as ev

COLS = ["#2f6fdb", "#12a17f", "#d99400", "#c2417a", "#7a5cd6", "#3c8f3c", "#b8572e", "#4b7f9c"]


def wav_b64(x):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return base64.b64encode(b.getvalue()).decode()


def clip(name, t0, t1, mark, caption, words):
    path, a, b = ev.datasets()[name]
    x = ev.load_wav(path, a + t0, a + t1)
    z = np.load(ev.CACHE / f"{name}.npz")
    p, fs = z["p"], float(z["frame_s"])
    dur = t1 - t0
    bars = []
    slots = [s for s in range(p.shape[1]) if (p[int(t0 / fs):int(t1 / fs), s] > 0.5).any()]
    for row, s in enumerate(slots):
        act = p[int(t0 / fs):int(t1 / fs), s] > 0.5
        on = np.flatnonzero(np.diff(np.concatenate([[0], act.astype(int), [0]])))
        for i, j in zip(on[::2], on[1::2]):
            bars.append(f'<b style="left:{i * fs / dur * 100:.1f}%;width:{(j - i) * fs / dur * 100:.1f}%;top:{row * 10}px;background:{COLS[s % 8]}"></b>')
    m0, m1 = mark
    bars.append(f'<i class="mk" style="left:{(m0 - t0) / dur * 100:.1f}%;width:{max(0.8, (m1 - m0) / dur * 100):.1f}%"></i>')
    txt = " ".join(f'<span style="color:{COLS[w["spk"] % 8] if w["spk"] >= 0 else "#888"}">{w["w"]}</span>' for w in words if t0 <= w["s"] <= t1)
    return (f'<div class="r"><div class="c"><div class="cap">{caption}</div><audio controls preload="metadata" src="data:audio/wav;base64,{wav_b64(x)}"></audio>'
            f'<div class="tl" style="height:{max(1, len(slots)) * 10 + 4}px">{"".join(bars)}</div><div class="tx">{txt}</div></div></div>')


def main():
    rows = []
    ws = ev.load_words("meeting")
    evs = [e for e in (ev.load_events("meeting", "K") or []) if e["type"] == "backchannel"]
    for i, e in enumerate(evs[:10], 1):
        t0, t1 = max(0, e["start"] - 4), e["end"] + 3
        rows.append(clip("meeting", t0, t1, (e["start"], e["end"]), f"{i}. Is the marked short sound by speaker {e['spk'] + 1} a listener sound (mhm / ja) while speaker {e['over'] + 1} keeps talking?", ws))
    w2 = ev.load_words("s175114")
    rows.append(clip("s175114", 33.0, 39.0, (35.6, 35.76), "Quiet first word “Er” (−55 dB): does it belong to the speaker who continues right after it?", w2))
    html = ("<!doctype html><meta charset=utf-8><style>body{font:14px system-ui;margin:12px;max-width:760px}.r{padding:8px 0;border-bottom:1px solid #ddd}"
            ".cap{margin-bottom:4px}audio{width:100%;height:32px}.tl{position:relative;margin-top:4px;background:#eee;border-radius:4px}"
            ".tl b{position:absolute;height:8px;border-radius:2px;margin-top:2px}.mk{position:absolute;top:0;bottom:0;border:2px solid #e0453a;border-radius:3px;box-sizing:border-box}"
            ".tx{margin-top:4px;color:#666;font-size:13px}</style><h3>Kuroko backchannel marks (red box) – review</h3>" + "".join(rows))
    out = ev.TR / "test-ot-turns-review.html"
    out.write_text(html)
    print(out, len(html) // 1024, "KB,", len(rows), "clips")


if __name__ == "__main__":
    main()
