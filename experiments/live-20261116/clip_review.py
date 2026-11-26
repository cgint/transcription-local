"""Private HTML page: listen to an enrollment clip with the diarizer's predicted speaker timeline under it (own voice only).

  uv run python clip_review.py ../../transcripts/voices/me.wav ../../transcripts/test-ot-me-clip-review.html [--mark 4.9-5.5]

One inline player (audio embedded, local file, never commit); bars = slots the unprimed diarizer hears (a second slot inside your own
clip = a second voice or a diarizer artefact: listen). --mark a-b highlights a passage to check (seconds in the clip).
"""
import argparse
import base64
import pathlib
import sys

import numpy as np

import voices as vc

pc = vc.pc
COLORS = ["#2a6fdb", "#12a07a", "#d9822b", "#b04ab0"]


def timeline_bars(p, frame_s, dur, th=0.5):
    """[(slot, t0, t1)] runs of frames where a slot is active."""
    runs = []
    for slot in range(p.shape[1]):
        a = None
        for i, on in enumerate(list(p[:, slot] > th) + [False]):
            if on and a is None:
                a = i
            elif not on and a is not None:
                runs.append((slot, a * frame_s, min(dur, i * frame_s)))
                a = None
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("out"); ap.add_argument("--mark")
    a = ap.parse_args()
    from mlx_audio.vad import load as load_vad
    diar = load_vad("mlx-community/Nemotron-3-Diarization")
    diar.set_streaming_config("low")
    wav = pc.read_wav(a.wav)
    fs, n = pc.diar_geometry(diar)
    res = pc.PrimeResult(diar.init_streaming_state(), pc.lc.SpeakerTrack(fs, n), {}, 0.0, [])
    pc.stream(diar, res, np.concatenate([wav, np.zeros(2 * pc.SR, dtype=np.float32)]))
    dur = len(wav) / pc.SR
    bars = "".join(f'<b style="left:{t0 / dur * 100:.2f}%;width:{(t1 - t0) / dur * 100:.2f}%;top:{slot * 10}px;background:{COLORS[slot % 4]}" title="slot {slot}"></b>'
                   for slot, t0, t1 in timeline_bars(res.track.p, fs, dur))
    mark = ""
    if a.mark:
        m0, m1 = (float(x) for x in a.mark.split("-"))
        mark = f'<i class="mk" style="left:{m0 / dur * 100:.2f}%;width:{(m1 - m0) / dur * 100:.2f}%"></i>'
    b64 = base64.b64encode(pathlib.Path(a.wav).read_bytes()).decode()
    pathlib.Path(a.out).write_text(f"""<!doctype html><meta charset="utf-8"><body style="font-family:sans-serif;margin:16px">
<p>Enrollment clip, {dur:.1f} s. Bars = who the diarizer hears (slot 0 blue, slot 1 green ...){' ; shaded = passage to check' if a.mark else ''}. Click the timeline to jump.</p>
<audio id="a" controls style="width:100%" src="data:audio/wav;base64,{b64}"></audio>
<div id="tl" style="position:relative;height:{12 * max(2, n_slots(res)) + 4}px;background:#eee;border-radius:4px;margin-top:6px">{bars}{mark}<u style="position:absolute;top:0;bottom:0;width:2px;background:#000;left:0"></u></div>
<style>b{{position:absolute;height:8px;border-radius:2px}}.mk{{position:absolute;top:0;bottom:0;background:#ffd54a55}}</style>
<script>const a=document.getElementById('a'),tl=document.getElementById('tl'),u=tl.querySelector('u');
a.ontimeupdate=()=>u.style.left=(a.currentTime/a.duration*100||0)+'%';
tl.onclick=e=>{{const r=tl.getBoundingClientRect();a.currentTime=(e.clientX-r.left)/r.width*a.duration;a.play()}}</script></body>""")
    print("written", a.out, "slots heard:", sorted({s for s, _, _ in timeline_bars(res.track.p, fs, dur)}))


def n_slots(res):
    act = res.track.p > 0.5
    return int(act.any(0).sum())


if __name__ == "__main__":
    main()
