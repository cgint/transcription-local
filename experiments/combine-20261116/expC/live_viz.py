"""Playback page: audio excerpt + per-speaker lanes; words appear in the speaker's colour.

Modes: offline (human-checked) and simulated live presets. In live modes a word first shows grey
in the "incoming" line (text known) and moves into its speaker lane when the live label arrives.
Output: self-contained private HTML (gitignored). Usage: live_viz.py START_S END_S [names.json]
"""
import base64, json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expc, live_eval as le  # noqa: E402

T = le.T
t0, t1 = float(sys.argv[1]), float(sys.argv[2])
names_in = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
init = float(sys.argv[4]) if len(sys.argv) > 4 else 0  # start position (for screenshots)
mode0 = sys.argv[5] if len(sys.argv) > 5 else "off"
TEXT_DELAY = 0.3  # assumed live ASR delay after word end (not measured here)
surface, p_tok, times = le.words_with_times()
off, _ = expc.speakers(times, json.load(open(T / "test-ot-combine-expC-nemodiar.json"))["segments"])
cj = json.load(open(T / "test-ot-spotcheck-c-clips/clips.json"))
s_of = {int(k): v for k, v in cj["names"].items()}  # offline nemo id -> S1..
res = json.load(open(HERE / "results-live.json"))
live = {}
for preset in ("low", "ultra_low"):
    f = T / f"test-ot-combine-expC-live-{preset}.json"
    if f.exists() and preset in res:
        mp = {int(k): v for k, v in res[preset]["mapping_live_to_offline"].items()}
        live[preset] = [(s_of.get(mp.get(l)) if l is not None else None, t) for l, t in le.live_word_labels(json.load(open(f)), times)]
words, k = [], 0
for w, toks in surface:
    if toks:
        s, e = times[k][0], times[k + len(toks) - 1][1]
        if t0 <= s < t1:
            d = {"w": w, "s": round(s - t0, 2), "e": round(e - t0, 2), "off": s_of.get(off[k])}
            for p, wl in live.items():
                d[p] = [wl[k][0], round(max(wl[k][1], e + TEXT_DELAY) - t0, 2)]
            words.append(d)
    elif words:
        words[-1]["w"] += " " + w
    k += len(toks)
clip = T / "test-ot-live-viz-excerpt.m4a"
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(T / "mlx4-slices/full-16k.wav"),
                "-c:a", "aac", "-b:a", "48k", str(clip)], check=True)
audio = base64.b64encode(clip.read_bytes()).decode()
spk = {s: names_in.get(s, s) for s in ("S1", "S2", "S3")}
modes = [("off", "Offline (checked)")] + [(p, f"Live {res[p]['label_delay_after_word_end_s']['median']:.1f} s ({p.replace('_', '-')})") for p in live]
html = open(HERE / "live_viz_template.html").read()
html = (html.replace("__AUDIO__", audio).replace("__WORDS__", json.dumps(words, ensure_ascii=False))
        .replace("__SPK__", json.dumps(spk, ensure_ascii=False)).replace("__MODES__", json.dumps(modes))
        .replace("__DUR__", str(t1 - t0)).replace("__T0__", str(t0)).replace("__TEXTDELAY__", str(TEXT_DELAY)).replace("__INIT__", str(init)).replace("__MODE__", mode0))
out = T / "test-ot-live-viz.html"
out.write_text(html, encoding="utf-8")
print(out, len(html), "words", len(words))
