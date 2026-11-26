"""Self-contained HTML review page: clip audio + Nemotron speaker timeline per clip (private output)."""
import base64, json, pathlib, sys
T = pathlib.Path(__file__).resolve().parents[3] / "transcripts"; D = T / "test-ot-spotcheck-c-clips"
segs = sorted(json.load(open(T / "test-ot-combine-expC-nemodiar.json"))["segments"], key=lambda g: g["s"])
cj = json.load(open(D / "clips.json")); nm = cj["names"]
# speaker display names: optional JSON {"S1": "name", ...} as argv[1] (kept private); default S1..S3
names_in = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}
cols = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)"]
who = {f"S{i}": (names_in.get(f"S{i}", f"S{i}"), cols[i - 1]) for i in range(1, 4)}
rows = ['<div class="lg">' + "".join(f'<span><i style="background:{c}"></i>{n}</span>' for n, c in who.values()) + '</div>']
for name, t0, t1 in cj["clips"][3:]:
    dur = t1 - t0; bars = []; lanes = {}
    for g in segs:
        s, e = max(g["s"], t0), min(g["e"], t1)
        if e - s > 0.15:
            n, col = who.get(nm.get(str(g["spk"]), ""), ("?", "var(--muted)"))
            lane = list(who).index(nm.get(str(g["spk"]))) if nm.get(str(g["spk"])) in who else 3
            bars.append(f'<b style="left:{(s - t0) / dur * 100:.1f}%;width:{(e - s) / dur * 100:.1f}%;top:{lane * 9}px;background:{col}" title="{n}"></b>')
    b = base64.b64encode((D / f"{name}.m4a").read_bytes()).decode()
    n = int(name[:2])
    rows.append(f'<div class="r"><span class="n">{n}</span><div class="c"><audio id="a{n}" controls preload="metadata" src="data:audio/mp4;base64,{b}"></audio>'
                f'<div class="tl" data-a="a{n}">{"".join(bars)}<u></u></div></div></div>')
html = """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;font-family:var(--font-sans)} .lg{display:flex;gap:16px;font-size:13px;margin:4px 0 10px}
.lg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
.r{display:flex;gap:10px;padding:8px 0;border-bottom:1px solid var(--border)} .n{width:22px;text-align:right;font-family:var(--font-mono);color:var(--muted-foreground)}
.c{flex:1} audio{width:100%;height:32px} .tl{position:relative;height:27px;margin-top:4px;background:var(--secondary);border-radius:4px}
.tl b{position:absolute;height:8px;border-radius:2px} .tl u{position:absolute;top:0;bottom:0;width:2px;background:var(--foreground);left:0}
</style></head><body>""" + "".join(rows) + """<script>
document.querySelectorAll('.tl').forEach(tl=>{const a=document.getElementById(tl.dataset.a),u=tl.querySelector('u');
a.addEventListener('timeupdate',()=>{u.style.left=(a.currentTime/a.duration*100||0)+'%'});
tl.addEventListener('click',ev=>{const r=tl.getBoundingClientRect();a.currentTime=(ev.clientX-r.left)/r.width*a.duration;a.play()})});
</script></body></html>"""
out = T / "test-ot-spotcheck-c-player.html"
out.write_text(html); print(len(html))
