"""demo.json + audio.m4a -> one self-contained offline HTML page (no network, audio embedded as base64).
Usage: build_page.py DEMO_JSON AUDIO_M4A OUT_HTML [--title TITLE]"""
import argparse, base64, json, pathlib

HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("demo"); ap.add_argument("audio"); ap.add_argument("out"); ap.add_argument("--title", default="")
a = ap.parse_args()
d = json.load(open(a.demo, encoding="utf-8"))
title = a.title or d["meta"].get("title") or "Speaker demo"
html = (HERE / "page_template.html").read_text(encoding="utf-8")
data = json.dumps(d, ensure_ascii=False).replace("</", "<\\/")
audio = base64.b64encode(pathlib.Path(a.audio).read_bytes()).decode()
html = html.replace("__TITLE__", title.replace("<", "&lt;")).replace("__DATA__", data).replace("__AUDIO__", audio)
pathlib.Path(a.out).write_text(html, encoding="utf-8")
print(a.out, f"{len(html)/1e6:.2f} MB", "words", len(d["words"]), "speakers", len(d["speakers"]))
