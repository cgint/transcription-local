"""Aggregate all scores + per-run speed metadata into results.json (statistics only, no transcript text) -> committed."""
import glob, json, pathlib
import score as sc, score_runs as sr, score_ctc as sct, score_align as sal

runs = {}
for f in sorted(glob.glob(str(sc.T / "test-ot-rumble-*.json"))):
    name = pathlib.Path(f).stem.replace("test-ot-rumble-", "")
    d = json.load(open(f))
    if isinstance(d, dict) and "meta" in d and not name.startswith(("smoke", "align-")):
        m = d["meta"]
        runs[name] = {k: m[k] for k in ("backend", "device", "chunk_s", "language", "opts", "load_s", "decode_s", "audio_s", "rtf", "peak_rss_gib", "n_hit_max")
                      if k in m}
out = {"excerpts": dict(sr.excerpt_table()), "full": sr.full_table(), "ctc": sct.main(), "forced_aligner": sal.main(), "runs": runs}
(pathlib.Path(__file__).with_name("results.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("results.json written;", len(runs), "runs")
