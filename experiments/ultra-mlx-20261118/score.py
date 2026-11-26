"""Full meeting WER vs the Gemini reference: MLX Ultra port vs Parakeet v3 (full-file tokens) vs Hex Ultra transcript.
Same method as experiments/rumble-20261118 (norm, wer_counts, 50-block paired bootstrap). Prints statistics only.

Usage (rumble env): uv run --project experiments/rumble-20261118 python experiments/ultra-mlx-20261118/score.py OUT_JSON...
"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "rumble-20261118"))
import score as sc          # noqa: E402
import score_runs as sr     # noqa: E402
c, gs = sc.c, sc.gs

ref = c.norm_tokens(c.strip_meta(gs.GEMINI_REF.read_text(encoding="utf-8")))
base = {"v3_fullfile": sc.v3_window(0, 1e9), "ultra_hex": c.norm_tokens(c.strip_meta(sr.P_PATH.read_text(encoding="utf-8")))}
out = {"ref_words": len(ref)}
blk = {}
for n, h in base.items():
    out[n] = sc.wer(h, ref); blk[n] = c.block_errors(h, ref, 50)
for p in sys.argv[1:]:
    d = json.load(open(p))
    h = c.norm_tokens(d["text"])
    res = sc.wer(h, ref); b = c.block_errors(h, ref, 50)
    for n in base:
        lo, hi = c.bootstrap_diff_ci(b, blk[n])
        res[f"diff_vs_{n}"] = round(res["wer"] - out[n]["wer"], 4); res[f"ci95_vs_{n}"] = [round(lo, 4), round(hi, 4)]
    res.update(load_s=d["load_s"], decode_s=d["decode_s"])
    out[d["repo"]] = res
print(json.dumps(out, indent=1))
