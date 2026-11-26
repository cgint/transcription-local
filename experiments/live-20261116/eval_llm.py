"""Replay evaluation of the LLM correction overlay (rules: docs/live-lanes.md, "LLM correction overlays — decision rules").

Streams the saved live words of an excerpt through exactly the code the server uses (Corrector + Overlay), one LLM run per
step of audio time, then scores base vs corrected words against the Gemini reference span (fixed / broken / WER).
Private outputs go to transcripts/test-ot-llm-* (gitignored). Needs a running OpenAI-compatible LLM server.

  uv run python eval_llm.py --url http://127.0.0.1:8780/v1 --model mlx-community/Qwen3.5-9B-4bit --label q9b --context none --excerpts M,D
"""
import argparse
import asyncio
import collections
import json
import pathlib
import statistics
import time

import aiohttp
from rapidfuzz.distance import Levenshtein

import corrector as cr
import gemini_span as gs
import overlay as ov

ROOT = pathlib.Path(__file__).resolve().parents[2]
T = ROOT / "transcripts"
COMMIT_DELAY = 1.4   # s after the word end: measured median commit delay of the live server (replay approximation)


def load(x):
    d = json.load(open(T / f"test-ot-llm-live-{x.lower()}.json"))
    words = [{"id": w["id"], "w": w["w"], "s": w["s"], "e": w["e"], "spk": w.get("spk")} for w in d["words"]]
    ref = (T / f"test-ot-llm-ref-{x}.txt").read_text().split()
    return words, ref


def tokens(texts):
    return [t for x in texts for t in gs.norm(x)]


def matched(hyp, ref):
    flags = [False] * len(ref)
    for op in Levenshtein.opcodes(hyp, ref):
        if op.tag == "equal":
            for k in range(op.dest_end - op.dest_start):
                flags[op.dest_start + k] = True
    return flags


def score(base_tok, new_tok, ref):
    mb, mn = matched(base_tok, ref), matched(new_tok, ref)
    fixed = sum(1 for a, b in zip(mb, mn) if b and not a)
    broken = sum(1 for a, b in zip(mb, mn) if a and not b)
    sb, db, ib, n = gs.wer_counts(base_tok, ref)
    sn, dn, inn, _ = gs.wer_counts(new_tok, ref)
    return {"fixed": fixed, "broken": broken, "n_ref": n, "wer_base": round((sb + db + ib) / n, 4), "wer_new": round((sn + dn + inn) / n, 4),
            "sdi_base": [sb, db, ib], "sdi_new": [sn, dn, inn]}


def record_effects(words, ref, overlay):
    """Per active applied record: matched-reference-token delta when only that record is applied (>0 fix, <0 break)."""
    base = tokens([w["w"] for w in words])
    m0 = sum(matched(base, ref))
    out = []
    for r in overlay.active.values():
        o = ov.Overlay()
        o.records = [r]
        o._apply(r)
        m1 = sum(matched(tokens([v["text"] for v in o.view(words)]), ref))
        out.append({"seq": r["seq"], "ids": r["ids"], "old": r["old"], "new": r["new"], "kind": r["kind"], "version": r["version"],
                    "delta": m1 - m0, "t0": r["t0"], "model": r["model"], "ctx": (r.get("ctx") or {}).get("name"),
                    "disputed": any(overlay.view([w])[0]["disputed"] for w in words if w["id"] in r["ids"])})
    return out


async def replay(words, ref, corr, params, final_pass, pace=False):
    """Live replay + optional final pass. Returns the metrics dict for this excerpt."""
    t_end = max(w["e"] for w in words) + COMMIT_DELAY
    steps = []
    t = params.step_s
    while t < t_end + params.edit_lag_s:
        steps.append(t)
        t += params.step_s
    steps.append(t_end + params.edit_lag_s)    # last run: the final words become editable
    t_start = time.time()
    for now in steps:
        if pace:  # real-time pacing: one run per step of wall-clock time (to measure GPU contention with the live server)
            await asyncio.sleep(max(0.0, now - (time.time() - t_start)))
        vis = [w for w in words if w["e"] + COMMIT_DELAY <= now]
        await corr.run_once(vis, now)
    res = {"after_live": snapshot(words, ref, corr)}
    if final_pass:
        p2 = ov.Params(window_s=None, prompt_s=60.0, edit_lag_s=0.0, step_s=45.0, max_span=params.max_span, max_new=params.max_new, guard=params.guard)
        c2 = cr.Corrector(corr.url, corr.model, corr.overlay, p2, corr.context, corr._session, corr.max_tokens, corr.seed, corr.enable_thinking)
        c2.run_no = corr.run_no
        now = 45.0
        last = max(w["e"] for w in words) + 0.1
        while True:
            await c2.run_once([w for w in words if w["e"] <= now], now)
            if now >= last:
                break
            now = min(now + 45.0, last)
        res["after_final"] = snapshot(words, ref, corr)
        res["final_stats"] = {"runs": c2.stats["runs"], "applied": c2.stats["applied"], "rejected": dict(c2.stats["rejected"])}
    return res


def snapshot(words, ref, corr):
    o = corr.overlay
    base = tokens([w["w"] for w in words])
    new = tokens([v["text"] for v in o.view(words)])
    s = score(base, new, ref)
    s["effects"] = record_effects(words, ref, o)
    s["disputed_words"] = sum(1 for v in o.view(words) if v["disputed"])
    s["active_records"] = len(o.active)
    return s


async def main_async(a):
    ctx = None
    if a.context != "none":
        p = pathlib.Path(a.context)
        ctx = ov.Context(p.name, p.read_text(encoding="utf-8"))
    params = ov.Params(step_s=a.step)
    out = {"label": a.label, "model": a.model, "context": ctx.name if ctx else "none", "prompt_ver": ov.PROMPT_VER,
           "params": vars(params), "excerpts": {}}
    pooled = collections.Counter()
    lat, stats_tot = [], collections.Counter()
    rej = collections.Counter()
    async with aiohttp.ClientSession() as sess:
        for x in a.excerpts.split(","):
            words, ref = load(x)
            path = T / f"test-ot-llm-{a.label}-{out['context']}-{x}.jsonl"
            path.unlink(missing_ok=True)
            corr = cr.Corrector(a.url, a.model, ov.Overlay(path), params, ctx, session=sess)
            t0 = time.time()
            res = await replay(words, ref, corr, params, a.final_pass, a.pace)
            res["wall_s"] = round(time.time() - t0, 1)
            res["llm"] = {"runs": corr.stats["runs"], "parse_fail": corr.stats["parse_fail"], "proposed": corr.stats["proposed"],
                          "applied": corr.stats["applied"], "rejected": dict(corr.stats["rejected"]), "latency_s": corr.stats["latency_s"],
                          "tokens": corr.stats["tokens"]}
            out["excerpts"][x] = res
            snap = res["after_live"]
            pooled["fixed"] += snap["fixed"]; pooled["broken"] += snap["broken"]; pooled["n_ref"] += snap["n_ref"]
            pooled["applied"] += corr.stats["applied"]; pooled["proposed"] += corr.stats["proposed"]
            for k, v in corr.stats["rejected"].items():
                rej[k] += v
            lat += corr.stats["latency_s"]
            if a.final_pass:
                pooled["fixed_final"] += res["after_final"]["fixed"]; pooled["broken_final"] += res["after_final"]["broken"]
    out["pooled"] = dict(pooled, rejected=dict(rej),
                         latency_median_s=round(statistics.median(lat), 2) if lat else None,
                         latency_p95_s=round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2) if lat else None)
    fn = T / f"test-ot-llm-{a.label}-{out['context']}.json"
    fn.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"label": a.label, "context": out["context"], "pooled": out["pooled"],
                      "per_excerpt": {x: {k: r["after_live"][k] for k in ("fixed", "broken", "wer_base", "wer_new")} | {"applied": r["llm"]["applied"], "proposed": r["llm"]["proposed"], "parse_fail": r["llm"]["parse_fail"]} for x, r in out["excerpts"].items()}}, indent=1))
    print("->", fn.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8780/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--context", default="none", help="none or path to a term list / document")
    ap.add_argument("--excerpts", default="M,D")
    ap.add_argument("--step", type=float, default=10.0)
    ap.add_argument("--final-pass", action="store_true")
    ap.add_argument("--pace", action="store_true", help="real-time pacing of the runs (contention measurement)")
    asyncio.run(main_async(ap.parse_args()))
