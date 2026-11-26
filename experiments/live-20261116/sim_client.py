"""Stream a WAV section to the live server like the browser would; report latency and lanes (stats only).

Usage: uv run python sim_client.py WAV START_S END_S [--speed 1.0] [--out transcript.md] [--only-me]

--only-me: the md written by --out holds only the primed voice's words (the dictation view; needs a server with --prime/--prime-dir);
the .json always has every word with its `me` / `filled` / `para` flags.
"""
import argparse
import asyncio
import json
import time
import wave

import aiohttp
import numpy as np

import only_me


async def run(args):
    with wave.open(args.wav) as w:
        sr = w.getframerate()
        w.setpos(int(args.start * sr))
        a = np.frombuffer(w.readframes(int((args.end - args.start) * sr)), dtype=np.int16).astype(np.float32) / 32768
    step = int(0.1 * sr)
    words, labels, names, t_word, t_label = {}, {}, {}, {}, {}
    mes, fills, config, para_raw = {}, set(), {}, {}
    extra, counts, paras = [], {}, set()  # turn-taking events from --turns pause|kuroko
    sent_t0 = None
    async with aiohttp.ClientSession() as s, s.ws_connect(f"http://127.0.0.1:{args.port}/ws", max_msg_size=0) as ws:
        async def reader():
            async for msg in ws:
                now = time.time() - sent_t0
                for ev in json.loads(msg.data):
                    counts[ev["type"]] = counts.get(ev["type"], 0) + 1
                    if ev["type"] in ("bc", "sus", "tev"):
                        extra.append(dict(ev, at=round(now, 2)))
                    if ev["type"] == "label" and ev.get("para"):
                        paras.add(ev["id"])
                    if ev["type"] == "label":
                        mes[ev["id"]] = ev.get("me")
                        para_raw[ev["id"]] = ev.get("para")   # None = no turn signal (--turns off)
                        if ev.get("filled"):
                            fills.add(ev["id"])
                    if ev["type"] == "config":
                        config.update(ev)
                    if ev["type"] == "word":
                        words[ev["id"]] = ev; t_word[ev["id"]] = now
                    elif ev["type"] == "label":
                        labels[ev["id"]] = ev["spk"]; t_label[ev["id"]] = now
                    elif ev["type"] == "name":
                        names[ev["spk"]] = ev["name"]
                    elif ev["type"] == "done":
                        return
        rt = asyncio.create_task(reader())
        sent_t0 = time.time()
        for i in range(0, len(a), step):
            await ws.send_bytes(a[i:i + step].tobytes())
            target = (i + step) / sr / args.speed
            await asyncio.sleep(max(0, target - (time.time() - sent_t0)))
        await ws.send_str("stop")
        await rt
    sp = args.speed
    text_lag = [t_word[i] * sp - words[i]["e"] for i in words]
    spk_lag = [t_label[i] * sp - words[i]["e"] for i in labels if i in t_label]
    res = {"words": len(words), "labelled": len(labels), "speakers": sorted(set(labels.values())),
           "names": names, "paragraph_starts": len(paras), "me": config.get("me"),
           "me_words": sum(bool(v) for v in mes.values()), "not_me_labelled": sum(v is False for v in mes.values()),
           "turn_events": {k: v for k, v in counts.items() if k in ("tev", "bc", "sus", "trace", "config")},
           "text_delay_after_word_end_s": {"median": round(float(np.median(text_lag)), 2), "p95": round(float(np.percentile(text_lag, 95)), 2)},
           "speaker_delay_after_word_end_s": {"median": round(float(np.median(spk_lag)), 2), "p95": round(float(np.percentile(spk_lag, 95)), 2)}}
    print(json.dumps(res, indent=2))
    if args.out and args.only_me:
        if not config.get("me"):
            raise SystemExit("--only-me: the server has no primed voice (fail closed, nothing written)")
        ordered = [dict(words[i], me=mes.get(i), para=para_raw.get(i)) for i in sorted(words)]
        open(args.out, "w").write(only_me.me_text(ordered) + "\n")
    elif args.out:
        lines, cur = [], None
        for i in sorted(words):
            sp_ = labels.get(i)
            if sp_ != cur or i in paras:
                lines.append(f"\n**{names.get(sp_, f'Speaker {sp_}')}** ({args.start + words[i]['s']:.1f}s): ")
                cur = sp_
            lines.append(words[i]["w"] + " ")
        open(args.out, "w").write("".join(lines).strip() + "\n")
    if args.out:
        json.dump({"start": args.start, "me": config.get("me"), "words": [dict(words[i], spk=labels.get(i), para=i in paras, me=mes.get(i), filled=i in fills, label_at=round(t_label[i] * sp, 2) if i in t_label else None, word_at=round(t_word[i] * sp, 2)) for i in sorted(words)],
                   "names": names, "events": extra}, open(args.out.rsplit(".", 1)[0] + ".json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("start", type=float); ap.add_argument("end", type=float)
    ap.add_argument("--speed", type=float, default=1.0); ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--out")
    ap.add_argument("--only-me", action="store_true", help="--out md = only the primed voice's words (paragraph per turn)")
    asyncio.run(run(ap.parse_args()))
