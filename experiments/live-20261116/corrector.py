"""Async LLM correction worker: calls an OpenAI-compatible server (mlx_lm.server / llama-server) over HTTP, never on the MLX thread.

One `run_once` = one window: build prompt (overlay.py) -> LLM -> parse -> validate each proposal -> append to the overlay.
The live server and the replay evaluation (eval_llm.py) use exactly this class.
"""
import time
from collections import Counter

import aiohttp

import overlay as ov


class Corrector:
    def __init__(self, url, model, overlay, params=None, context=None, session=None, max_tokens=400, seed=20261118, enable_thinking=False):
        self.url = url.rstrip("/")
        self.model, self.overlay = model, overlay
        self.params = params or ov.Params()
        self.context = context
        self._session = session
        self.max_tokens, self.seed, self.enable_thinking = max_tokens, seed, enable_thinking
        self.run_no = 0
        self.stats = {"runs": 0, "parse_fail": 0, "proposed": 0, "applied": 0, "rejected": Counter(), "latency_s": [], "tokens": 0}

    async def _chat(self, messages):
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.max_tokens, "seed": self.seed,
                "chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
        s = self._session or aiohttp.ClientSession()
        try:
            async with s.post(f"{self.url}/chat/completions", json=body, timeout=aiohttp.ClientTimeout(total=120)) as r:
                r.raise_for_status()
                j = await r.json()
        finally:
            if self._session is None:
                await s.close()
        msg = j["choices"][0]["message"]
        return (msg.get("content") or ""), (j.get("usage") or {}).get("completion_tokens", 0)

    async def run_once(self, words, now):
        """One correction run at audio time `now`. Returns the records appended (applied and rejected)."""
        messages, info = ov.build_messages(words, self.overlay, now, self.params, self.context)
        if messages is None:
            return []
        self.run_no += 1
        t = time.time()
        text, ntok = await self._chat(messages)
        dt = time.time() - t
        props, ok = ov.parse_response(text)
        st = self.stats
        st["runs"] += 1
        st["latency_s"].append(round(dt, 2))
        st["tokens"] += ntok
        if not ok:
            st["parse_fail"] += 1
        wm = {w["id"]: w for w in words}
        recs = []
        for p in props:
            ctx = None
            if info["ctx"] and self.context is not None:
                ctx = dict(info["ctx"], hits=self.context.hits(p["new"]))
            rec = self.overlay.consider(p, wm, now, self.params, self.run_no, self.model, ov.PROMPT_VER, ctx=ctx)
            st["proposed"] += 1
            if rec["status"] == "applied":
                st["applied"] += 1
            else:
                st["rejected"][rec["reason"]] += 1
            recs.append(rec)
        return recs
