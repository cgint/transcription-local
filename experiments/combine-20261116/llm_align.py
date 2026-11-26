"""B2: LLM-based ALIGN (local llama-server). Prints stats only."""
import json
import pathlib
import re
import sys
import time
import urllib.request

import combine as c

URL = "http://127.0.0.1:8765/v1/chat/completions"
SETTINGS = {"temperature": 0, "seed": 20261116, "top_p": 1,
            "chat_template_kwargs": {"enable_thinking": False}}
PROMPT = (
    "You get two transcripts of the same meeting audio (German/English).\n"
    "TEXT A has speaker tags like <spk:0>, <spk:1>. TEXT B has better words but no tags.\n"
    "Task: output TEXT B with speaker tags inserted so that each part of TEXT B gets the "
    "speaker of the corresponding part of TEXT A. Insert a tag at the start and at every "
    "speaker change. Use exactly the tag numbers of TEXT A.\n"
    "Rules: do NOT change, add, remove, or reorder any word or punctuation of TEXT B. "
    "Output only the tagged TEXT B, nothing else.\n\n"
    "TEXT A:\n{a}\n\nTEXT B:\n{b}\n"
)
LOCAL = re.compile(r"<spk:[^>]*:(\d+)>")


def localize(tagged):
    return LOCAL.sub(r"<spk:\1>", tagged)


def parse_output(text, leaf):
    toks, labs, cur, pending = [], [], None, 0
    parts = re.split(r"<spk:(\d+)>", text)
    for k, part in enumerate(parts):
        if k % 2 == 1:
            cur = f"{leaf}:{part}"
            if pending:
                labs[-pending:] = [cur] * pending
                pending = 0
            continue
        for t in c.norm_tokens(part):
            toks.append(t)
            labs.append(cur)
            if cur is None:
                pending += 1
    return toks, labs


def spans_by_leaf(surface, labels):
    spans, k, cur = [], 0, None
    for w, toks in surface:
        leaf = c.leaf_of(labels[min(k, len(labels) - 1)]) if toks or cur is None else cur
        k += len(toks)
        if leaf != cur:
            spans.append((leaf, []))
            cur = leaf
        spans[-1][1].append((w, toks))
    return spans


def leaf_texts(a_text):
    """Tagged A body per leaf, in order (leaf = tag prefix)."""
    body = c.strip_meta(a_text)
    out = {}
    for m in re.finditer(r"(<spk:([^>]*):\d+>)([^<]*)", body):
        out.setdefault(m.group(2), []).append(m.group(1) + m.group(3).strip())
    return {k: localize(" ".join(v)) for k, v in out.items()}


def ask(a, b, max_tokens):
    body = dict(SETTINGS, messages=[{"role": "user", "content": PROMPT.format(a=a, b=b)}],
                max_tokens=max_tokens)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"], d["choices"][0].get("finish_reason"), d.get("usage", {})


PROMPT_SENT = (
    "You get two transcripts of the same meeting audio (German/English).\n"
    "TEXT A has speaker tags like <spk:0>, <spk:1>. TEXT B has better words but no tags; "
    "its sentences are numbered.\n"
    "Task: for every numbered sentence of TEXT B, give the speaker (tag number from TEXT A) "
    "who says the corresponding part in TEXT A.\n"
    "Output exactly one line per sentence: <sentence number><TAB><speaker number>. "
    "No other text.\n\n"
    "TEXT A:\n{a}\n\nTEXT B:\n{b}\n"
)


def sentences(surface):
    out, cur = [], []
    for k, (w, _) in enumerate(surface):
        cur.append(k)
        if re.search(r"[.?!]$", w):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def parse_sentence_labels(text, n, leaf):
    got = {}
    for m in re.finditer(r"^\s*(\d+)\s+(\d+)\s*$", text, re.M):
        got[int(m.group(1))] = f"{leaf}:{m.group(2)}"
    labs = [got.get(i + 1) for i in range(n)]
    missing = sum(1 for x in labs if x is None)
    prev = next((x for x in labs if x), f"{leaf}:?")
    for i, x in enumerate(labs):
        labs[i] = prev = x or prev
    return labs, missing


def ask_prompt(prompt, max_tokens):
    body = dict(SETTINGS, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"], d["choices"][0].get("finish_reason"), d.get("usage", {})
