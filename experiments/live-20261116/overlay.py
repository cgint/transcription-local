"""Versioned correction overlays with provenance ("overhead-projector transparencies"). Pure logic, no I/O except the JSONL log.

Source layers (ASR words with ids/times, speakers, context) are never changed. Every LLM proposal becomes an
append-only record; the display *projects* the latest applied state onto the source words.
Used identically by the live server (corrector.py) and the replay evaluation (eval_llm.py).
Rules: docs/live-lanes.md → "LLM correction overlays — decision rules".
"""
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz.distance import Indel

PROMPT_VER = "p1"


@dataclass
class Params:
    window_s: float | None = 150.0   # live: only words that started within the last N s may be changed (None = whole text)
    prompt_s: float = 30.0           # words of the last N s are shown to the LLM
    edit_lag_s: float = 2.0          # words ending less than N s before "now" are shown but not editable yet (None-window: set 0)
    max_span: int = 3                # source words per proposal
    max_new: int = 4                 # words in the replacement
    guard: float = 0.60              # letters-only similarity between old and new
    step_s: float = 10.0             # audio seconds between LLM runs


def norm_text(s):
    """Letters+digits only, casefold, umlaut-folded, no spaces: the form the guard compares."""
    s = s.casefold().replace("ß", "ss").replace("ä", "a").replace("ö", "o").replace("ü", "u")
    return re.sub(r"[\W_]+", "", s)


def similarity(a, b):
    return Indel.normalized_similarity(norm_text(a), norm_text(b))


def _wmap(words):
    return {w["id"]: w for w in words}


class Overlay:
    """Append-only record list (+ optional JSONL file) and its folded state."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.records = []
        self.active = {}      # seq -> applied record that is still the latest for all its words' ... (not superseded)
        self.shown = {}       # word id -> ("rec", seq, index in record) or absent (= source)
        self.chain = {}       # word id -> list of normalised displayed values over time (source = "")
        self.seq = 0
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    # --- persistence ---
    @classmethod
    def load(cls, path):
        o = cls(None)
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                o.records.append(rec)
                o.seq = max(o.seq, rec["seq"])
                if rec["status"] == "applied":
                    o._apply(rec)
        o.path = Path(path)
        return o

    def _append(self, rec):
        self.seq += 1
        rec["seq"] = self.seq
        rec["ts"] = round(time.time(), 3)
        self.records.append(rec)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if rec["status"] == "applied":
            self._apply(rec)
        return rec

    # --- folding ---
    def _touch(self, wid, value):
        ch = self.chain.setdefault(wid, [""])
        if ch[-1] != value:
            ch.append(value)

    def _apply(self, rec):
        ids = set(rec["ids"])
        for seq in [s for s, r in self.active.items() if ids & set(r["ids"])]:
            old = self.active.pop(seq)              # a newer record replaces the older one completely
            for i in old["ids"]:
                if i not in ids:
                    self.shown.pop(i, None)
                    self._touch(i, "")
        self.active[rec["seq"]] = rec
        for k, i in enumerate(rec["ids"]):
            if rec.get("kind") == "revert":
                self.shown.pop(i, None)
                self._touch(i, "")
            else:
                self.shown[i] = (rec["seq"], k)
                self._touch(i, norm_text(rec["new"]) if k == 0 else "∅")

    def version_for(self, ids):
        s = set(ids)
        return 1 + sum(1 for r in self.records if r["status"] == "applied" and s & set(r["ids"]))

    def view(self, words):
        """Per source word: displayed text (latest state projected), original, flags."""
        out = []
        for w in words:
            wid = w["id"]
            st = self.shown.get(wid)
            ch = self.chain.get(wid, [""])
            v = {"id": wid, "orig": w["w"], "text": w["w"], "corrected": False, "elided": False,
                 "version": 0, "disputed": len(ch) != len(set(ch)), "rec": None}
            if st:
                rec = self.active[st[0]]
                v.update(corrected=True, elided=st[1] > 0, text=rec["new"] if st[1] == 0 else "", rec=rec["seq"], version=rec["version"])
            else:
                last = next((r for r in reversed(self.records) if r["status"] == "applied" and wid in r["ids"]), None)
                if last:
                    v["version"] = last["version"]
            out.append(v)
        return out

    def text(self, words):
        return " ".join(v["text"] for v in self.view(words) if v["text"])

    def history(self, wid):
        """All records (applied or rejected) that touched this word, oldest first."""
        return [r for r in self.records if wid in r["ids"]]

    # --- proposals ---
    def consider(self, prop, words, now, params, run, model, prompt_ver, ctx=None, note=None):
        """Validate one LLM proposal against the source words and the constraints; log it (applied or rejected)."""
        wm = _wmap(words) if not isinstance(words, dict) else words
        rec = {"run": run, "model": model, "prompt_ver": prompt_ver, "ids": [], "t0": None, "t1": None,
               "old": "", "new": str(prop.get("new", "")).strip(), "ctx": ctx, "now": round(now, 2),
               "status": "rejected", "reason": "", "kind": "replace", "version": 0}
        if note:
            rec["note"] = note
        ids = prop.get("ids") or []
        rec["ids"] = [i for i in ids if isinstance(i, int)]
        reason = self._check(prop, rec, wm, now, params)
        if reason:
            rec["reason"] = reason
            return self._append(rec)
        rec["status"], rec["reason"] = "applied", ""
        rec["version"] = self.version_for(rec["ids"])
        return self._append(rec)

    def _check(self, prop, rec, wm, now, p):
        ids = rec["ids"]
        if not ids:
            return "no_ids"
        if any(i not in wm for i in ids):
            return "unknown_id"
        if len(ids) > p.max_span:
            return "too_long"
        if any(b != a + 1 for a, b in zip(ids, ids[1:])):
            return "not_contiguous"
        src = [wm[i] for i in ids]
        rec["t0"], rec["t1"] = src[0]["s"], src[-1]["e"]
        rec["old"] = " ".join(w["w"] for w in src)
        if any(w.get("spk") is None or w["spk"] == -1 for w in src):
            return "background"
        if p.window_s is not None and any(w["s"] < now - p.window_s for w in src):
            return "outside_window"
        if any(w["e"] > now - p.edit_lag_s for w in src):
            return "too_recent"
        new = rec["new"]
        if not norm_text(new):
            return "empty"
        if len(new.split()) > p.max_new:
            return "too_long_new"
        if "old" in prop and norm_text(str(prop["old"])) != norm_text(rec["old"]):
            return "old_mismatch"
        active_same = [r for r in self.active.values() if r["ids"] == ids]
        if norm_text(new) == norm_text(rec["old"]):
            if not active_same and not any(set(ids) & set(r["ids"]) for r in self.active.values()):
                return "noop"
            rec["kind"] = "revert"
            return ""
        if active_same and norm_text(active_same[0]["new"]) == norm_text(new):
            return "unchanged"
        if similarity(rec["old"], new) < p.guard:
            return "similarity"
        return ""


# ---------------------------------------------------------------- context, prompt, parsing

class Context:
    """Topic context: a term list or a document. A long document is reduced to the paragraphs that overlap the window."""

    def __init__(self, name, text):
        self.name, self.text = name, text.strip()
        self.sha = hashlib.sha1(text.encode()).hexdigest()[:8]

    @staticmethod
    def _tokens(s):
        return {t for t in re.findall(r"\w+", s.casefold()) if len(t) >= 4}

    def excerpt_for(self, window_text, budget=1500):
        t = self.text
        if len(t) <= budget:
            return t
        paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        want = self._tokens(window_text)
        ranked = sorted(paras, key=lambda p: -len(self._tokens(p) & want))
        out, size = [], 0
        for p in ranked:
            if not (self._tokens(p) & want):
                break
            if size + len(p) + 2 > budget:
                p = p[:max(0, budget - size - 2)]
                if not p:
                    break
            out.append(p)
            size += len(p) + 2
            if size >= budget:
                break
        return "\n\n".join(out)[:budget]

    def hits(self, new_text, limit=3):
        n = norm_text(new_text)
        toks = {t for t in re.findall(r"\w+", new_text.casefold()) if len(t) >= 4}
        out = []
        for line in self.text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if (len(line) <= 80 and norm_text(line) and norm_text(line) in n) or (len(line) > 80 and toks & self._tokens(line)):
                out.append(line[:160])
            if len(out) >= limit:
                break
        return out


SYSTEM = """Du bist ein vorsichtiger Korrektor für automatisch erkannte Transkripte (Spracherkennung) von Besprechungen. Die Sprecher sprechen Deutsch (Österreich, teils Dialekt) mit englischen Fachbegriffen.

Aufgabe: Finde nur KLARE Erkennungsfehler: ein Wort oder eine kurze Wortgruppe wurde offensichtlich falsch gehört (klingt oder schreibt sich ähnlich wie das richtige) und lässt sich aus dem Zusammenhang oder dem Begriffsverzeichnis eindeutig verbessern.

Regeln:
- Ändere NICHT: Dialekt und Umgangssprache (z. B. "hab", "ned", "gell", "wos", "nachad", "i bin") — nicht ins Hochdeutsche übersetzen. Ändere keinen Satzbau, Stil, keine Füllwörter, keine Groß-/Kleinschreibung, keine Zeichensetzung.
- Eine Korrektur ersetzt 1–3 aufeinanderfolgende Wörter (nach ihren ids) durch höchstens 4 Wörter, die ähnlich klingen oder geschrieben werden.
- Ändere nur, wenn das erkannte Wort im Satz keinen Sinn ergibt (Nichtwort, Verhörer, falsch erkannter Eigen-/Fachname). Ein gültiges, sinnvolles Wort bleibt — auch wenn ein anderes besser klingen würde: keine Synonyme, keine Übersetzung (Deutsch ↔ Englisch), keine Grammatik- oder Stilverbesserung.
- Gib nur Einträge zurück, bei denen "new" sich von "old" unterscheidet. Wiederhole keine bestehenden Korrekturen unverändert.
- Typische FALSCHE Änderungen, die du unterlassen musst: "Verlauf" → "History" (Übersetzung), "darüber" → "daraufhin" (anderes gültiges Wort), "Liste" → "Tabelle" (Synonym).
- Im Zweifel nichts ändern. Eine leere Liste ist eine normale, oft richtige Antwort.
- "old" ist der Text der Quellwörter genau wie angezeigt.
- "Bisherige Korrekturen" sind frühere Vorschläge für diese Stelle. Ändere sie nur, wenn du jetzt deutlich sicherer bist ("new" = neue Fassung; "new" = der Originaltext nimmt sie zurück).
- Ändere nur Wörter, die als änderbar angegeben sind.

Beispiel (erfunden):
Eingabe: S0: 3|wir 4|setzen 5|dafür 6|Kwen 7|drei 8|ein 9|weil 10|es 11|schnell 12|ist
Antwort: {"corrections":[{"ids":[6,7],"old":"Kwen drei","new":"Qwen 3"}]}
Eingabe: S1: 20|i 21|hab 22|des 23|ned 24|gwusst 25|ehrlich
Antwort: {"corrections":[]}

Antworte NUR mit JSON in genau diesem Format: {"corrections":[{"ids":[…],"old":"…","new":"…"}]}"""


def build_messages(words, overlay, now, params, context):
    """(messages, info) for one LLM run, or (None, info) when nothing is editable yet."""
    shown = [w for w in words if w.get("spk") is not None and w["spk"] != -1 and w["e"] <= now and w["s"] >= now - params.prompt_s]
    lim = now - params.edit_lag_s
    low = (now - params.window_s) if params.window_s is not None else -1e9
    editable = [w["id"] for w in shown if w["e"] <= lim and w["s"] >= low]
    info = {"ids": [w["id"] for w in shown], "editable_max": max(editable) if editable else None, "ctx": None}
    if not editable:
        return None, info
    lines, cur, buf = [], None, []
    for w in shown:
        if w["spk"] != cur:
            if buf:
                lines.append(f"S{cur}: " + " ".join(buf))
            cur, buf = w["spk"], []
        buf.append(f"{w['id']}|{w['w']}")
    if buf:
        lines.append(f"S{cur}: " + " ".join(buf))
    transcript = "\n".join(lines)
    parts = []
    if context is not None:
        ex = context.excerpt_for(transcript)
        if ex:
            parts.append("Begriffsverzeichnis / Kontext (richtige Schreibweisen):\n" + ex)
            info["ctx"] = {"name": context.name, "sha": context.sha}
    parts.append("Transkript (id|Wort), nach Sprecher:\n" + transcript)
    parts.append(f"Änderbar sind nur Wörter bis id {max(editable)} (und ab id {min(editable)}).")
    cur_lines = []
    sh = set(info["ids"])
    for r in overlay.active.values():
        if set(r["ids"]) & sh and r.get("kind") != "revert":
            cur_lines.append(f'ids {r["ids"][0]}–{r["ids"][-1]}: "{r["old"]}" → "{r["new"]}" (Version {r["version"]})')
    parts.append("Bisherige Korrekturen:\n" + ("\n".join(cur_lines) if cur_lines else "keine"))
    parts.append('Gib die Korrekturen als JSON zurück.')
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}], info


def parse_response(text):
    """(proposals, parse_ok). Lenient about fences/extra text, strict about the fields."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return [], False
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return [], False
    items = obj.get("corrections") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return [], False
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        ids = it.get("ids", it.get("id"))
        if isinstance(ids, int):
            ids = [ids]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids) or not isinstance(it.get("new"), str):
            continue
        p = {"ids": ids, "new": it["new"]}
        if isinstance(it.get("old"), str):
            p["old"] = it["old"]
        out.append(p)
    return out, True
