"""Adaptive interval driver: 5-min grid over the ENTIRE decoded waveform,
recursive 150 s / 75 s splits on loop / non-EOS, fail-closed HALT on
resource failure.

Wiring (all through the existing fail-closed supervised path):
- each interval is ONE supervised `run_label` call (own model load, own
  RSS/swap/pressure/disk guards, preflight before launch)
- outputs are published under fresh `adaptive-*` labels (unique, never
  overwrite prior outputs); the model child is untouched
- the 5-min `pilot` interval (already EOS-complete in a prior run) is
  adopted from its meta as success — it is NOT re-run (single inference
  child at a time; no redundant 30B loads)
- part1's prior full run (low word density) is NOT reused: part1's range is
  re-covered by the 5-min grid (explicit instruction: part1 may be low /
  omitted; the ledger flags any resulting low-density intervals)

Halting rules (no retry of dangerous runs):
- supervisor kill (any resource breach or monitor failure) -> HALT
- preflight failure (disk / pressure / metric unavailable) -> HALT
- child rc != 0 -> HALT (incl. rc -9 = OOM kill)
- loop / truncated / failed-output -> split (depth < 2) or mark unresolved
  at min depth; siblings continue
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adaptive_plan import (MAX_NEW_TOKENS, MAX_DEPTH, MIN_INTERVAL_S,
                           ResourceFailure, Plan, interval_s, label_for,
                           is_split_eligible, stats_summary)
from run_pipeline import GATES, load_state, log, save_state, run_label, TRANSCRIPTS
from seam import classify_seam, nudge_to_quiet  # noqa: F401  (seam notes)

STATE_KEY = "adaptive"
LEDGER = os.path.join(HERE, "ledger.jsonl")
SEAM_NOTES = os.path.join(HERE, "seam_notes.json")
FULL_WAV = os.path.join(HERE, "audio", "full_16k.wav")
PILOT_LABEL = "pilot"


def read_pcm(path):
    """Read a 16-bit mono WAV into a list of int samples (for seam stats)."""
    import wave
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        data = w.readframes(w.getnframes())
    import array
    a = array.array("h")
    a.frombytes(data)
    return a


def append_ledger(entry: dict):
    with open(LEDGER, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def load_ledger() -> dict:
    out = {}
    if os.path.exists(LEDGER):
        with open(LEDGER) as f:
            for line in f:
                line = line.strip()
                if line:
                    e = json.loads(line)
                    out[e["label"]] = e
    return out


def adopted_success(label, meta_path, plan: Plan):
    """Build a run-style dict for an interval completed in a prior run.

    Fail-closed: raises ValueError when the prior run's metadata is not
    trustworthy (non-EOS finish, loop detected, missing/mismatched range or
    word count, missing transcript).
    """
    with open(meta_path) as f:
        meta = json.load(f)
    loop = bool((meta.get("loop_stats") or {}).get("loop_detected")
                or meta.get("status") == "loop")
    if meta.get("finish") != "eos" or loop:
        raise ValueError(f"adopted meta not trustworthy: finish="
                         f"{meta.get('finish')} loop={loop} ({meta_path})")
    if meta.get("start_s") is None or meta.get("end_s") is None:
        raise ValueError(f"adopted meta missing start_s/end_s: {meta_path}")
    if not meta.get("word_count"):
        raise ValueError(f"adopted meta missing/zero word_count: {meta_path}")
    # transcript must exist (stats-only meta is not sufficient)
    transcript = os.path.splitext(meta_path)[0] + ".md"
    if not os.path.exists(transcript):
        raise ValueError(f"adopted meta has no transcript: {transcript}")
    return {"status": "done", "meta": meta_path,
            "transcript": transcript, "loop_detected": loop,
            "meta_summary": meta, "adopted": True,
            "start_s": meta.get("start_s"), "end_s": meta.get("end_s")}


class AdaptiveDriver:
    """Bounded adaptive runner. One supervised inference child at a time."""

    def __init__(self, st: dict, plan: Plan, ledger: dict,
                 seam_audio=None, seam_rate: int = 16000):
        self.st = st
        self.plan = plan
        self.ledger = ledger
        self.seam_audio = seam_audio  # PCM16 samples or None (unmeasurable)
        self.seam_rate = seam_rate
        self.halted = None

    # ------------------------------------------------------------ seam notes

    def seam_note(self, node: dict) -> dict:
        s = node["a"] / self.seam_rate
        e = node["b"] / self.seam_rate
        note = {"label": node["label"], "start_s": round(s, 3),
                "end_s": round(e, 3),
                "seam_start": self._seam(s, node["a"] != 0),
                "seam_end": self._seam(e, node["b"] < self.plan.total_samples)}
        return note

    def _seam(self, t: float, exists: bool) -> dict:
        if not exists:
            return {"present": False, "classification": "boundary",
                    "note": "input boundary (no adjacent interval)"}
        if self.seam_audio is None:
            return {"present": True, "classification": "unmeasurable",
                    "note": "audio not loaded; seam uncertainty unmeasured"}
        return {"present": True,
                **classify_seam(self.seam_audio, self.seam_rate, t)}

    def save_seam_notes(self):
        notes = {l: self.ledger.get(l, {}).get("seam_note", {})
                 for l in self.plan.order}
        tmp = SEAM_NOTES + ".tmp"
        with open(tmp, "w") as f:
            json.dump(notes, f, indent=2)
        os.replace(tmp, SEAM_NOTES)

    # ------------------------------------------------------------ running

    def ensure_wav(self, node: dict) -> str:
        """Sample-accurate slice from full_16k.wav; resumable."""
        import wave
        dst = os.path.join(os.path.dirname(os.path.abspath(FULL_WAV)),
                           f"{node['label']}.wav")
        if os.path.exists(dst):
            return dst
        tmp = dst + ".tmp"
        with wave.open(FULL_WAV, "rb") as w_in, wave.open(tmp, "wb") as w_out:
            w_out.setnchannels(w_in.getnchannels())
            w_out.setsampwidth(w_in.getsampwidth())
            w_out.setframerate(w_in.getframerate())
            w_in.setpos(node["a"])
            remaining = node["b"] - node["a"]
            while remaining > 0:
                frames = w_in.readframes(min(1 << 20, remaining))
                if not frames:
                    break
                w_out.writeframes(frames)
                remaining -= len(frames) // 2
        os.replace(tmp, dst)
        return dst

    def run_interval(self, label: str) -> dict:
        """One supervised inference for a node. Returns run-style dict.

        Raises ResourceFailure on any guard/metric/preflight/OS failure:
        the driver must HALT (no retry).
        """
        node = self.plan.nodes[label]
        dur = interval_s(node["a"], node["b"], self.seam_rate)
        depth = node["depth"]
        # tokens scale with interval length: base table + proportional for
        # the final (clamped) interval if shorter than nominal
        nominal = {0: 300.0, 1: 150.0, 2: 75.0}[depth]
        tokens = MAX_NEW_TOKENS[nominal]
        if dur < nominal * 0.95:
            tokens = max(512, int(tokens * dur / nominal))
        wav = self.ensure_wav(node)
        r = run_label(label, wav, node["a"] / self.seam_rate,
                      node["b"] / self.seam_rate, self.st,
                      max_new_tokens=tokens)
        status = r["status"]
        if status in ("failed", "blocked"):
            err = r.get("error", "")
            if any(k in err for k in ("supervisor", "preflight", "exit",
                                      "SIGKILL", "Jestam", "blocked",
                                      "monitor", "rss", "swap", "pressure",
                                      "disk")):
                raise ResourceFailure(f"{label}: {err}")
            # generic child failure (crash, missing meta) -> also halt:
            # a non-loop, non-EOS failure whose cause is unknown is not
            # safe to recurse on
            raise ResourceFailure(f"{label}: {err or 'unknown child failure'}")
        meta = {}
        if r.get("meta") and os.path.exists(r["meta"]):
            with open(r["meta"]) as f:
                meta = json.load(f)
        # loop flag: on-disk meta (loop_stats or meta-level status) OR the
        # driver-visible loop_detected (covers live-stop runs whose finish
        # is reported as eos)
        loop = bool((meta.get("loop_stats") or {}).get("loop_detected")
                    or meta.get("status") == "loop"
                    or r.get("loop_detected"))
        summary = dict(r.get("meta_summary") or {})
        summary["loop_detected"] = loop
        if meta:
            summary.update(meta)
        return {"status": "done" if status == "done" else status,
                "meta": r.get("meta"), "meta_summary": summary,
                "loop_detected": bool(loop),
                "finish": summary.get("finish"),
                "wall_s": r.get("wall_s"),
                "start_s": node["a"] / self.seam_rate,
                "end_s": node["b"] / self.seam_rate}

    # ------------------------------------------------------------ main loop

    def adopt_pilot(self):
        """Adopt the prior pilot run as success for the first interval.

        Fail-closed: refuses (and lets the interval run for real) unless the
        prior meta is EOS, loop-free, range-matching [0, 300 s), has a
        word count, and its transcript exists. Returns True when the
        interval is already accounted (adopted now, previously, or settled
        by the driver itself).
        """
        meta = os.path.join(TRANSCRIPTS, f"test-ot-meeting-nemotron30b-bf16-speakers-{PILOT_LABEL}-meta.json")
        if not os.path.exists(meta):
            return False
        with open(meta) as f:
            m = json.load(f)
        # range must match the first base interval EXACTLY
        first = self.plan.order[0]
        n = self.plan.nodes[first]
        if (n["a"], n["b"]) != (0, 300 * self.seam_rate):
            return False
        if m.get("start_s") != 0.0 or m.get("end_s") != 300.0:
            return False
        if self.plan.nodes[first]["status"] != "pending":
            return True  # already accounted
        try:
            run = adopted_success(first, meta, self.plan)
        except ValueError as e:
            log(f"pilot adoption REFUSED (fail-closed): {e}; "
                f"first interval will run for real")
            return False
        self.plan.mark_success(first)
        m = run["meta_summary"]
        wc = m.get("word_count")
        wpm = round(wc / 5.0, 1) if wc else None
        self.ledger[first] = {"label": first, "depth": 0,
                              "start_s": 0.0, "end_s": 300.0,
                              "duration_s": 300.0,
                              "status": "success", "eos": True,
                              "source": "adopted-pilot",
                              "meta": meta,
                              "transcript": run["transcript"],
                              "word_count": wc, "words_per_min": wpm,
                              "low_density": bool(wpm is not None
                                                  and wpm < 40.0),
                              "speaker_tags": m.get("speaker_tags_per_part")
                              or {},
                              "distinct_labels": m.get("distinct_labels"),
                              "loop_detected": False,
                              "seam_note": self.seam_note(n),
                              "t": time.time()}
        append_ledger(self.ledger[first])
        self.st.setdefault(STATE_KEY, {})["adopted_pilot"] = True
        log(f"adopted pilot (prior EOS run, {wc} words, "
            f"{m.get('speaker_tags_per_part')}) as success for "
            f"{first}; NOT re-running")
        return True

    def process(self, label: str) -> None:
        """Run one pending node, then decide: success / split / unresolved / HALT."""
        node = self.plan.nodes[label]
        log(f"=== {label}: {interval_s(node['a'], node['b'], self.seam_rate):.1f}s "
            f"audio at depth {node['depth']} "
            f"({node['a']/self.seam_rate:.0f}s..{node['b']/self.seam_rate:.0f}s)")
        try:
            run = self.run_interval(label)
        except ResourceFailure as e:
            self.halted = str(e)
            self.ledger[label] = {"label": label, "depth": node["depth"],
                                  "status": "halted", "error": str(e),
                                  "seam_note": self.seam_note(node),
                                  "t": time.time()}
            append_ledger(self.ledger[label])
            self.st.setdefault(STATE_KEY, {})["halted"] = str(e)
            save_state(self.st)
            self.save_seam_notes()
            return

        self.st.setdefault(STATE_KEY, {})["last_run"] = \
            {k: run.get(k) for k in ("meta", "wall_s", "finish")
             if run.get(k) is not None}
        dur = interval_s(node["a"], node["b"], self.seam_rate)
        loop = run.get("loop_detected", False)
        wpm = None
        m = run.get("meta_summary") or {}
        wc = m.get("word_count")
        if wc is None and run.get("meta") and os.path.exists(run["meta"]):
            with open(run["meta"]) as f:
                wc = json.load(f).get("word_count")
        if wc is not None and dur > 0:
            wpm = round(wc / (dur / 60.0), 1)

        if run["status"] == "done" and not loop:
            self.plan.mark_success(label)
            self.ledger[label] = {
                "label": label, "depth": node["depth"], "parent": node["parent"],
                "start_s": run["start_s"], "end_s": run["end_s"],
                "duration_s": round(dur, 3),
                "status": "success", "eos": run.get("finish") == "eos",
                "loop_detected": False,
                "word_count": wc, "words_per_min": wpm,
                "low_density": bool(wpm is not None and wpm < 40.0),
                "speaker_tags": (m.get("speaker_tags_per_part") or {}),
                "distinct_labels": m.get("distinct_labels"),
                "meta": run.get("meta"), "gen_s": m.get("gen_s"),
                "wall_s": run.get("wall_s"),
                "seam_note": self.seam_note(node), "t": time.time()}
            append_ledger(self.ledger[label])
            log(f"{label}: SUCCESS eos, words={m.get('word_count')} "
                f"({wpm} wpm); tags={m.get('speaker_tags_per_part')}")
            return

        # non-EOS or loop: split-eligible?
        if is_split_eligible({"status": run["status"], "loop_detected": loop}) \
                and node["depth"] < MAX_DEPTH:
            la, lb = self.plan.split(label)
            self.ledger[label] = {
                "label": label, "depth": node["depth"], "parent": node["parent"],
                "start_s": run["start_s"], "end_s": run["end_s"],
                "duration_s": round(dur, 3),
                "status": "superseded",
                "reason": f"loop={loop} finish={run.get('finish')}",
                "children": [la, lb],
                "word_count": m.get("word_count"),
                "loop_stats": m.get("loop_stats"),
                "rep_monitor": m.get("rep_monitor"),
                "seam_note": self.seam_note(node), "t": time.time()}
            append_ledger(self.ledger[label])
            log(f"{label}: SPLIT into {la} + {lb} "
                f"(loop={loop}, finish={run.get('finish')})")
            return

        # minimum depth (or not split-eligible): unresolved — siblings continue
        self.plan.mark_unresolved(label,
                                  f"loop={loop} finish={run.get('finish')}")
        self.ledger[label] = {
            "label": label, "depth": node["depth"], "parent": node["parent"],
            "start_s": run["start_s"], "end_s": run["end_s"],
            "duration_s": round(dur, 3),
            "status": "unresolved",
            "reason": f"loop={loop} finish={run.get('finish')} at min depth",
            "word_count": m.get("word_count"),
            "loop_stats": m.get("loop_stats"),
            "seam_note": self.seam_note(node), "t": time.time()}
        append_ledger(self.ledger[label])
        log(f"{label}: UNRESOLVED at min depth "
            f"(loop={loop}, finish={run.get('finish')}) — continuing others")

    def run(self):
        """Process all pending intervals (BFS order) until settled or HALT."""
        st_ad = self.st.setdefault(STATE_KEY, {})
        if st_ad.get("halted"):
            self.halted = st_ad["halted"]
        self.adopt_pilot()
        while True:
            if self.halted:
                break
            pend = self.plan.pending()
            if not pend:
                break
            self.process(pend[0])
            save_state(self.st)
            self.save_seam_notes()
        if self.halted:
            log(f"HALT: {self.halted}")
            log("NO RETRY of the failed run; experiment stopped. "
                "See ledger + PROJECT_OVERVIEW.")
            sys.exit(2)


def main():
    from run_pipeline import ensure_decode  # reuse decode state
    st = load_state()
    with open(os.path.join(HERE, "audio", "decode_state.json")) as f:
        dec = json.load(f)
    rate = dec["rate"]
    total = dec["boundaries_samples"][-1]
    plan = Plan(total, rate)
    ledger = load_ledger()
    # resume: restore settled statuses from ledger (deterministic labels)
    for l in plan.order:
        e = ledger.get(l)
        if not e:
            continue
        if e["status"] == "success":
            plan.nodes[l]["status"] = "success"
        elif e["status"] == "superseded" and e.get("children"):
            plan.nodes[l]["status"] = "superseded"
            # ensure children exist (they are created on first split;
            # a resumed ledger implies they were created — verify)
            for c in e["children"]:
                if c not in plan.nodes:
                    # children were planned with the same labels; reconstruct
                    # by re-splitting is impossible (parent settled) —
                    # this means the ledger and plan diverge: FAIL CLOSED
                    log(f"FATAL: ledger references unknown child {c}; "
                        f"refusing to resume (plan/ledger divergence)")
                    sys.exit(3)
        elif e["status"] in ("unresolved", "failed"):
            plan.nodes[l]["status"] = "unresolved" if e["status"] == "unresolved" else "failed"
        elif e["status"] == "halted":
            log(f"previous run HALTED at {l}: {e.get('error')}")
            log("not auto-resuming after a resource HALT — operator decision")
            sys.exit(2)
    log(f"plan: {len(plan.order)} base intervals; "
        f"pending={len(plan.pending())} (resumed from ledger)")
    log("NOTE: part1 range is re-covered by the 5-min grid (prior part1 was "
        "low-density 3195 words/30.5min; grid lets each 5-min slice settle "
        "individually and low-density slices are flagged, not assumed omitted)")
    audio = None
    try:
        audio = read_pcm(FULL_WAV)
        log(f"loaded {len(audio)} PCM samples for seam classification")
    except Exception as e:
        log(f"seam audio unavailable ({e}); seams will be unmeasurable")
    drv = AdaptiveDriver(st, plan, ledger, seam_audio=audio, seam_rate=rate)
    drv.run()
    cov = plan.coverage()
    stats = stats_summary(plan)
    log(f"FINAL: {json.dumps(stats)}")
    log(f"coverage: success={cov['success_samples']/rate:.1f}s "
        f"gaps={cov['gap_samples']/rate:.1f}s of {cov['total_samples']/rate:.1f}s")
    if cov["gap_samples"] > 0:
        log("GAPS (unresolved ranges, seconds): "
            + ", ".join(f"{g['start_s']}-{g['end_s']}"
                        for g in cov["gap_ranges_s"]))
    log("adaptive run finished; combine with combine_adaptive.py")


if __name__ == "__main__":
    main()
