"""Combined exporter: readable transcript of the ENTIRE 91-min recording
from the adaptive-interval ledger.

- interval headers with chunk-namespaced speaker IDs (no global identity
  claims)
- gap status per interval (success / unresolved / superseded / halted)
- uses the REAL transcript paths recorded in the ledger (adopted pilot
  included via its prior-run path — never a placeholder)
- stats-only; no raw text is logged to the console
- output is private (gitignored test-ot-* name)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adaptive_plan as ap  # noqa: E402
import adaptive_run as ar  # noqa: E402

ROOT = str(pathlib.Path(__file__).resolve().parents[2]) if "pathlib" in globals() else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "transcripts",
                   "test-ot-meeting-nemotron30b-bf16-speakers-adaptive-combined.md")
SEAM_NOTES = os.path.join(HERE, "seam_notes.json")
LEDGER = os.path.join(HERE, "ledger.jsonl")
DECODE = os.path.join(HERE, "audio", "decode_state.json")


def read_body(path: str) -> str:
    """Read a transcript .md, stripping its harness header (up to '---')."""
    with open(path) as f:
        text = f.read()
    if "\n---\n" in text:
        return text.split("\n---\n", 1)[1].strip()
    return text.strip()


def fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


def resolve_word_count(e: dict, a: float, b: float) -> int:
    """Resolve an interval's word count from the ledger, falling back to
    the real meta file when the ledger field is missing (e.g. adopted
    pilot whose stats pre-dated the ledger fields). Returns 0 if
    unresolvable."""
    wc = e.get("word_count")
    if wc is not None:
        return wc
    # fallback: read from the real meta file
    meta_path = e.get("meta")
    if not meta_path:
        meta_path = _resolve_meta_path(e)
    if meta_path and os.path.exists(meta_path):
        with open(meta_path) as f:
            m = json.load(f)
        return m.get("word_count") or 0
    return 0


def _resolve_meta_path(e: dict) -> str:
    """Resolve the meta file path for a ledger entry, handling the
    adopted-pilot case where the ledger entry has meta=None but the
    source is 'adopted-pilot' (the pilot files use the pilot naming
    convention, not the adaptive label convention)."""
    import run_pipeline
    base = run_pipeline.BASE
    if e.get("source") == "adopted-pilot":
        # pilot files: {BASE}pilot-meta.json (not {BASE}{label}-meta.json)
        return os.path.join(ar.TRANSCRIPTS, f"{base}pilot-meta.json")
    return os.path.join(ar.TRANSCRIPTS, f"{base}-{e['label']}-meta.json")


def _resolve_transcript_path(e: dict) -> str:
    """Resolve the transcript file path for a ledger entry, handling the
    adopted-pilot case."""
    import run_pipeline
    base = run_pipeline.BASE
    if e.get("source") == "adopted-pilot":
        return os.path.join(ar.TRANSCRIPTS, f"{base}pilot.md")
    return os.path.join(ar.TRANSCRIPTS, f"{base}-{e['label']}.md")


def build_combined(ledger: dict, total_samples: int, rate: int) -> str:
    entries = sorted(ledger.values(),
                     key=lambda e: e.get("start_s", 0))
    lines = []
    lines.append(
        "# Combined speaker-attributed transcript — adaptive 5-min grid")
    lines.append("")
    lines.append("- source: sample-meeting.m4a "
                 f"({total_samples / rate:.1f} s, 16 kHz mono)")
    lines.append("- model: Nemotron 3.5 Transcribe 30B-A4B BF16, local MPS")
    lines.append("- speaker tags are model-emitted, CHUNK-LOCAL only "
                 "(`spk:<chunk>:<n>`); NO cross-chunk identity matching; "
                 "not a diarization claim")
    lines.append("- word timestamps are NOT available (model untimed); "
                 "interval boundaries are input-sample boundaries only")
    n_success = sum(1 for e in entries if e["status"] == "success")
    n_unres = sum(1 for e in entries if e["status"] == "unresolved")
    n_sup = sum(1 for e in entries if e["status"] == "superseded")
    n_halt = sum(1 for e in entries if e["status"] == "halted")
    # aggregate word count: resolve each interval's word count via
    # ledger first, meta fallback second (covers adopted pilot whose
    # ledger entry has word_count=None)
    total_words = sum(resolve_word_count(e, e.get("start_s", 0.0),
                                         e.get("end_s", 0.0))
                      for e in entries if e["status"] == "success")
    dur_min = (total_samples / rate) / 60.0
    lines.append(f"- coverage: {n_success} successful intervals, "
                 f"{n_unres} unresolved, {n_sup} superseded (split), "
                 f"{n_halt} halted; {total_words} words total "
                 f"({total_words / dur_min:.1f} wpm overall)")
    lines.append("- NO human accuracy validation has been performed; "
                 "treat all content as unverified model output")
    lines.append("")

    # seam notes (if available)
    seams = {}
    if os.path.exists(SEAM_NOTES):
        with open(SEAM_NOTES) as f:
            seams = json.load(f)

    for e in entries:
        label = e["label"]
        a = e.get("start_s", 0.0)
        b = e.get("end_s", 0.0)
        status = e["status"]
        chunk = label  # chunk namespace = full label (unique)
        lines.append(f"## [{status.upper()}] {label}  "
                     f"({fmt_ts(a)}–{fmt_ts(b)}, {b - a:.0f} s)")
        if e.get("reason"):
            lines.append(f"- reason: {e['reason']}")
        if status in ("success", "superseded", "unresolved", "halted"):
            seam = seams.get(label, {})
            for side in ("seam_start", "seam_end"):
                sn = seam.get(side, {})
                if sn.get("present"):
                    cls = sn.get("classification", "?")
                    note = sn.get("note", "")
                    rms = sn.get("energy_rms")
                    lines.append(f"- seam ({side}, "
                                 f"{sn.get('quiet_point_s', 'n/a')}s quiet "
                                 f"point measured): {cls}"
                                 + (f" rms={rms}" if rms is not None else "")
                                 + (f" — {note}" if note else ""))
        if status != "success":
            if status == "unresolved":
                lines.append(f"- **GAP**: this range has no successful "
                             f"transcript (model failed at minimum "
                             f"interval length)")
            elif status == "superseded":
                lines.append("- output superseded by children "
                             f"({e.get('reason', '')})")
            elif status == "halted":
                lines.append(f"- HALTED: {e.get('error', '')}")
            lines.append("")
            continue
        # success: pull the REAL transcript body. The ledger records an
        # explicit path only when the driver itself adopted a prior run;
        # driver-run intervals carry their label, and run_label (via
        # run_pipeline.run_label) publishes the transcript as
        # {BASE}-{label}.md and meta as {BASE}-{label}-meta.json in
        # TRANSCRIPTS. Derived from the same BASE constant run_pipeline
        # uses — not a re-typed literal.
        tpath = e.get("transcript")
        if not tpath and e.get("label"):
            tpath = _resolve_transcript_path(e)
        if not tpath or not os.path.exists(tpath):
            lines.append(f"- **GAP**: transcript file missing ({tpath})")
            lines.append("")
            continue
        body = read_body(tpath)
        # namespace speaker tags: <spk:0> -> <spk:{chunk}:0>
        import re
        def _ns(m_):
            return f"<spk:{chunk}:{m_.group(1)}>"
        body_ns = re.sub(r"<spk:(\d+)>", _ns, body)
        wc = e.get("word_count")
        wpm = e.get("words_per_min")
        tags = e.get("speaker_tags") or {}
        # stats may be absent (e.g. adopted pilot whose meta pre-dated
        # the stats fields): read them from the REAL meta file, never
        # invent them
        if (wc is None or wpm is None or not tags):
            meta_path = e.get("meta") or _resolve_meta_path(e)
            if meta_path and os.path.exists(meta_path):
                with open(meta_path) as f:
                    m2 = json.load(f)
                if wc is None:
                    wc = m2.get("word_count")
                if wpm is None and wc and (b - a) > 0:
                    wpm = round(wc / ((b - a) / 60.0), 1)
                if not tags:
                    tags = m2.get("speaker_tags_per_part") or {}
        lines.append(f"- words: {wc}; {wpm} wpm"
                     + (" — LOW DENSITY (flagged, not assumed omitted)"
                        if e.get("low_density") else "")
                     + f"; tags: {tags}")
        lines.append("")
        lines.append(body_ns)
        lines.append("")
    return "\n".join(lines)


def main():
    with open(DECODE) as f:
        dec = json.load(f)
    ledger = ar.load_ledger()
    if not ledger:
        print("no ledger entries yet; run adaptive_run.py first",
              file=sys.stderr)
        sys.exit(1)
    text = build_combined(ledger, dec["boundaries_samples"][-1],
                          dec["rate"])
    # atomic write: write to temp, then os.replace (atomic on POSIX).
    # No unlink-before-write: os.replace atomically overwrites the
    # destination, so there is no window where OUT is missing.
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, OUT)
    print(f"combined transcript written: {OUT} "
          f"({len(ledger)} ledger entries, "
          f"{text.count(chr(10))} lines)")


if __name__ == "__main__":
    main()
