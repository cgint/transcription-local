"""Tests for combine_adaptive.py — no-clobber of run outputs, pilot
inclusion via its real path, gap/loop/seam annotations, no invented timing.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import combine_adaptive as ca  # noqa: E402


def make_ledger(tmp_path, monkeypatch, **entries):
    """Write a ledger.jsonl + matching transcripts in tmp_path."""
    ledger = {}
    for label, kw in entries.items():
        base = {"label": label, "status": "success",
                "start_s": 0.0, "end_s": 300.0, "depth": 0,
                "word_count": 100, "words_per_min": 20.0,
                "speaker_tags": {"spk:0": 10}, "eos": True}
        base.update(kw)
        if base["status"] == "success":
            # REAL naming convention (run_pipeline.run_label publishes
            # these): {BASE}-{label}.md / {BASE}-{label}-meta.json.
            # Monkeypatch run_pipeline.BASE so fixtures match the
            # convention without importing the real transcripts dir.
            import run_pipeline
            monkeypatch.setattr(run_pipeline, "BASE", "")
            meta = tmp_path / f"{label}-meta.json"
            meta.write_text(json.dumps(base))
            tpath = tmp_path / f"{label}.md"
            tpath.write_text(
                "# header\n- label: x\n\n---\n\n<spk:0> hello "
                "<spk:1> world\n")
            base["meta"] = str(meta)
            base["transcript"] = str(tpath)
        ledger[label] = base
    with open(tmp_path / "ledger.jsonl", "w") as f:
        for v in ledger.values():
            f.write(json.dumps(v) + "\n")
    return ledger


def test_combined_includes_pilot_via_real_path(tmp_path, monkeypatch):
    """The adopted pilot must appear with its REAL prior-run transcript."""
    pilot_md = tmp_path / "test-ot-meeting-nemotron30b-bf16-speakers-pilot.md"
    pilot_md.write_text("# pilot header\n\n---\n\n<spk:0> pilot text "
                        "<spk:1> more\n")
    pilot_meta = tmp_path / "test-ot-meeting-nemotron30b-bf16-speakers-pilot-meta.json"
    pilot_meta.write_text(json.dumps({
        "label": "adaptive-a0-b4800000", "status": "success",
        "start_s": 0.0, "end_s": 300.0, "depth": 0,
        "word_count": 939, "words_per_min": 187.8,
        "speaker_tags": {"spk:0": 28, "spk:1": 27}, "eos": True,
        "source": "adopted-pilot"}))
    ledger = {
        "adaptive-a0-b4800000": {
            "label": "adaptive-a0-b4800000", "status": "success",
            "start_s": 0.0, "end_s": 300.0, "depth": 0,
            "word_count": 939, "words_per_min": 187.8,
            "speaker_tags": {"spk:0": 28, "spk:1": 27}, "eos": True,
            "source": "adopted-pilot",
            "transcript": str(pilot_md),
            "meta": str(pilot_meta)},
    }
    with open(tmp_path / "ledger.jsonl", "w") as f:
        f.write(json.dumps(ledger["adaptive-a0-b4800000"]) + "\n")
    monkeypatch.setattr(ca, "LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(ca, "SEAM_NOTES", str(tmp_path / "seams.json"))
    text = ca.build_combined(ledger, 4800000, 16000)
    # pilot body text is present, namespaced to the pilot chunk
    assert "<spk:adaptive-a0-b4800000:0> pilot text" in text.replace("\n", " ")
    assert "<spk:adaptive-a0-b4800000:1> more" in text.replace("\n", " ")
    # pilot header marker (adopted-pilot provenance) is visible
    assert "SUCCESS" in text
    # no invented timestamps: only input-sample boundaries appear
    assert "00:00" in text and "05:00" in text


def test_combined_marks_gaps_and_halted(tmp_path, monkeypatch):
    ledger = make_ledger(
        tmp_path, monkeypatch,
        **{"a1": {"label": "a1", "start_s": 0.0, "end_s": 300.0},
           "a2": {"label": "a2", "status": "unresolved",
                  "start_s": 300.0, "end_s": 375.0,
                  "reason": "loop=True finish=other at min depth"},
           "a3": {"label": "a3", "status": "superseded",
                  "start_s": 375.0, "end_s": 600.0,
                  "reason": "loop=False finish=max_tokens"},
           "a4": {"label": "a4", "status": "halted",
                  "start_s": 600.0, "end_s": 900.0,
                  "error": "supervisor: rss breach"}})
    monkeypatch.setattr(ca, "LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(ca, "SEAM_NOTES", str(tmp_path / "seams.json"))
    text = ca.build_combined(ledger, 900 * 16000, 16000)
    assert "GAP" in text  # unresolved range flagged
    assert "superseded by children" in text
    assert "HALTED" in text
    assert "supervisor: rss breach" in text


def test_combined_namespaces_tags_per_chunk(tmp_path, monkeypatch):
    """Two chunks both using <spk:0> must NOT be merged: namespaces
    differ, so no cross-chunk identity is implied."""
    l1 = {"label": "c1", "status": "success", "start_s": 0.0,
          "end_s": 300.0, "depth": 0, "word_count": 10,
          "speaker_tags": {"spk:0": 5}}
    l2 = {"label": "c2", "status": "success", "start_s": 300.0,
          "end_s": 600.0, "depth": 0, "word_count": 10,
          "speaker_tags": {"spk:0": 5}}
    ledger = make_ledger(tmp_path, monkeypatch, c1=l1, c2=l2)
    monkeypatch.setattr(ca, "LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(ca, "SEAM_NOTES", str(tmp_path / "seams.json"))
    text = ca.build_combined(ledger, 600 * 16000, 16000)
    assert "<spk:c1:0>" in text
    assert "<spk:c2:0>" in text
    # both chunks contain the fixture's spk:1 line, each in its OWN
    # namespace — no cross-chunk identity
    assert "<spk:c1:1> world" in text
    assert "<spk:c2:1> world" in text
    # a bare, un-namespaced tag must never leak into the output
    import re
    assert not re.search(r"<spk:\d+>", text)


def test_combined_no_invented_timestamps(tmp_path, monkeypatch):
    """Every time marker in the output must be a format derivable from
    input-sample boundaries (mm:ss of start_s/end_s) — no word-level
    timestamps exist, so none may be invented."""
    l1 = {"label": "c1", "status": "success", "start_s": 0.0,
          "end_s": 300.0, "depth": 0, "word_count": 10,
          "speaker_tags": {"spk:0": 5}}
    ledger = make_ledger(tmp_path, monkeypatch, c1=l1)
    monkeypatch.setattr(ca, "LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(ca, "SEAM_NOTES", str(tmp_path / "seams.json"))
    text = ca.build_combined(ledger, 300 * 16000, 16000)
    # only 00:00 and 05:00 may appear (input boundaries)
    import re
    stamps = set(re.findall(r"\b\d{2}:\d{2}\b", text))
    assert stamps <= {"00:00", "05:00"}, f"unexpected stamps: {stamps}"


def test_combined_flags_low_density(tmp_path, monkeypatch):
    l1 = {"label": "c1", "status": "success", "start_s": 0.0,
          "end_s": 300.0, "depth": 0, "word_count": 150,
          "words_per_min": 30.0, "low_density": True,
          "speaker_tags": {"spk:0": 5}}
    ledger = make_ledger(tmp_path, monkeypatch, c1=l1)
    monkeypatch.setattr(ca, "LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(ca, "SEAM_NOTES", str(tmp_path / "seams.json"))
    text = ca.build_combined(ledger, 300 * 16000, 16000)
    flat = text.replace("\n", " ")
    assert "LOW DENSITY" in flat
    assert "flagged, not assumed omitted" in flat


def test_read_body_strips_header(tmp_path):
    p = tmp_path / "t.md"
    p.write_text("# hdr\n- x\n\n---\n\nbody text here\n")
    assert ca.read_body(str(p)) == "body text here"
    p2 = tmp_path / "n.md"
    p2.write_text("no header here")
    assert ca.read_body(str(p2)) == "no header here"


def test_combined_fills_stats_from_real_meta(tmp_path, monkeypatch):
    """A ledger entry without stats (e.g. adopted pilot) gets its stats
    from the REAL meta file — never invented."""
    meta = tmp_path / "pilot-meta.json"
    meta.write_text(json.dumps({"word_count": 939, "finish": "eos",
                                "speaker_tags_per_part": {
                                    "spk:0": 28, "spk:1": 27}}))
    tpath = tmp_path / "pilot.md"
    tpath.write_text("# h\n\n---\n\n<spk:0> pilot words here\n")
    l1 = {"label": "pilot", "status": "success", "start_s": 0.0,
          "end_s": 300.0, "depth": 0, "word_count": None,
          "words_per_min": None, "speaker_tags": {},
          "transcript": str(tpath), "meta": str(meta)}
    with open(tmp_path / "ledger.jsonl", "w") as f:
        f.write(json.dumps(l1) + "\n")
    monkeypatch.setattr(ca, "LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(ca, "SEAM_NOTES", str(tmp_path / "seams.json"))
    text = ca.build_combined({"pilot": l1}, 300 * 16000, 16000)
    flat = text.replace("\n", " ")
    # 939 words / 5 min = 187.8 wpm — derived from real meta
    assert "words: 939" in flat
    assert "187.8 wpm" in flat
    assert "'spk:0': 28" in flat or '"spk:0": 28' in flat
    assert "<spk:pilot:0> pilot words here" in flat


def test_combined_missing_transcript_is_honest_gap(tmp_path, monkeypatch):
    l1 = {"label": "c1", "status": "success", "start_s": 0.0,
          "end_s": 300.0, "depth": 0, "word_count": 10,
          "speaker_tags": {"spk:0": 5}, "transcript": str(tmp_path / "gone.md")}
    with open(tmp_path / "ledger.jsonl", "w") as f:
        f.write(json.dumps(l1) + "\n")
    monkeypatch.setattr(ca, "LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(ca, "SEAM_NOTES", str(tmp_path / "seams.json"))
    text = ca.build_combined({"c1": l1}, 300 * 16000, 16000)
    assert "GAP" in text
    assert "transcript file missing" in text


def test_resolve_word_count_from_meta_fallback(tmp_path, monkeypatch):
    """Aggregate must include the pilot's words when the ledger entry
    has word_count=None (adopted pilot) but the real meta file has
    the count. This is the 939-word bug: 15794 vs 16733."""
    import run_pipeline
    monkeypatch.setattr(run_pipeline, "BASE", "")

    # pilot: ledger entry missing word_count (None)
    pilot_meta = tmp_path / "pilot-meta.json"
    pilot_meta.write_text(json.dumps({"word_count": 939,
                                      "finish": "eos"}))
    pilot_md = tmp_path / "pilot.md"
    pilot_md.write_text("# h\n\n---\n\n<spk:0> pilot\n")
    # live interval: ledger entry has word_count
    live_meta = tmp_path / "live-meta.json"
    live_meta.write_text(json.dumps({"word_count": 500,
                                    "finish": "eos"}))
    live_md = tmp_path / "live.md"
    live_md.write_text("# h\n\n---\n\n<spk:0> live\n")

    pilot_entry = {"label": "pilot", "status": "success",
                   "start_s": 0.0, "end_s": 300.0, "depth": 0,
                   "word_count": None, "words_per_min": None,
                   "speaker_tags": {},
                   "transcript": str(pilot_md),
                   "meta": str(pilot_meta)}
    live_entry = {"label": "live", "status": "success",
                  "start_s": 300.0, "end_s": 600.0, "depth": 0,
                  "word_count": 500, "words_per_min": 100.0,
                  "speaker_tags": {"spk:0": 10},
                  "transcript": str(live_md),
                  "meta": str(live_meta)}

    ledger = {"pilot": pilot_entry, "live": live_entry}
    monkeypatch.setattr(ca, "SEAM_NOTES", str(tmp_path / "seams.json"))
    text = ca.build_combined(ledger, 600 * 16000, 16000)
    flat = text.replace("\n", " ")
    # aggregate must be 939 + 500 = 1439, NOT 500
    assert "1439 words total" in flat, \
        f"aggregate wrong: {flat[flat.find('coverage'):flat.find('coverage')+200]}"
    # per-section pilot line must also show 939 (meta fallback)
    assert "words: 939" in flat


def test_main_atomic_write_no_unlink(tmp_path, monkeypatch):
    """main() must NOT unlink the output before writing. os.replace is
    atomic; an unlink creates a data-loss window."""
    import run_pipeline
    monkeypatch.setattr(run_pipeline, "BASE", "")
    # create a fake OUT with sentinel content
    out_file = tmp_path / "combined.md"
    out_file.write_text("sentinel")
    monkeypatch.setattr(ca, "OUT", str(out_file))
    monkeypatch.setattr(ca, "DECODE", str(tmp_path / "decode.json"))
    (tmp_path / "decode.json").write_text(json.dumps(
        {"boundaries_samples": [0, 300 * 16000], "rate": 16000}))
    monkeypatch.setattr(ca, "LEDGER", str(tmp_path / "ledger.jsonl"))
    (tmp_path / "ledger.jsonl").write_text("")  # empty ledger
    # main() should exit(1) on empty ledger, but if we bypass that,
    # the key assertion is: OUT still exists after any code path
    # that doesn't call os.unlink.
    # We can't easily call main() with a valid ledger in tmp_path
    # without more fixtures, so we verify the source code instead:
    import inspect
    src = inspect.getsource(ca.main)
    assert "os.unlink" not in src, \
        "main() still contains os.unlink — data-loss window"
