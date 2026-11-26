"""Model-free tests for the slice retry driver wiring (no model, no MPS).

Covers: the no-clobber guarantee (the failed part2 outputs are settled and the
retry labels can never target them), stop-on-loop behavior of the driver
contract, part3 scheduling, and sample-accurate slice writing.

The heavy inference module (infer_part) is stubbed in sys.modules before
importing run_slices so no torch/transformers import happens here.
"""
import json
import os
import sys
import types
import wave

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---- stub the heavy inference module BEFORE importing run_slices
stub = types.ModuleType("infer_part")
stub.is_mps_device = lambda d: str(d).startswith("mps")
sys.modules["infer_part"] = stub

import run_pipeline as _rp  # noqa: E402  (real supervised path, model-free)
import run_slices  # noqa: E402

DECODE = json.load(open(os.path.join(HERE, "audio", "decode_state.json")))
AUDIO = os.path.join(HERE, "audio")
TR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), "transcripts")


def _driver_stop_on_loop(sl, r):
    """The driver contract: return True when the chain must stop after `r`."""
    if r["status"] != "done":
        return True
    with open(r["meta"]) as f:
        meta = json.load(f)
    return bool(meta.get("loop_stats", {}).get("loop_detected"))


def test_existing_failed_part2_meta_is_settled_truncated():
    """Guard: the failed part2 meta is settled (truncated) — _write_meta would
    refuse to overwrite it, and run_label would skip it as 'published'."""
    meta = os.path.join(TR, "test-ot-meeting-nemotron30b-bf16-speakers-part2-meta.json")
    assert os.path.exists(meta), "part2 settled meta must exist (never overwritten)"
    with open(meta) as f:
        m = json.load(f)
    assert m.get("status") == "truncated"
    assert m.get("finish") == "max_tokens"


def test_failed_part2_outputs_never_targeted():
    """The retry driver's labels must never be the failed part2 name, so the
    existing part2 outputs can't be clobbered (atomic_write_unique raises)."""
    labels = [s["label"] for s in run_slices.plan_part2_slices(DECODE)]
    assert "part2" not in labels
    assert labels == ["part2-slice1", "part2-slice2", "part2-slice3"]
    assert run_slices.plan_part3_slice(DECODE)["label"] == "part3"


def test_part2_label_skipped_without_touching_outputs():
    """Real run_pipeline.run_label on the failed 'part2' label: must skip as
    published (no model launch), return the settled result, and leave the
    output files byte-identical."""
    md = os.path.join(TR, "test-ot-meeting-nemotron30b-bf16-speakers-part2.md")
    meta_p = os.path.join(TR, "test-ot-meeting-nemotron30b-bf16-speakers-part2-meta.json")
    before = (os.stat(md).st_mtime_ns, os.stat(meta_p).st_mtime_ns)
    b1, b2 = DECODE["boundaries_samples"][1:3]
    r = _rp.run_label("part2", os.path.join(AUDIO, "part_2.wav"),
                      b1 / 16000, b2 / 16000, {})
    assert r["status"] == "truncated"  # settled result, not re-run
    after = (os.stat(md).st_mtime_ns, os.stat(meta_p).st_mtime_ns)
    assert before == after, "settled part2 outputs must not be modified"


def test_run_slice_writes_exact_wav(tmp_path):
    wav = os.path.join(tmp_path, "part2-slice1.wav")
    sl = run_slices.plan_part2_slices(DECODE)[0]
    full = os.path.join(AUDIO, "full_16k.wav")
    run_slices.write_slice_wav(full, wav, sl["start_sample"], sl["end_sample"])
    with wave.open(wav, "rb") as w:
        assert w.getnframes() == sl["end_sample"] - sl["start_sample"]
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
    # resumable: existing file kept (no rewrite)
    mtime = os.path.getmtime(wav)
    run_slices.write_slice_wav(full, wav, sl["start_sample"], sl["end_sample"])
    assert os.path.getmtime(wav) == mtime


def test_stop_on_loop_contract_stops_chain():
    """Driver contract: a settled-but-loop-detected slice stops the chain
    before the next slice is launched; a clean slice does not."""
    clean = {"status": "done", "meta": _mk_meta(tmp_meta("clean"), loop=False)}
    looped = {"status": "done", "meta": _mk_meta(tmp_meta("looped"), loop=True)}
    assert _driver_stop_on_loop(None, clean) is False
    assert _driver_stop_on_loop(None, looped) is True
    assert _driver_stop_on_loop(None, {"status": "truncated", "meta": ""}) is True


def test_stop_on_loop_contract_simulated_chain():
    """Simulated chain over 3 slices with slice2 looped: slice3 is never
    launched and the chain reports where it stopped."""
    outcomes = {"part2-slice1": "done", "part2-slice2": "looped",
                "part2-slice3": "done"}
    launched, stopped_at = [], None
    for sl in run_slices.plan_part2_slices(DECODE):
        label = sl["label"]
        launched.append(label)
        r = {"status": "done",
             "meta": _mk_meta(tmp_meta(label), loop=(outcomes[label] == "looped"))}
        if _driver_stop_on_loop(sl, r):
            stopped_at = label
            break
    assert stopped_at == "part2-slice2"
    assert launched == ["part2-slice1", "part2-slice2"]
    assert "part2-slice3" not in launched


def test_infer_part_has_rep_monitor_and_loop_status():
    """Source-level contract (no torch import): infer_part wires the monitor,
    computes post-run loop stats, and never labels a loop run 'completed'."""
    src = open(os.path.join(HERE, "infer_part.py")).read()
    assert "RepMonitor" in src
    assert "analyze_text" in src
    assert '"loop"' in src  # status 'loop' for loop-detected output
    assert "stopping_criteria" in src
    # the loop status must take precedence over 'completed'
    assert src.find('"loop"') > src.find('"completed" if finish')


def test_infer_part_passes_full_inputs_to_generate():
    """Regression guard (2026-11-11 slice1 incident): the generate() call
    must receive the complete processor inputs (audio feature tensors), not
    just input_ids. Passing only input_ids silently dropped the audio and
    produced a 34-token silence transcript. Model-free AST check: the call
    must unpack a dict containing every key of `inputs`, and a fail-closed
    guard must refuse runs without audio keys."""
    import ast
    src = open(os.path.join(HERE, "infer_part.py")).read()
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)
             and n.func.attr == "generate"]
    assert len(calls) == 1, "exactly one generate() call expected"
    gen_call = calls[0]
    kw_names = [kw.arg for kw in gen_call.keywords if kw.arg]
    star_kwargs = [kw for kw in gen_call.keywords if kw.arg is None]
    assert star_kwargs, "generate must be called with **dict unpacking"
    assert "input_ids" not in kw_names, (
        "input_ids must not be passed as an explicit generate kwarg — the "
        "audio features must accompany it (slice1 incident regression)")
    # the call must unpack a dict named gen_inputs, which must be a full copy
    # of `inputs` (not a filtered one) — assigned via `dict(inputs)`
    unpacked_name = star_kwargs[0].value.id
    assert unpacked_name == "gen_inputs"
    assigns = [n for n in ast.walk(tree)
               if isinstance(n, ast.Assign)
               and getattr(n.targets[0], "id", "") == unpacked_name]
    assert len(assigns) == 1, f"exactly one {unpacked_name} assignment"
    val = assigns[0].value
    assert isinstance(val, ast.Call) and getattr(val.func, "id", "") == "dict", (
        f"{unpacked_name} must be dict(inputs) — a full copy, not filtered")
    assert getattr(val.args[0], "id", "") == "inputs"
    # fail-closed guard: refuse runs with no audio keys
    assert 'no audio feature tensors' in src
    assert "audio_keys_passed_to_cache" in src  # provenance recorded in meta


def test_infer_part_no_leftover_input_ids_only_call():
    """The buggy pattern `gen_inputs = {'input_ids': inputs['input_ids']}`
    must not reappear (it dropped the audio features silently)."""
    src = open(os.path.join(HERE, "infer_part.py")).read()
    assert "gen_inputs = {\"input_ids\"" not in src


_TMP_N = 0


def tmp_meta(name):
    global _TMP_N
    _TMP_N += 1
    p = os.path.join(AUDIO, f".test_meta_{name}_{_TMP_N}.json")
    return p


def _mk_meta(path, loop):
    with open(path, "w") as f:
        json.dump({"status": "completed", "finish": "eos",
                   "loop_stats": {"loop_detected": loop}}, f)
    return path


def test_tmp_meta_cleanup():
    for f in os.listdir(AUDIO):
        if f.startswith(".test_meta_"):
            os.unlink(os.path.join(AUDIO, f))


# run cleanup unconditionally at module teardown
test_tmp_meta_cleanup()
