"""Supervised MLX4 meeting driver.

- 5-minute grid over the 91-minute M4A (same grid as the BF16 baseline)
- each interval: carve a 16 kHz mono WAV slice, launch ONE supervised
  `infer_mlx4.py` child (own model load, RSS/swap/pressure/disk guards,
  preflight before launch)
- outputs under fresh `test-ot-mlx4-meeting-*` labels (never clobber
  prior BF16 outputs)
- append-only coverage ledger (stats only, no transcript text)
- HALT on supervisor kill / preflight failure / child rc != 0
- no auto-retry of resource-breached runs
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from paths import (MEETING_M4A, SMOKE_WAV, SLICE_DIR, OUT_PREFIX,
                   ensure_slice_dir, m4a_duration_s, slice_m4a_to_wav,
                   wav_duration_s, meeting_sha256)
from supervisor import Metrics, spawn_supervised, PreflightFailure

LEDGER = os.path.join(HERE, "ledger.jsonl")
LOG_DIR = os.path.join(HERE, "logs")
STATE_FILE = os.path.join(HERE, "pipeline_state.json")
TRANSCRIPTS = os.path.abspath(os.path.join(HERE, "..", "..", "..", "transcripts"))

# 5-minute grid, matching the BF16 adaptive run.
GRID_S = 300.0
# Max tokens per 5-min interval: BF16 used 2048; MLX4 4-bit may need more
# (quantization can increase token count). Use 8192 as a safe headroom.
MAX_TOKENS_5MIN = 8192


def build_grid(total_dur: float, grid_s: float = GRID_S) -> list:
    """Build the list of (start_s, end_s) intervals covering [0, total_dur).

    The last interval may be shorter than grid_s. Sub-second tails
    (< 0.5 s) are dropped to avoid a degenerate final interval.
    """
    intervals = []
    start = 0.0
    while start < total_dur - 0.5:
        end = min(start + grid_s, total_dur)
        intervals.append((round(start, 3), round(end, 3)))
        start = end
    return intervals


def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOG_DIR, "driver.log"), "a") as f:
        f.write(line + "\n")


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {}


def save_state(state: dict):
    tmp = STATE_FILE + f".tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
        os.fsync(f.fileno())
    os.replace(tmp, STATE_FILE)


def append_ledger(entry: dict):
    with open(LEDGER, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def read_ledger() -> list:
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER) as f:
        return [json.loads(line) for line in f if line.strip()]


def label_for(start_s: float, end_s: float) -> str:
    """Label: a{start_samples}-b{end_samples} at 16 kHz."""
    a = int(round(start_s * 16000))
    b = int(round(end_s * 16000))
    return f"{OUT_PREFIX}-a{a}-b{b}"


def run_interval(state: dict, idx: int, start_s: float, end_s: float,
                 total_dur: float, metrics: Metrics) -> dict:
    """Run one 5-min interval: slice, supervise, ledger.

    Returns the ledger entry. Raises SystemExit(2) on HALT.
    """
    end_s = min(end_s, total_dur)
    label = label_for(start_s, end_s)
    t0 = time.time()
    log(f"interval {idx}: {label} ({start_s:.1f}–{end_s:.1f} s, "
        f"{(end_s - start_s) / 60:.1f} min)")

    # Check if already done (resume support).
    existing = [e for e in read_ledger() if e.get("label") == label
                and e.get("status") == "success"]
    if existing:
        log(f"  already done (resuming): {label}")
        return existing[0]

    # Carve the slice.
    slice_wav = os.path.join(SLICE_DIR, f"mlx4-{label.replace(OUT_PREFIX, '')}.wav")
    try:
        stats = slice_m4a_to_wav(MEETING_M4A, start_s, end_s, slice_wav)
    except FileExistsError:
        # Slice exists from a prior partial run; reuse it.
        stats = {"path": slice_wav, "start_s": start_s, "end_s": end_s,
                 "n_samples": int(wav_duration_s(slice_wav) * 16000),
                 "rate": 16000, "duration_s": end_s - start_s}
        log(f"  reusing existing slice: {os.path.basename(slice_wav)}")
    except Exception as e:
        log(f"  HALT: slice failure: {e}")
        entry = {"label": label, "start_s": start_s, "end_s": end_s,
                 "status": "halt", "error": f"slice: {e}", "t": t0}
        append_ledger(entry)
        save_state({**state, "halted_at": label})
        sys.exit(2)

    # Output paths.
    out_transcript = os.path.join(TRANSCRIPTS, f"{label}.md")
    out_meta = os.path.join(TRANSCRIPTS, f"{label}-meta.json")

    # Build the child command.
    pyexe = sys.executable  # uv-managed venv python
    cmd = [
        pyexe, os.path.join(HERE, "infer_mlx4.py"),
        "--wav", slice_wav,
        "--out-transcript", out_transcript,
        "--out-meta", out_meta,
        "--label", label,
        "--max-tokens", str(MAX_TOKENS_5MIN),
        "--start-s", f"{start_s:.3f}",
        "--end-s", f"{end_s:.3f}",
    ]

    # Launch supervised.
    try:
        child, sup, checks = spawn_supervised(
            cmd, cwd=HERE, metrics=metrics,
            disk_path="/",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            rss_ceiling_gib=120.0,
            swap_limit_gib=20.0,
            mem_warning_pct=15.0,
            mem_critical_pct=5.0,
            disk_min_gib=20.0,
            interval=1.0,
        )
    except PreflightFailure as e:
        log(f"  HALT: preflight: {e}")
        entry = {"label": label, "start_s": start_s, "end_s": end_s,
                 "status": "halt", "error": f"preflight: {e}", "t": t0}
        append_ledger(entry)
        save_state({**state, "halted_at": label})
        sys.exit(2)

    log(f"  launched pid={child.pid} (supervisor: 120 GiB RSS ceiling)")
    rc = child.wait()
    sup.stop()
    sup_result = sup.result()

    stdout = child.stdout.read().decode() if child.stdout else ""
    stderr = child.stderr.read().decode() if child.stderr else ""

    if sup_result and sup_result["reason"]:
        log(f"  HALT: supervisor: {sup_result['reason']}")
        entry = {"label": label, "start_s": start_s, "end_s": end_s,
                 "status": "halt", "supervisor": sup_result,
                 "rc": rc, "t": t0, "wall_s": round(time.time() - t0, 1)}
        append_ledger(entry)
        save_state({**state, "halted_at": label})
        sys.exit(2)

    if rc != 0:
        log(f"  HALT: child rc={rc}: {stderr[-500:]}")
        entry = {"label": label, "start_s": start_s, "end_s": end_s,
                 "status": "halt", "rc": rc, "stderr_tail": stderr[-500:],
                 "supervisor": sup_result, "t": t0,
                 "wall_s": round(time.time() - t0, 1)}
        append_ledger(entry)
        save_state({**state, "halted_at": label})
        sys.exit(2)

    # Parse the child's JSON output (stats only).
    try:
        meta_line = [l for l in stdout.strip().splitlines()
                     if l.startswith("{")][-1]
        meta = json.loads(meta_line)
    except Exception as e:
        log(f"  HALT: cannot parse child output: {e}: {stdout[-300:]}")
        entry = {"label": label, "start_s": start_s, "end_s": end_s,
                 "status": "halt", "error": f"parse: {e}",
                 "stdout_tail": stdout[-300:], "t": t0}
        append_ledger(entry)
        save_state({**state, "halted_at": label})
        sys.exit(2)

    status = meta.get("status", "unknown")
    finish = meta.get("finish", "unknown")
    log(f"  done: status={status} finish={finish} "
        f"words={meta.get('word_count')} "
        f"gen_s={meta.get('gen_s')} "
        f"peak_rss={sup_result['peak_rss_gib'] if sup_result else '?'} GiB")

    entry = {
        "label": label,
        "start_s": start_s,
        "end_s": end_s,
        "duration_s": round(end_s - start_s, 3),
        "status": "success" if status == "completed" else status,
        "finish": finish,
        "eos": finish == "eos",
        "loop_detected": meta.get("loop_stats", {}).get("loop_detected", False),
        "rep_stop_requested": meta.get("rep_stop_requested", False),
        "word_count": meta.get("word_count"),
        "distinct_labels": meta.get("distinct_labels"),
        "speaker_tags": meta.get("speaker_tags", {}),
        "gen_s": meta.get("gen_s"),
        "load_s": meta.get("load_s"),
        "n_generated_tokens": meta.get("n_generated_tokens"),
        "max_tokens": meta.get("max_tokens"),
        "observed_eos": meta.get("observed_eos"),
        "count_cross_check": meta.get("count_cross_check"),
        "peak_rss_gib": sup_result["peak_rss_gib"] if sup_result else None,
        "max_swap_delta_gib": sup_result["max_swap_delta_gib"] if sup_result else None,
        "min_mem_free_pct": sup_result["min_mem_free_pct"] if sup_result else None,
        "meta": out_meta,
        "transcript": out_transcript,
        "t": t0,
        "wall_s": round(time.time() - t0, 1),
    }
    append_ledger(entry)
    return entry


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    ensure_slice_dir()

    state = load_state()
    metrics = Metrics()

    # Preflight the input.
    sha = meeting_sha256()
    total_dur = m4a_duration_s(MEETING_M4A)
    log(f"meeting: {os.path.basename(MEETING_M4A)}")
    log(f"  sha256: {sha}")
    log(f"  duration: {total_dur:.2f} s ({total_dur / 60:.2f} min)")

    # Build the grid.
    intervals = build_grid(total_dur)
    log(f"grid: {len(intervals)} intervals of {GRID_S:.0f} s "
        f"(last: {intervals[-1][1] - intervals[-1][0]:.2f} s)")

    # Smoke test first (if requested).
    smoke = state.get("smoke_done", False)
    if not smoke:
        log("SMOKE: 20-s clip (test-ot-meeting-20s.wav)")
        smoke_label = f"{OUT_PREFIX}-smoke-20s"
        out_t = os.path.join(TRANSCRIPTS, f"{smoke_label}.md")
        out_m = os.path.join(TRANSCRIPTS, f"{smoke_label}-meta.json")
        if os.path.exists(out_m):
            with open(out_m) as f:
                sm = json.load(f)
            if sm.get("status") == "completed":
                log("  smoke already done")
                smoke = True
            else:
                os.remove(out_m)  # allow retry of a failed smoke
        if not smoke:
            pyexe = sys.executable
            cmd = [
                pyexe, os.path.join(HERE, "infer_mlx4.py"),
                "--wav", SMOKE_WAV,
                "--out-transcript", out_t,
                "--out-meta", out_m,
                "--label", smoke_label,
                "--max-tokens", "4096",
                "--start-s", "0.0",
                "--end-s", "20.0",
            ]
            try:
                child, sup, checks = spawn_supervised(
                    cmd, cwd=HERE, metrics=metrics,
                    disk_path="/",
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    rss_ceiling_gib=120.0,
                    swap_limit_gib=20.0,
                    mem_warning_pct=15.0,
                    mem_critical_pct=5.0,
                    disk_min_gib=20.0,
                    interval=1.0,
                )
            except PreflightFailure as e:
                log(f"  HALT: smoke preflight: {e}")
                sys.exit(2)
            rc = child.wait()
            sup.stop()
            sup_result = sup.result()
            stdout = child.stdout.read().decode() if child.stdout else ""
            stderr = child.stderr.read().decode() if child.stderr else ""
            if sup_result and sup_result["reason"]:
                log(f"  HALT: smoke supervisor: {sup_result['reason']}")
                sys.exit(2)
            if rc != 0:
                log(f"  HALT: smoke rc={rc}: {stderr[-500:]}")
                sys.exit(2)
            meta = json.loads([l for l in stdout.strip().splitlines()
                               if l.startswith("{")][-1])
            log(f"  smoke: status={meta.get('status')} "
                f"finish={meta.get('finish')} "
                f"words={meta.get('word_count')} "
                f"gen_s={meta.get('gen_s')} "
                f"peak_rss={sup_result['peak_rss_gib']} GiB")
            save_state({**state, "smoke_done": True,
                        "smoke_meta": out_m, "smoke_sha": sha})
            smoke = True

    # Run the grid.
    done_labels = {e.get("label") for e in read_ledger()
                   if e.get("status") == "success"}
    for i, (start_s, end_s) in enumerate(intervals):
        label = label_for(start_s, end_s)
        if label in done_labels:
            log(f"interval {i}: {label} — already done, skipping")
            continue
        entry = run_interval(state, i, start_s, end_s, total_dur, metrics)
        # Check for loop/truncated — if the interval failed, record it
        # but continue with the next interval (the grid is the unit of
        # coverage; a single failed interval does not halt the whole run,
        # but a resource breach does).
        if entry.get("status") not in ("success",):
            log(f"  WARNING: interval {label} status={entry.get('status')} "
                f"(continuing; coverage gap recorded in ledger)")

    # Final summary.
    ledger = read_ledger()
    ok = [e for e in ledger if e.get("status") == "success"]
    bad = [e for e in ledger if e.get("status") != "success"]
    log(f"\nSUMMARY: {len(ok)}/{len(intervals)} intervals successful, "
        f"{len(bad)} not-success")
    if ok:
        total_words = sum(e.get("word_count") or 0 for e in ok)
        total_gen_s = sum(e.get("gen_s") or 0 for e in ok)
        total_wall_s = sum(e.get("wall_s") or 0 for e in ok)
        peak_rss = max(e.get("peak_rss_gib") or 0 for e in ok)
        eos_count = sum(1 for e in ok if e.get("eos"))
        loop_count = sum(1 for e in ok if e.get("loop_detected"))
        log(f"  words: {total_words}, EOS: {eos_count}/{len(ok)}, "
            f"loops: {loop_count}/{len(ok)}")
        log(f"  total gen_s: {total_gen_s:.0f}, total wall_s: {total_wall_s:.0f}, "
            f"peak RSS: {peak_rss} GiB")
    save_state({**state, "completed": True, "total_intervals": len(intervals),
                "successful": len(ok), "unsuccessful": len(bad)})
    log("done.")


if __name__ == "__main__":
    main()
