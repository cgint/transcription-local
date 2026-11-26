"""Targeted MLX4 recovery and long-contiguous tests.

Runs:
1. Recovery: select failed grid intervals from ledger.jsonl metadata
   (NOT hardcoded), split each into 150 s sub-slices with unique labels.
2. 30.5-min contiguous test: the BF16 "part 2" region
   (1832.42–3664.84 s) as a SINGLE inference call.
3. Full 91-min single-call test: the ENTIRE meeting as ONE inference call.

All runs use the BF16 canonical PCM (full_16k.wav, 87,956,139 samples)
for sample-accurate slicing — NOT the M4A re-decode. Labels carry a
`pcm-` prefix to distinguish from the M4A-decoded grid intervals.

Halts on resource breach (supervisor kill), preflight failure, or child
rc != 0. No auto-retry.
"""
import json
import os
import re
import subprocess
import sys
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from paths import TRANSCRIPTS, OUT_PREFIX, ensure_slice_dir, SLICE_DIR
from supervisor import Metrics, spawn_supervised, PreflightFailure

GRID_LEDGER = os.path.join(HERE, "ledger.jsonl")
RATE = 16000


def select_failed_intervals():
    """Select failed grid intervals from ledger.jsonl metadata.

    Returns a list of (start_s, end_s, label, status) tuples parsed from
    the ledger. Does NOT hardcode time ranges.
    """
    if not os.path.exists(GRID_LEDGER):
        raise FileNotFoundError(f"grid ledger not found: {GRID_LEDGER}")
    with open(GRID_LEDGER) as f:
        entries = [json.loads(l) for l in f if l.strip()]
    failed = []
    for e in entries:
        if e.get("status") == "success":
            continue
        label = e.get("label", "")
        m = re.search(r"a(\d+)-b(\d+)", label)
        if not m:
            raise ValueError(f"cannot parse time range from label: {label}")
        a_samples = int(m.group(1))
        b_samples = int(m.group(2))
        start_s = a_samples / RATE
        end_s = b_samples / RATE
        failed.append((start_s, end_s, label, e.get("status", "unknown")))
    return failed

# BF16 canonical PCM (sample-accurate, 87,956,139 samples @ 16 kHz).
FULL_WAV = os.path.join(
    os.path.dirname(HERE), "meeting-speakers-20261111", "audio", "full_16k.wav")
RATE = 16000
N_SAMPLES = 87_956_139  # verified from decode_state.json
TOTAL_S = N_SAMPLES / RATE  # 5497.2586875

LEDGER = os.path.join(HERE, "ledger-targeted.jsonl")
LOG_DIR = os.path.join(HERE, "logs")
MAX_TOKENS_30MIN = 16384
MAX_TOKENS_91MIN = 16384  # conservative; context guard will verify


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(LOG_DIR, "targeted.log"), "a") as f:
        f.write(line + "\n")


def append_ledger(entry):
    with open(LEDGER, "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def read_ledger():
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER) as f:
        return [json.loads(l) for l in f if l.strip()]


def slice_full_wav(start_s, end_s, out_wav):
    """Carve a sample-accurate slice from the canonical full_16k.wav."""
    if os.path.exists(out_wav):
        with wave.open(out_wav, "rb") as w:
            n = w.getnframes()
            if abs(n - (end_s - start_s) * RATE) < 2:
                return {"path": out_wav, "n_samples": n,
                        "start_s": start_s, "end_s": end_s}
        raise FileExistsError(f"existing slice has wrong length: {out_wav}")
    with wave.open(FULL_WAV, "rb") as src:
        src.setpos(int(start_s * RATE))
        n = int((end_s - start_s) * RATE)
        frames = src.readframes(n)
    with wave.open(out_wav, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(RATE)
        dst.writeframes(frames)
    with wave.open(out_wav, "rb") as w:
        actual = w.getnframes()
    return {"path": out_wav, "n_samples": actual,
            "start_s": start_s, "end_s": end_s}


def run_one(metrics, label, slice_stats, max_tokens, start_s, end_s):
    """Run one supervised inference. Returns (meta_dict, supervisor_result)."""
    out_t = os.path.join(TRANSCRIPTS, f"{label}.md")
    out_m = os.path.join(TRANSCRIPTS, f"{label}-meta.json")
    cmd = [
        sys.executable, os.path.join(HERE, "infer_mlx4.py"),
        "--wav", slice_stats["path"],
        "--out-transcript", out_t,
        "--out-meta", out_m,
        "--label", label,
        "--max-tokens", str(max_tokens),
        "--start-s", f"{start_s:.3f}",
        "--end-s", f"{end_s:.3f}",
    ]
    try:
        child, sup, checks = spawn_supervised(
            cmd, cwd=HERE, metrics=metrics, disk_path="/",
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            rss_ceiling_gib=120.0, swap_limit_gib=20.0,
            mem_warning_pct=15.0, mem_critical_pct=5.0,
            disk_min_gib=20.0, interval=1.0,
        )
    except PreflightFailure as e:
        log(f"  HALT preflight: {e}")
        return None, {"reason": f"preflight: {e}"}
    rc = child.wait()
    sup.stop()
    sr = sup.result()
    stdout = child.stdout.read().decode() if child.stdout else ""
    stderr = child.stderr.read().decode() if child.stderr else ""
    if sr and sr["reason"]:
        return None, sr
    if rc != 0:
        return {"rc": rc, "stderr_tail": stderr[-500:]}, sr
    try:
        meta = json.loads([l for l in stdout.strip().splitlines()
                           if l.startswith("{")][-1])
    except Exception as e:
        return {"parse_error": str(e), "stdout_tail": stdout[-300:]}, sr
    meta["_supervisor"] = sr
    return meta, sr


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    ensure_slice_dir()
    metrics = Metrics()

    # Verify the canonical PCM.
    if not os.path.exists(FULL_WAV):
        log(f"HALT: canonical PCM not found: {FULL_WAV}")
        sys.exit(2)
    with wave.open(FULL_WAV, "rb") as w:
        actual_n = w.getnframes()
    log(f"canonical PCM: {FULL_WAV}")
    log(f"  samples: {actual_n} (expected {N_SAMPLES}, "
        f"{'MATCH' if actual_n == N_SAMPLES else 'MISMATCH'})")
    if actual_n != N_SAMPLES:
        log("  WARNING: sample count differs from decode_state.json — "
            "do NOT claim sample-identical coverage")

    # ----------------------------------------------------------------
    # Phase 1: recovery of ALL failed grid intervals (from ledger metadata).
    # ----------------------------------------------------------------
    log("\n=== Phase 1: recovery of failed grid intervals ===")
    try:
        failed_intervals = select_failed_intervals()
    except (FileNotFoundError, ValueError) as e:
        log(f"  HALT: cannot select failed intervals: {e}")
        sys.exit(2)
    log(f"  {len(failed_intervals)} failed interval(s) from grid ledger:")
    for start_s, end_s, orig, status in failed_intervals:
        log(f"    {orig}: {start_s:.0f}–{end_s:.0f} s ({status})")

    for start_s, end_s, orig, orig_status in failed_intervals:
        # Skip intervals already recovered (all sub-slices present in ledger).
        n_sub = int(round((end_s - start_s) / 150))
        all_done = True
        for i in range(n_sub):
            s0 = start_s + i * 150
            s1 = s0 + 150 if i < n_sub - 1 else end_s
            sub_label = (f"{OUT_PREFIX}-pcm-recover-{orig}-"
                         f"150s{i}-a{int(s0*RATE)}-b{int(s1*RATE)}")
            if not any(e.get("label") == sub_label and e.get("status") in ("success", "completed")
                       for e in read_ledger()):
                all_done = False
                break
        if all_done:
            log(f"  skip (all sub-slices done): {orig}")
            continue
        for i in range(n_sub):
            s0 = start_s + i * 150
            s1 = s0 + 150 if i < n_sub - 1 else end_s
            label = (f"{OUT_PREFIX}-pcm-recover-{orig}-"
                     f"150s{i}-a{int(s0*RATE)}-b{int(s1*RATE)}")
            if any(e.get("label") == label and e.get("status") in ("success", "completed")
                   for e in read_ledger()):
                log(f"  skip (done): {label}")
                continue
            log(f"  recovering {orig} ({orig_status}): {s0:.0f}–{s1:.0f} s")
            sl = slice_full_wav(s0, s1,
                                os.path.join(SLICE_DIR, f"recover-{label.split(OUT_PREFIX+'-')[1]}.wav"))
            t0 = time.time()
            meta, sr = run_one(metrics, label, sl, 8192, s0, s1)
            if meta is None:
                log(f"  HALT: {sr.get('reason')}")
                append_ledger({"label": label, "status": "halt",
                               "supervisor": sr, "t": t0})
                sys.exit(2)
            if "rc" in meta:
                log(f"  HALT rc={meta['rc']}: {meta.get('stderr_tail','')[-300:]}")
                append_ledger({"label": label, "status": "halt",
                               "rc": meta["rc"], "t": t0})
                sys.exit(2)
            # Use the same status mapping as the grid driver:
            # infer_mlx4.py returns 'completed' for EOS success; map to 'success'.
            st = meta.get("status")
            if st == "completed":
                st = "success"
            log(f"  {label}: status={st} finish={meta.get('finish')} "
                f"words={meta.get('word_count')} "
                f"gen_s={meta.get('gen_s')} "
                f"rss={sr['peak_rss_gib'] if sr else '?'}GiB "
                f"wall={time.time()-t0:.1f}s")
            append_ledger({"label": label, "status": st,
                           "finish": meta.get("finish"),
                           "eos": meta.get("finish") == "eos",
                           "words": meta.get("word_count"),
                           "gen_s": meta.get("gen_s"),
                           "peak_rss_gib": sr["peak_rss_gib"] if sr else None,
                           "t": t0, "wall_s": round(time.time() - t0, 1),
                           "parent": orig,
                           "parent_status": orig_status})

    # ----------------------------------------------------------------
    # Phase 3: 30.5-min contiguous (BF16 part 2: 1832.42–3664.84 s).
    # ----------------------------------------------------------------
    log("\n=== Phase 3: 30.5-min contiguous (BF16 part 2) ===")
    p2_start, p2_end = 1832.4195625, 3664.839125
    label3 = f"{OUT_PREFIX}-pcm-part2-30m"
    # Skip if already attempted with a definitive result (success, loop, or
    # truncated). A loop/truncated result is a valid observation, not a
    # failure to retry.
    if any(e.get("label") == label3 and e.get("status") in ("success", "completed", "loop", "truncated")
           for e in read_ledger()):
        log(f"  skip (done): {label3}")
    else:
        log(f"  30.5-min: {p2_start:.3f}–{p2_end:.3f} s "
            f"({(p2_end-p2_start)/60:.1f} min), max_tokens={MAX_TOKENS_30MIN}")
        sl = slice_full_wav(p2_start, p2_end,
                            os.path.join(SLICE_DIR, "pcm-part2-30m.wav"))
        log(f"  slice: {sl['n_samples']} samples")
        t0 = time.time()
        meta, sr = run_one(metrics, label3, sl, MAX_TOKENS_30MIN,
                           p2_start, p2_end)
        if meta is None:
            log(f"  HALT: {sr.get('reason')}")
            append_ledger({"label": label3, "status": "halt",
                           "supervisor": sr, "t": t0})
            sys.exit(2)
        if "rc" in meta:
            log(f"  HALT rc={meta['rc']}: {meta.get('stderr_tail','')[-300:]}")
            append_ledger({"label": label3, "status": "halt", "rc": meta["rc"],
                           "t": t0})
            sys.exit(2)
        st = meta.get("status")
        log(f"  30m: status={st} finish={meta.get('finish')} "
            f"words={meta.get('word_count')} "
            f"gen_tokens={meta.get('n_generated_tokens')} "
            f"gen_s={meta.get('gen_s')} "
            f"rss={sr['peak_rss_gib'] if sr else '?'}GiB "
            f"mlx_peak={meta.get('mlx_peak_memory_gib')}GiB "
            f"wall={time.time()-t0:.1f}s")
        append_ledger({"label": label3, "status": st,
                       "finish": meta.get("finish"),
                       "eos": meta.get("finish") == "eos",
                       "words": meta.get("word_count"),
                       "gen_tokens": meta.get("n_generated_tokens"),
                       "max_tokens": MAX_TOKENS_30MIN,
                       "gen_s": meta.get("gen_s"),
                       "peak_rss_gib": sr["peak_rss_gib"] if sr else None,
                       "mlx_peak_gib": meta.get("mlx_peak_memory_gib"),
                       "context_guard": meta.get("context_guard"),
                       "t": t0, "wall_s": round(time.time() - t0, 1)})

    # ----------------------------------------------------------------
    # Phase 4: full 91-min single call.
    # ----------------------------------------------------------------
    log("\n=== Phase 4: full 91-min single call ===")
    label4 = f"{OUT_PREFIX}-pcm-full91m"
    # Skip if already attempted with a definitive result.
    if any(e.get("label") == label4 and e.get("status") in ("success", "completed", "loop", "truncated")
           for e in read_ledger()):
        log(f"  skip (done): {label4}")
    else:
        # Context preflight estimate: 91.62 min × 12.5 = 68,718 audio tok.
        # +128 margin + 16384 max_tokens = 85,230 < 262,144. PASS.
        log(f"  91-min: 0–{TOTAL_S:.3f} s ({TOTAL_S/60:.1f} min), "
            f"max_tokens={MAX_TOKENS_91MIN}")
        log(f"  context estimate: {int(TOTAL_S*12.5)} audio tok + 128 + "
            f"{MAX_TOKENS_91MIN} = {int(TOTAL_S*12.5)+128+MAX_TOKENS_91MIN} "
            f"< 262144")
        sl = slice_full_wav(0.0, TOTAL_S,
                            os.path.join(SLICE_DIR, "pcm-full91m.wav"))
        log(f"  slice: {sl['n_samples']} samples")
        t0 = time.time()
        meta, sr = run_one(metrics, label4, sl, MAX_TOKENS_91MIN,
                           0.0, TOTAL_S)
        if meta is None:
            log(f"  HALT: {sr.get('reason')}")
            append_ledger({"label": label4, "status": "halt",
                           "supervisor": sr, "t": t0})
            sys.exit(2)
        if "rc" in meta:
            log(f"  HALT rc={meta['rc']}: {meta.get('stderr_tail','')[-300:]}")
            append_ledger({"label": label4, "status": "halt", "rc": meta["rc"],
                           "t": t0})
            sys.exit(2)
        st = meta.get("status")
        log(f"  91m: status={st} finish={meta.get('finish')} "
            f"words={meta.get('word_count')} "
            f"gen_tokens={meta.get('n_generated_tokens')} "
            f"gen_s={meta.get('gen_s')} "
            f"rss={sr['peak_rss_gib'] if sr else '?'}GiB "
            f"mlx_peak={meta.get('mlx_peak_memory_gib')}GiB "
            f"wall={time.time()-t0:.1f}s")
        append_ledger({"label": label4, "status": st,
                       "finish": meta.get("finish"),
                       "eos": meta.get("finish") == "eos",
                       "words": meta.get("word_count"),
                       "gen_tokens": meta.get("n_generated_tokens"),
                       "max_tokens": MAX_TOKENS_91MIN,
                       "gen_s": meta.get("gen_s"),
                       "peak_rss_gib": sr["peak_rss_gib"] if sr else None,
                       "mlx_peak_gib": meta.get("mlx_peak_memory_gib"),
                       "context_guard": meta.get("context_guard"),
                       "t": t0, "wall_s": round(time.time() - t0, 1)})

    # ----------------------------------------------------------------
    # Summary.
    # ----------------------------------------------------------------
    ledger = read_ledger()
    ok = [e for e in ledger if e.get("status") == "success"]
    bad = [e for e in ledger if e.get("status") != "success"]
    log(f"\nTARGETED SUMMARY: {len(ok)}/{len(ledger)} success, "
        f"{len(bad)} not-success")
    for e in bad:
        log(f"  ✗ {e.get('label')}: {e.get('status')}")


if __name__ == "__main__":
    main()
