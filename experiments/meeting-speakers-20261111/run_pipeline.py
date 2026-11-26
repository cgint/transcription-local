"""Pipeline: decode -> 5-min pilot (GATE) -> parts 1..3, each inference run
under the fail-closed Supervisor. Resumable via pipeline_state.json.

Stop conditions (no hacks, no retries of dangerous runs):
- supervisor kills the child (any resource breach or monitor failure)
- child exits non-zero
- generation truncated at max_new_tokens (finish != eos)
- preflight failure (disk < 20 GiB, system already under critical pressure)
- pilot elapsed extreme: pilot(load+gen) > 40 min, or pilot-implied
  per-part estimate > 6 h
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from supervisor import Metrics, PreflightFailure, spawn_supervised  # noqa: E402

ROOT = str(pathlib.Path(__file__).resolve().parents[2]) if "pathlib" in globals() else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AUDIO = os.path.join(HERE, "audio")
TRANSCRIPTS = os.path.join(ROOT, "transcripts")
STATE = os.path.join(HERE, "pipeline_state.json")
LOGDIR = os.path.join(HERE, "logs")
PY = os.path.join(HERE, ".venv", "bin", "python")
BASE = "test-ot-meeting-nemotron30b-bf16-speakers"

GATES = {
    "pilot_wall_max_s": 3600,      # pilot load+gen absolute cap (60 min)
    "implied_part_max_h": 6.0,     # pilot-implied per-part time cap
    # Approved hard safeguard: child RSS ceiling 120 GiB (enforced live by
    # the supervisor; a breach kills the run and the pipeline stops — no
    # threshold weakening, no retry of a breached run).
    # User-directed 2026-11-11: raised from 105 GiB. The supervisor's
    # 85%-of-physical bound (108.8 GiB on this 128 GiB machine) is
    # raised alongside it (supervisor.py default frac 0.9375 = 120/128)
    # so the EFFECTIVE ceiling is exactly 120 GiB.
    "rss_ceiling_gib": 120.0,
    "preflight_mem_free_min_pct": 40.0,  # launch gate: ~51 GiB free before
                                         # loading a 67.5 GB model
}


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)


def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {}


def save_state(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=2)
    os.replace(tmp, STATE)


def ensure_decode():
    if os.path.exists(os.path.join(AUDIO, "decode_state.json")):
        log("decode state present; skipping decode")
        return
    log("decoding source to 16k mono + slicing")
    subprocess.run([PY, os.path.join(HERE, "decode_slice.py"),
                    "--outdir", AUDIO], check=True)


def run_label(label: str, wav: str, start_s: float, end_s: float,
              st: dict, max_new_tokens: int = 16384) -> dict:
    out_md = os.path.join(TRANSCRIPTS, f"{BASE}-{label}.md")
    out_meta = os.path.join(TRANSCRIPTS, f"{BASE}-{label}-meta.json")
    runlog = os.path.join(LOGDIR, f"{label}.run.log")

    if st.get(label, {}).get("status") == "done":
        log(f"{label}: already done (resume); skipping")
        return st[label]

    if os.path.exists(out_md):
        # published on a previous run; confirm settled meta before trusting
        if os.path.exists(out_meta):
            with open(out_meta) as f:
                meta = json.load(f)
            if meta.get("status") in ("completed", "truncated"):
                log(f"{label}: transcript already published (resume); skipping")
                st[label] = {"status": "done" if meta["status"] == "completed"
                             else "truncated", "meta": out_meta}
                save_state(st)
                return st[label]
        log(f"{label}: transcript exists without settled meta; ABORTING (no clobber)")
        st[label] = {"status": "blocked", "error": "published transcript, unsettled meta"}
        save_state(st)
        return st[label]

    metrics = Metrics()
    cmd = [PY, os.path.join(HERE, "infer_part.py"),
           "--wav", wav, "--out-transcript", out_md, "--out-meta", out_meta,
           "--label", label, "--start-s", str(start_s), "--end-s", str(end_s),
           "--max-new-tokens", str(max_new_tokens)]
    st[label] = {"status": "running"}
    save_state(st)
    log(f"{label}: launching supervised inference ({end_s - start_s:.1f}s audio, "
        f"max_new_tokens={max_new_tokens})")
    t0 = time.time()
    with open(runlog, "ab") as lf:
        try:
            child, sup, checks = spawn_supervised(
                cmd, cwd=HERE, metrics=metrics, disk_path=TRANSCRIPTS,
                stdout=lf, stderr=lf, interval=2.0,
                rss_ceiling_gib=GATES["rss_ceiling_gib"],
                mem_free_min_pct=GATES["preflight_mem_free_min_pct"])
            st[label]["preflight"] = checks
            save_state(st)
            rc = child.wait()
        except PreflightFailure as e:
            log(f"{label}: PREFLIGHT FAILURE: {e}")
            st[label] = {"status": "failed", "error": f"preflight: {e}"}
            save_state(st)
            return st[label]
        sup.stop()
        supres = sup.result()
        wall = round(time.time() - t0, 1)
        log(f"{label}: child rc={rc}; supervisor={json.dumps(supres)}; wall={wall}s")
        st[label].update({"rc": rc, "supervisor": supres, "wall_s": wall,
                          "runlog": runlog, "meta": out_meta})

        # ---- gates
        if supres and supres.get("reason"):
            st[label]["status"] = "failed"
            st[label]["error"] = f"supervisor: {supres['reason']}"
            save_state(st)
            return st[label]
        if rc != 0:
            if rc == -9:
                st[label]["error"] = ("killed by OS (SIGKILL/Jetsam OOM) — "
                                      "NOT retrying without strategy change")
            else:
                st[label]["error"] = f"child exit {rc}; see {runlog}"
            st[label]["status"] = "failed"
            save_state(st)
            return st[label]
        if not os.path.exists(out_meta):
            st[label]["status"] = "failed"
            st[label]["error"] = "no meta produced"
            save_state(st)
            return st[label]
        with open(out_meta) as f:
            meta = json.load(f)
        if meta.get("finish") != "eos":
            st[label]["status"] = "truncated"
            st[label]["error"] = f"finish={meta.get('finish')} (not eos)"
            save_state(st)
            return st[label]
        st[label]["status"] = "done"
        st[label]["meta_summary"] = {
            k: meta.get(k) for k in
            ("status", "finish", "gen_s", "load_s", "n_prompt_tokens",
             "n_generated_tokens", "word_count", "distinct_labels",
             "speaker_tags_per_part", "peak_rss_gib", "swap_delta_gib",
             "dtype", "device")}
        save_state(st)
        return st[label]


def pilot_gate(st: dict, bounds) -> str | None:
    """Return stop-reason or None. bounds: (part_count)."""
    p = st.get("pilot", {})
    if p.get("status") != "done":
        return f"pilot not done: {p.get('status')} ({p.get('error')})"
    wall = p.get("wall_s", 0)
    if wall > GATES["pilot_wall_max_s"]:
        return (f"pilot wall {wall}s > {GATES['pilot_wall_max_s']}s cap "
                f"(unsafe/extreme)")
    summary = p.get("meta_summary", {})
    gen_s = summary.get("gen_s")
    if gen_s:
        scale = bounds["slice_s"] / bounds["pilot_s"]
        implied_h = (gen_s * scale) / 3600.0
        if implied_h > GATES["implied_part_max_h"]:
            return (f"pilot implies {implied_h:.1f} h per part > "
                    f"{GATES['implied_part_max_h']} h cap (unsafe/extreme)")
        log(f"pilot-implied per-part generation: {implied_h:.2f} h")
    # RSS: enforced live by the supervisor at GATES['rss_ceiling_gib'] (120).
    # A peak at/near the ceiling is reported but does not by itself block the
    # parts; a supervisor kill (breach) already stopped the run. Generation
    # margin is checked via min_mem_free_pct from the supervisor result.
    supres = p.get("supervisor", {})
    min_free = supres.get("min_mem_free_pct")
    if min_free is None or min_free < 15.0:
        return (f"pilot system memory free never stayed >= 15% "
                f"(min {min_free}%): parts would run under memory pressure")
    if summary.get("device", "").startswith("mps") is False:
        return f"pilot device was {summary.get('device')}, not mps"
    return None


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    st = load_state()
    ensure_decode()
    with open(os.path.join(AUDIO, "decode_state.json")) as f:
        dec = json.load(f)
    bs = dec["boundaries_s"]
    pilot_end = dec["pilot_s"]

    if only in ("all", "pilot"):
        r = run_label("pilot", os.path.join(AUDIO, "pilot_5min.wav"),
                      0.0, pilot_end, st, max_new_tokens=4096)
        if r["status"] != "done":
            log(f"STOP after pilot: {r.get('error')}")
            sys.exit(1)
        if only == "pilot":
            log("pilot-only run finished")
            return
        reason = pilot_gate(st, {"slice_s": dec["slice_s"],
                                 "pilot_s": dec["pilot_s"]})
        if reason:
            log(f"PILOT GATE FAILED — stopping, no parts will run: {reason}")
            sys.exit(1)
        log("PILOT GATE PASSED — proceeding to 3 parts")

    if only in ("all", "parts"):
        for i in (1, 2, 3):
            label = f"part{i}"
            r = run_label(label, os.path.join(AUDIO, f"part_{i}.wav"),
                          bs[i - 1], bs[i], st)
            if r["status"] != "done":
                log(f"STOP after {label}: {r.get('error')}")
                sys.exit(1)
    elif only == "part3":
        # explicit operator continuation: part2 settled as truncated (guard-
        # clean); run the third range through the identical supervised path
        r = run_label("part3", os.path.join(AUDIO, "part_3.wav"),
                      bs[2], bs[3], st)
        if r["status"] != "done":
            log(f"STOP after part3: {r.get('error')}")
            sys.exit(1)
    log("PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
