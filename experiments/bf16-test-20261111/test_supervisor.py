"""Test the supervisor + watchdog in isolation, WITHOUT loading the 30B model.

Verifies: (1) the swap parser handles the real sysctl format, (2) the supervisor
starts and stops cleanly over a short owned child, (3) an RSS threshold breach kills
only the owned child (fail-closed), (4) a swap-delta breach kills the child, (5) a
monitor failure (including the phys-mem read) kills the child fail-closed.
Run with: uv run python test_supervisor.py
"""
import json
import os
import subprocess
import sys
import time

from paths import EVIDENCE
from supervisor import Supervisor, _phys_mem_bytes, _swap_used_bytes

EVIDENCE.mkdir(parents=True, exist_ok=True)
results = {}


def test_swap_parser():
    """The parser must handle the real 'used = 7251.06M' format (no trailing B)."""
    val = _swap_used_bytes()
    assert val >= 0, f"swap parse returned negative: {val}"
    results["swap_used_bytes"] = val
    results["swap_used_gb"] = round(val / 2**30, 2)


def test_phys_mem():
    phys = _phys_mem_bytes()
    assert 120 * 2**30 <= phys <= 130 * 2**30, f"unexpected phys mem {phys/2**30:.1f}GB"
    results["phys_mem_gb"] = round(phys / 2**30, 1)


def test_supervisor_clean_child():
    """A short-lived owned child that exits 0 must be observed without a kill."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2)"])
    sup = Supervisor(child, free_frac=0.99, swap_limit_gb=1000.0, interval=0.2).start()
    rc = child.wait(timeout=10)
    sup.stop()
    peak_rss, max_swap, reason, samples = sup.result()
    assert rc == 0, f"child exited {rc}"
    assert reason is None, f"unexpected reason: {reason}"
    assert samples >= 1, "no samples collected"
    results["clean_child"] = {"rc": rc, "samples": samples, "peak_rss_gb": round(peak_rss, 2)}


def test_supervisor_kill_on_breach():
    """A child whose RSS exceeds the ceiling must be terminated by the supervisor.

    free_frac=1e-6 on 128GB gives a ~128KB ceiling, far below any live process's
    RSS (~12MB), so the RSS breach triggers on the first sample.
    """
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    sup = Supervisor(child, free_frac=1e-6, swap_limit_gb=1000.0, interval=0.1, grace_s=2.0).start()
    rc = child.wait(timeout=60)
    sup.stop()
    peak_rss, max_swap, reason, samples = sup.result()
    assert rc != 0, "child was not terminated on breach"
    assert reason is not None and "rss" in reason, f"reason: {reason}"
    results["breach_kill"] = {"rc": rc, "reason": reason, "samples": samples}


def test_supervisor_kill_on_swap_breach():
    """The swap-delta breach path must terminate the child when a delta exceeds the limit.

    System swap is stable (0-byte jitter over 2s), so a live child cannot trip a
    swap breach on its own. Instead, patch `_swap_used_bytes` to return a value that
    jumps 2GB over the baseline on the first sample, forcing the breach branch.
    free_frac is high so the RSS path never fires.
    """
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    sup = Supervisor(child, free_frac=0.99, swap_limit_gb=1.0, interval=0.1, grace_s=2.0).start()
    import supervisor as s
    real = s._swap_used_bytes
    state = {"n": 0}

    def spiked():
        state["n"] += 1
        return real() + (2 * 1024**3 if state["n"] >= 2 else 0)

    s._swap_used_bytes = spiked
    try:
        rc = child.wait(timeout=60)
    finally:
        s._swap_used_bytes = real
        sup.stop()
        child.kill()
        child.wait(timeout=5)
    peak_rss, max_swap, reason, samples = sup.result()
    assert rc != 0, "child was not terminated on swap breach"
    assert reason is not None and "swap" in reason, f"reason: {reason}"
    results["swap_breach_kill"] = {"rc": rc, "reason": reason, "samples": samples}


def test_monitor_failure_fail_closed():
    """If the monitor thread raises, the child must still be killed (fail-closed)."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    sup = Supervisor(child, free_frac=0.99, swap_limit_gb=1000.0, interval=0.1).start()
    import supervisor as s
    orig = s._swap_used_bytes
    s._swap_used_bytes = lambda: (_ for _ in ()).throw(ValueError("simulated monitor failure"))
    try:
        time.sleep(1.5)
        rc = child.wait(timeout=10)
    finally:
        s._swap_used_bytes = orig
        sup.stop()
    peak_rss, max_swap, reason, samples = sup.result()
    assert rc != 0, "child not killed on monitor failure"
    assert reason and "monitor failure" in reason, f"reason: {reason}"
    results["fail_closed"] = {"rc": rc, "reason": reason}


def test_phys_read_failure_fail_closed():
    """A failure in the phys-mem read (inside the try) must kill the child fail-closed.

    The phys read is the monitor's first statement, inside the try block. Patch
    `_phys_mem_bytes` to raise BEFORE constructing the Supervisor so the monitor's
    first action throws, exercising the fail-closed path.
    """
    import supervisor as s
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    orig = s._phys_mem_bytes
    s._phys_mem_bytes = lambda: (_ for _ in ()).throw(OSError("simulated phys read failure"))
    sup = Supervisor(child, free_frac=0.99, swap_limit_gb=1000.0, interval=0.1)
    sup.start()
    try:
        time.sleep(1.0)
        rc = child.wait(timeout=10)
    finally:
        s._phys_mem_bytes = orig
        sup.stop()
        child.kill()
        child.wait(timeout=5)
    peak_rss, max_swap, reason, samples = sup.result()
    assert rc != 0, "child not killed on phys-read failure"
    assert reason and "monitor failure" in reason, f"reason: {reason}"
    results["phys_fail_closed"] = {"rc": rc, "reason": reason}


def main() -> int:
    fns = [test_swap_parser, test_phys_mem, test_supervisor_clean_child,
           test_supervisor_kill_on_breach, test_supervisor_kill_on_swap_breach,
           test_monitor_failure_fail_closed, test_phys_read_failure_fail_closed]
    for fn in fns:
        try:
            fn()
            results[fn.__name__] = "PASS"
            print(f"PASS {fn.__name__}")
        except Exception as e:
            results[fn.__name__] = f"FAIL: {type(e).__name__}: {e}"
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    (EVIDENCE / "supervisor_test.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    failed = [k for k, v in results.items() if isinstance(v, str) and v.startswith("FAIL")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
