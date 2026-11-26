"""Memory watchdog + supervisor: bounds physical RAM and swap, fails closed.

Guard rails (task constraints):
- no disk offloading -> monitor physical RAM + swap only, never a disk cache
- terminate ONLY the owned inference child on threshold breach or on monitor failure
- fail-closed: ANY exception in the monitor (including metric reads before the loop)
  kills the child rather than leaving an unmonitored 30B model run
- account the existing swap baseline instead of treating a hard zero as the limit
- never disables the MPS high watermark

SCOPE NOTE (honesty): this monitors the owned child's PROCESS RSS (via `ps`) and the
system SWAP delta over a baseline. It is NOT a system-wide memory-pressure monitor
and NOT a disk-usage monitor. `memory_pressure` (system-wide) is available but not
used here because the guardrail is bounding the child's own footprint.
"""
import os
import re
import resource
import subprocess
import sys
import threading
import time

_MULT = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


def _phys_mem_bytes() -> int:
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip())


def _swap_used_bytes() -> int:
    """Parse `sysctl vm.swapusage`: 'total = 8192.00M  used = 7251.06M  free = 940.94M  (encrypted)'.

    The unit suffix is present but is NOT followed by a 'B' (it is 'M', 'K', 'G', or 'T'
    followed by whitespace), so the regex must not anchor on a trailing B.
    """
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([\d.]+)\s*([KMGT]?)\s", out)
    if not m:
        raise ValueError(f"could not parse swap usage from: {out!r}")
    return int(float(m.group(1)) * _MULT[m.group(2)])


def _rss_bytes(pid: int) -> int:
    """RSS in bytes for the given pid. On macOS `ps -o rss` reports KB."""
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    if not out:
        return 0
    return int(out.split()[0]) * 1024  # ps reports KB on macOS


class Supervisor:
    """Runs a watchdog thread over an owned child process.

    On threshold breach or on ANY monitor exception, terminates ONLY the owned
    child (SIGTERM, then SIGKILL after a grace period). Fail-closed: the entire
    monitor body — including the `_phys_mem_bytes()` read — runs inside the try,
    so a metric-read failure cannot kill the thread unguarded.
    Samples the child's process RSS (via ps) and the system swap delta over baseline.
    """

    def __init__(self, child: subprocess.Popen, free_frac: float = 0.85,
                 swap_limit_gb: float = 20.0, interval: float = 1.0, grace_s: float = 5.0):
        self.child = child
        self.free_frac = free_frac
        self.swap_limit_gb = swap_limit_gb
        self.interval = interval
        self.grace_s = grace_s
        self._stop = threading.Event()
        self._result = []
        self._thread = threading.Thread(target=self._monitor, daemon=True)

    def _monitor(self):
        baseline_swap = None
        peak_rss = 0
        max_swap_delta = 0
        samples = 0
        reason = None
        phys = None  # read inside the try so a failure is fail-closed, not an unguarded thread death
        try:
            phys = _phys_mem_bytes()
            while not self._stop.is_set():
                if self.child.poll() is not None:
                    break  # child already exited; stop sampling
                rss = _rss_bytes(self.child.pid)
                swap = _swap_used_bytes()
                if baseline_swap is None:
                    baseline_swap = swap
                peak_rss = max(peak_rss, rss)
                delta = swap - baseline_swap
                max_swap_delta = max(max_swap_delta, delta)
                samples += 1
                if rss > phys * self.free_frac:
                    reason = f"child rss {rss/2**30:.2f}GB > ceiling {phys*self.free_frac/2**30:.2f}GB"
                    break
                if delta > self.swap_limit_gb * 1024**3:
                    reason = f"swap grew {delta/2**30:.1f}GB over baseline (limit {self.swap_limit_gb:.1f}GB)"
                    break
                time.sleep(self.interval)
        except Exception as e:  # monitor failure (incl. phys read) -> fail closed
            reason = f"monitor failure (fail-closed): {type(e).__name__}: {e}"
        finally:
            self._result.append((peak_rss / 2**30, max_swap_delta / 2**30, reason, samples))
            if reason:
                self._kill()

    def _kill(self):
        try:
            self.child.terminate()
            self.child.wait(timeout=self.grace_s)
        except Exception:
            try:
                self.child.kill()
                self.child.wait(timeout=5)
            except Exception:
                pass

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def result(self):
        return self._result[0] if self._result else (0.0, 0.0, None, 0)
