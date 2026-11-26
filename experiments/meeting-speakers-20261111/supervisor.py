"""Fail-closed resource supervisor for owned inference children (macOS).

Guard rails (task constraints):
- monitors the owned child's process RSS, system swap delta over baseline,
  SYSTEM-WIDE memory pressure (`memory_pressure -Q` free percentage), and
  DISK FREE on the target volume
- thresholds: child RSS ceiling (default min(physical * rss_free_frac,
  explicit rss_ceiling_gib); this harness runs both bounds at 120 GiB,
  user-approved 2026-11-11; supervisor default frac 0.9375 = 120/128),
  swap delta limit (default 20 GiB), memory-pressure warning (free < 15%)
  and critical (free < 5%) — BOTH stop the run (fail-closed, conservative),
  disk free minimum (default 20 GiB)
- fail-closed: ANY exception in the monitor thread (including the very first
  metric reads) kills the owned child rather than leaving an unmonitored
  30B model run
- preflight: disk free and metric-availability checks run BEFORE the child
  is launched; a failed preflight refuses to launch
- terminates ONLY the owned child process group (setsid) on breach or
  monitor failure; SIGTERM, then SIGKILL after a grace period
- never disables the MPS high watermark or any MPS safeguard

Model-free testability: all metric sources are injected callables
(`Metrics`), so tests exercise thresholds, fail-closed behavior, parsing
and preflight without a model.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

_GIB = 1024 ** 3
_MULT = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}


# ---------------------------------------------------------------- metrics

def _phys_mem_bytes() -> int:
    out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                         text=True, check=True).stdout.strip()
    return int(out)


def _swap_used_bytes() -> int:
    """Parse `sysctl -n vm.swapusage`: 'total = 8192.00M  used = 7251.06M  free = 940.94M  (encrypted)'."""
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                         text=True, check=True).stdout
    m = re.search(r"used\s*=\s*([\d.]+)\s*([KMGT]?)\s", out)
    if not m:
        raise ValueError(f"could not parse swap usage from: {out!r}")
    return int(float(m.group(1)) * _MULT[m.group(2)])


def _mem_free_percent() -> float:
    """System-wide memory free percentage from `memory_pressure -Q`.

    Output line: 'System-wide memory free percentage: 93%'.
    """
    out = subprocess.run(["memory_pressure", "-Q"], capture_output=True,
                         text=True, check=True).stdout
    m = re.search(r"System-wide memory free percentage:\s*([\d.]+)\s*%", out)
    if not m:
        raise ValueError(f"could not parse memory free percent from: {out!r}")
    return float(m.group(1))


def _disk_free_bytes(path: str) -> int:
    st = shutil.disk_usage(path)
    return st.free


def _child_rss_bytes(pid: int) -> int:
    """RSS in bytes for pid plus all its descendants (ps KB on macOS)."""
    procs = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="], capture_output=True,
                           text=True, check=True).stdout
    ppid_of, rss_of = {}, {}
    total = 0
    for line in procs.splitlines():
        p = line.split()
        if len(p) < 3:
            continue
        try:
            ppid_of[int(p[0])] = int(p[1])
            rss_of[int(p[0])] = int(p[2]) * 1024
        except ValueError:
            continue
    targets = {pid}
    changed = True
    while changed:
        changed = False
        for c, parent in list(ppid_of.items()):
            if parent in targets and c not in targets:
                targets.add(c)
                changed = True
    for t in targets:
        total += rss_of.get(t, 0)
    return total


class Metrics:
    """Injectable metric sources; defaults are the real macOS implementations."""

    def __init__(self, phys_mem=None, swap_used=None, mem_free_pct=None,
                 disk_free=None, child_rss=None):
        self.phys_mem = phys_mem or _phys_mem_bytes
        self.swap_used = swap_used or _swap_used_bytes
        self.mem_free_pct = mem_free_pct or _mem_free_percent
        self.disk_free = disk_free or _disk_free_bytes
        self.child_rss = child_rss or _child_rss_bytes


class PreflightFailure(RuntimeError):
    pass


def preflight(metrics: Metrics, disk_path: str,
              disk_min_gib: float = 20.0,
              mem_free_min_pct: float = 5.0) -> dict:
    """Verify the system can safely host the run BEFORE launching anything.

    Raises PreflightFailure with a descriptive message on any problem.
    """
    checks = {}
    try:
        phys = metrics.phys_mem()
        checks["phys_mem_gib"] = round(phys / _GIB, 1)
    except Exception as e:
        raise PreflightFailure(f"cannot read physical memory: {e}")
    try:
        swap = metrics.swap_used()
        checks["swap_used_gib_baseline"] = round(swap / _GIB, 2)
    except Exception as e:
        raise PreflightFailure(f"cannot read swap usage: {e}")
    try:
        free_pct = metrics.mem_free_pct()
        checks["mem_free_pct_baseline"] = free_pct
    except Exception as e:
        raise PreflightFailure(f"cannot read system memory pressure: {e}")
    try:
        disk = metrics.disk_free(disk_path)
        checks["disk_free_gib_baseline"] = round(disk / _GIB, 1)
    except Exception as e:
        raise PreflightFailure(f"cannot read disk free on {disk_path}: {e}")

    if disk < disk_min_gib * _GIB:
        raise PreflightFailure(
            f"disk free {disk / _GIB:.1f} GiB < required {disk_min_gib:.0f} GiB")
    if free_pct < mem_free_min_pct:
        raise PreflightFailure(
            f"system memory free {free_pct:.0f}% < minimum {mem_free_min_pct:.0f}% "
            f"before launch (already under critical pressure)")
    return checks


# ---------------------------------------------------------------- supervisor

class Supervisor:
    """Watchdog over an owned child process group.

    result() -> dict with peak_rss_gib, max_swap_delta_gib,
    min_mem_free_pct, min_disk_free_gib, samples, reason (None = clean stop).
    """

    def __init__(self, child, metrics: Metrics, disk_path: str,
                 rss_free_frac: float = 0.9375,  # user-approved 2026-11-11:
                 # 85% -> 120/128 so the effective ceiling is exactly the
                 # approved 120 GiB on this 128 GiB machine (the 85% bound
                 # would clamp the explicit ceiling down to 108.8 GiB).
                 rss_ceiling_gib: float | None = None,
                 swap_limit_gib: float = 20.0,
                 mem_warning_pct: float = 15.0,
                 mem_critical_pct: float = 5.0,
                 disk_min_gib: float = 20.0,
                 interval: float = 1.0,
                 grace_s: float = 10.0):
        if not (mem_critical_pct < mem_warning_pct):
            raise ValueError("mem_critical_pct must be < mem_warning_pct")
        self.child = child
        self.metrics = metrics
        self.disk_path = disk_path
        self.rss_free_frac = rss_free_frac
        self.rss_ceiling_gib = rss_ceiling_gib
        self.swap_limit_gib = swap_limit_gib
        self.mem_warning_pct = mem_warning_pct
        self.mem_critical_pct = mem_critical_pct
        self.disk_min_gib = disk_min_gib
        self.interval = interval
        self.grace_s = grace_s
        self._stop = threading.Event()
        self._result = []
        self._thread = threading.Thread(target=self._monitor, daemon=True)

    def _monitor(self):
        peak_rss = 0
        max_swap_delta = 0
        min_mem_free = None
        min_disk_free = None
        samples = 0
        reason = None
        baseline_swap = None
        phys = None
        try:
            phys = self.metrics.phys_mem()
            while not self._stop.is_set():
                if self.child.poll() is not None:
                    break
                rss = self.metrics.child_rss(self.child.pid)
                swap = self.metrics.swap_used()
                if baseline_swap is None:
                    baseline_swap = swap
                free_pct = self.metrics.mem_free_pct()
                disk = self.metrics.disk_free(self.disk_path)
                peak_rss = max(peak_rss, rss)
                min_mem_free = free_pct if min_mem_free is None else min(min_mem_free, free_pct)
                min_disk_free = disk if min_disk_free is None else min(min_disk_free, disk)
                delta = swap - baseline_swap
                max_swap_delta = max(max_swap_delta, delta)
                samples += 1
                # Effective ceiling = min(85%-of-physical bound, explicit
                # ceiling). User-approved 2026-11-11: BOTH bounds set to 120
                # GiB (phys 128 GiB, frac 120/128) so the effective ceiling
                # is exactly 120 GiB. All other safeguards (system memory
                # pressure, swap delta, disk free) are unchanged.
                ceiling = phys * self.rss_free_frac
                if self.rss_ceiling_gib is not None:
                    ceiling = min(ceiling, self.rss_ceiling_gib * _GIB)
                if rss > ceiling:
                    reason = (f"child rss {rss / _GIB:.2f} GiB > ceiling "
                              f"{ceiling / _GIB:.1f} GiB")
                    break
                if delta > self.swap_limit_gib * _GIB:
                    reason = (f"swap grew {delta / _GIB:.1f} GiB over baseline "
                              f"(limit {self.swap_limit_gib:.0f} GiB)")
                    break
                if free_pct < self.mem_critical_pct:
                    reason = (f"system memory pressure CRITICAL: free "
                              f"{free_pct:.0f}% < {self.mem_critical_pct:.0f}%")
                    break
                if free_pct < self.mem_warning_pct:
                    reason = (f"system memory pressure WARNING: free "
                              f"{free_pct:.0f}% < {self.mem_warning_pct:.0f}%")
                    break
                if disk < self.disk_min_gib * _GIB:
                    reason = (f"disk free {disk / _GIB:.1f} GiB < "
                              f"{self.disk_min_gib:.0f} GiB minimum")
                    break
                self._stop.wait(self.interval)
        except Exception as e:  # fail-closed: any monitor failure kills the child
            reason = f"monitor failure (fail-closed): {type(e).__name__}: {e}"
        finally:
            self._result.append({
                "peak_rss_gib": round(peak_rss / _GIB, 2),
                "peak_rss_bytes": peak_rss,
                "max_swap_delta_gib": round(max_swap_delta / _GIB, 2),
                "min_mem_free_pct": min_mem_free,
                "min_disk_free_gib": None if min_disk_free is None
                                     else round(min_disk_free / _GIB, 1),
                "samples": samples,
                "reason": reason,
            })
            if reason:
                self._kill()

    def _kill(self):
        """Terminate ONLY the owned child process group (setsid at spawn)."""
        try:
            os.killpg(os.getpgid(self.child.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                self.child.terminate()
            except Exception:
                pass
        try:
            self.child.wait(timeout=self.grace_s)
            return
        except Exception:
            pass
        try:
            os.killpg(os.getpgid(self.child.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                self.child.kill()
            except Exception:
                pass
        try:
            self.child.wait(timeout=10)
        except Exception:
            pass

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)

    def result(self):
        return self._result[0] if self._result else None


def spawn_supervised(cmd, cwd, metrics: Metrics, disk_path: str,
                     stdout, stderr, env=None, **sup_kwargs):
    """preflight + setsid spawn + supervisor start. Returns (Popen, Supervisor, preflight_checks)."""
    checks = preflight(metrics, disk_path,
                       disk_min_gib=sup_kwargs.get("disk_min_gib", 20.0),
                       mem_free_min_pct=sup_kwargs.get("mem_free_min_pct", 5.0))
    child = subprocess.Popen(cmd, cwd=cwd, stdout=stdout, stderr=stderr,
                             env=env, preexec_fn=os.setsid)
    sup = Supervisor(child, metrics, disk_path, **{
        k: v for k, v in sup_kwargs.items()
        if k not in ("disk_min_gib", "mem_free_min_pct")})
    sup.start()
    return child, sup, checks
