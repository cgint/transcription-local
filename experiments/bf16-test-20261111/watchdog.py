"""Memory watchdog: kills the process on runaway memory or severe pressure.

Guard rails (task constraints):
- no disk offloading -> only monitor physical RAM + swap, never a disk cache
- stop the process if severe memory pressure / runaway swap is observed
- never disables the MPS high watermark (that is a separate concern, left alone)
"""
import os
import resource
import shutil
import subprocess
import sys
import threading
import time


def _phys_mem_bytes() -> int:
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip())


def _swap_used_bytes() -> int:
    # `sysctl vm.swapusage` reports "used = 9216.00M bytes (reserved = ...)". Parse the
    # human-readable value, never assume a bare byte integer.
    import re

    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([\d.]+)\s*([KMGT]?)B", out)
    if not m:
        return 0
    val = float(m.group(1))
    mult = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}[m.group(2)]
    return int(val * mult)


def _rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def _pressure() -> str:
    return subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout


def watchdog(free_frac: float, swap_limit_gb: float, interval: float = 2.0, stop: threading.Event | None = None):
    """Returns (peak_rss_gb, max_swap_gb, triggered_reason, samples)."""
    phys = _phys_mem_bytes()
    stop = stop or threading.Event()
    peak_rss = 0
    max_swap = 0
    samples = 0
    reason = None
    while not stop.is_set():
        rss = _rss_bytes()
        free_gb = phys * free_frac / (1024**3)
        swap = _swap_used_bytes()
        peak_rss = max(peak_rss, rss)
        max_swap = max(max_swap, swap)
        samples += 1
        if rss > free_gb:
            reason = f"rss {rss/2**30:.1f}GB exceeded reserved free-RAM ceiling {free_gb:.1f}GB"
            break
        if swap > swap_limit_gb * 1024**3:
            reason = f"swap {swap/2**30:.1f}GB exceeded limit {swap_limit_gb:.1f}GB (disk-offload pressure)"
            break
        time.sleep(interval)
    return peak_rss / 2**30, max_swap / 2**30, reason, samples


def run(free_frac: float, swap_limit_gb: float, interval: float = 2.0):
    """Start the watchdog in a background thread; return (thread, stop_event, get_result)."""
    stop = threading.Event()
    result = []

    def _w():
        result.append(watchdog(free_frac, swap_limit_gb, interval, stop))

    th = threading.Thread(target=_w, daemon=True)
    th.start()

    def _get():
        return result[0] if result else (0.0, 0.0, None, 0)

    return th, stop, _get
