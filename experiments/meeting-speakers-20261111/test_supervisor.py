"""Model-free tests for the fail-closed resource supervisor.

No model, no GPU/MPS, no heavy memory: metrics are injected fakes and the
supervised child is `sleep`. Covers each kill threshold, fail-closed on
monitor exception, clean-exit behavior, preflight gates, and the real
metric parsers (swap, memory_pressure) against captured output formats.
"""
import os
import subprocess
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from supervisor import (  # noqa: E402
    Metrics, PreflightFailure, Supervisor, _mem_free_percent,
    _swap_used_bytes, preflight,
)

GIB = 1024 ** 3
PHYS = 128 * GIB
OK = dict(phys_mem=lambda: PHYS, swap_used=lambda: 7 * GIB,
          mem_free_pct=lambda: 90.0, disk_free=lambda p: 40 * GIB,
          child_rss=lambda pid: 10 * GIB)


def _sup(metrics_overrides, interval=0.05, **kw):
    sup_kw = {k: v for k, v in metrics_overrides.items()
              if k in ("rss_free_frac", "rss_ceiling_gib")}
    m = dict(OK); m.update({k: v for k, v in metrics_overrides.items()
                            if k not in ("rss_free_frac", "rss_ceiling_gib")})
    metrics = Metrics(**m)
    child = subprocess.Popen(["sleep", "30"], preexec_fn=os.setsid)
    sup = Supervisor(child, metrics, "/tmp", interval=interval, grace_s=2.0,
                     swap_limit_gib=20.0,
                     mem_warning_pct=15.0, mem_critical_pct=5.0,
                     disk_min_gib=20.0, **sup_kw, **kw)
    return child, sup.start()


def _wait_result(sup, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = sup.result()
        if r and r["reason"]:
            break
        time.sleep(0.05)
    sup.stop()
    return sup.result()


def _cleanup(child):
    try:
        os.killpg(os.getpgid(child.pid), 9)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        child.wait(timeout=5)
    except Exception:
        pass


def test_rss_breach_kills_child():
    # default frac 0.9375 (120/128): 120 GiB RSS is exactly at the physical
    # bound and does NOT breach; 121 GiB does.
    child, sup = _sup({"child_rss": lambda pid: 121 * GIB})
    try:
        r = _wait_result(sup)
        assert r["reason"] and "rss" in r["reason"], r["reason"]
        assert child.poll() is not None, "child must be terminated on breach"
        assert r["peak_rss_gib"] > 120
    finally:
        _cleanup(child)


def test_swap_delta_breach_kills_child():
    n = {"swap": 7 * GIB}
    def swap():
        n["swap"] += 30 * GIB  # jump past the 20 GiB limit
        return n["swap"]
    child, sup = _sup({"swap_used": swap})
    try:
        r = _wait_result(sup)
        assert r["reason"] and "swap" in r["reason"]
        assert child.poll() is not None
        assert r["max_swap_delta_gib"] > 20
    finally:
        _cleanup(child)


def test_mem_pressure_warning_kills_child():
    child, sup = _sup({"mem_free_pct": lambda: 12.0})
    try:
        r = _wait_result(sup)
        assert r["reason"] and "WARNING" in r["reason"]
        assert child.poll() is not None
    finally:
        _cleanup(child)


def test_mem_pressure_critical_kills_child():
    child, sup = _sup({"mem_free_pct": lambda: 3.0})
    try:
        r = _wait_result(sup)
        assert r["reason"] and "CRITICAL" in r["reason"]
        assert child.poll() is not None
    finally:
        _cleanup(child)


def test_disk_breach_kills_child():
    child, sup = _sup({"disk_free": lambda p: 19 * GIB})
    try:
        r = _wait_result(sup)
        assert r["reason"] and "disk" in r["reason"]
        assert child.poll() is not None
        assert r["min_disk_free_gib"] < 20
    finally:
        _cleanup(child)


def test_monitor_exception_fails_closed():
    def boom():
        raise RuntimeError("metric source died")
    child, sup = _sup({"mem_free_pct": boom})
    try:
        r = _wait_result(sup)
        assert r["reason"] and "fail-closed" in r["reason"]
        assert child.poll() is not None, "monitor failure must kill child"
    finally:
        _cleanup(child)


def test_monitor_exception_before_first_sample_fails_closed():
    # phys_mem read happens before the loop: its failure must still kill
    child, sup = _sup({"phys_mem": lambda: 1 / 0})
    try:
        r = _wait_result(sup)
        assert r["reason"] and "fail-closed" in r["reason"]
        assert child.poll() is not None
    finally:
        _cleanup(child)


def test_clean_exit_no_kill():
    m = dict(OK)
    metrics = Metrics(**m)
    child = subprocess.Popen(["sleep", "0.4"], preexec_fn=os.setsid)
    sup = Supervisor(child, metrics, "/tmp", interval=0.05, grace_s=2.0).start()
    child.wait(timeout=10)
    time.sleep(0.5)
    sup.stop()
    r = sup.result()
    assert r is not None
    assert r["reason"] is None, f"clean exit must not report a breach: {r}"
    assert child.returncode == 0
    assert r["samples"] >= 1


def test_preflight_refuses_low_disk():
    m = dict(OK); m["disk_free"] = lambda p: 19 * GIB
    with pytest.raises(PreflightFailure, match="disk free"):
        preflight(Metrics(**m), "/tmp", disk_min_gib=20.0)


def test_preflight_refuses_critical_pressure():
    m = dict(OK); m["mem_free_pct"] = lambda: 2.0
    with pytest.raises(PreflightFailure, match="memory free"):
        preflight(Metrics(**m), "/tmp", mem_free_min_pct=5.0)


def test_preflight_metric_read_failure():
    m = dict(OK); m["swap_used"] = lambda: (_ for _ in ()).throw(OSError("nope"))
    with pytest.raises(PreflightFailure, match="swap"):
        preflight(Metrics(**m), "/tmp")


def test_preflight_ok_returns_baselines():
    checks = preflight(Metrics(**OK), "/tmp", disk_min_gib=20.0)
    assert checks["phys_mem_gib"] == 128.0
    assert checks["disk_free_gib_baseline"] == 40.0
    assert checks["mem_free_pct_baseline"] == 90.0


def test_supervisor_rejects_bad_thresholds():
    metrics = Metrics(**OK)
    child = subprocess.Popen(["sleep", "30"], preexec_fn=os.setsid)
    try:
        with pytest.raises(ValueError):
            Supervisor(child, metrics, "/tmp", mem_warning_pct=5.0,
                       mem_critical_pct=15.0)
    finally:
        _cleanup(child)


# ---- real parser tests (system available on this macOS, no model needed)

def test_preflight_mem_free_min_pct_gate():
    m = dict(OK); m["mem_free_pct"] = lambda: 30.0  # below 40% launch gate
    with pytest.raises(PreflightFailure, match="memory free"):
        preflight(Metrics(**m), "/tmp", mem_free_min_pct=40.0)


def test_spawn_supervised_passes_mem_free_gate():
    from supervisor import spawn_supervised
    m = dict(OK); m["mem_free_pct"] = lambda: 30.0
    with pytest.raises(PreflightFailure):
        spawn_supervised(["sleep", "1"], "/tmp", Metrics(**m), "/tmp",
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         mem_free_min_pct=40.0)


def test_rss_ceiling_105_gib_enforced():
    """Explicit ceiling below the 85%-of-phys value: 106 GiB breaches 105, 100 does not."""
    child, sup = _sup({"child_rss": lambda pid: 106 * GIB},
                      rss_free_frac=0.85, rss_ceiling_gib=105.0)
    try:
        r = _wait_result(sup)
        assert r["reason"] and "rss" in r["reason"]
        assert "105.0 GiB" in r["reason"], r["reason"]
        assert child.poll() is not None
    finally:
        _cleanup(child)


def test_rss_below_ceiling_survives():
    m = dict(OK); m["child_rss"] = lambda pid: 100 * GIB
    metrics = Metrics(**m)
    child = subprocess.Popen(["sleep", "0.8"], preexec_fn=os.setsid)
    sup = Supervisor(child, metrics, "/tmp", interval=0.05, grace_s=2.0,
                     rss_free_frac=0.85, rss_ceiling_gib=105.0).start()
    child.wait(timeout=10)
    time.sleep(0.5)
    sup.stop()
    r = sup.result()
    assert r["reason"] is None, f"100 GiB < 105 GiB ceiling must not kill: {r}"
    assert r["peak_rss_gib"] >= 99


# ---- 120 GiB effective-ceiling logic (user-approved 2026-11-11)

EFF_FRAC = 0.9375  # = 120/128: both supervisor bounds -> exactly 120 GiB


def test_effective_ceiling_exactly_120_gib_logic():
    """Pure threshold logic (model-free): min(phys*frac, explicit) must be
    exactly 120 GiB with the approved pair (128 GiB phys, frac 120/128,
    explicit 120 GiB); the old 85% bound (108.8) would have clamped it.
    Also verifies run_pipeline passes the matching pair."""
    phys = 128 * GIB
    frac, explicit = EFF_FRAC, 120.0
    eff = min(phys * frac, explicit * GIB)
    assert eff == 120 * GIB, f"effective ceiling {eff / GIB} GiB != 120"
    assert phys * 0.85 < 120 * GIB  # why the 85% bound had to move too
    from run_pipeline import GATES
    assert GATES["rss_ceiling_gib"] == 120.0
    import supervisor as _sup_mod
    assert _sup_mod.Supervisor.__init__.__defaults__[0] == EFF_FRAC


def test_rss_120_gib_boundary():
    """120.5 GiB breaches the 120 GiB effective ceiling (strict >), with both
    bounds at 120 GiB (frac 120/128 on 128 GiB phys)."""
    child, sup = _sup({"child_rss": lambda pid: 120 * GIB + 5 * 1024 ** 2},
                      rss_ceiling_gib=120.0)
    try:
        r = _wait_result(sup)
        assert r["reason"] and "rss" in r["reason"], r["reason"]
        assert "120.0 GiB" in r["reason"], r["reason"]
        assert child.poll() is not None
    finally:
        _cleanup(child)


def test_rss_120_gib_at_ceiling_survives():
    """119.5 GiB < 120 GiB effective ceiling: clean exit, no kill."""
    m = dict(OK); m["child_rss"] = lambda pid: 119.5 * GIB
    metrics = Metrics(**m)
    child = subprocess.Popen(["sleep", "0.8"], preexec_fn=os.setsid)
    sup = Supervisor(child, metrics, "/tmp", interval=0.05, grace_s=2.0,
                     rss_free_frac=EFF_FRAC, rss_ceiling_gib=120.0).start()
    child.wait(timeout=10)
    time.sleep(0.5)
    sup.stop()
    r = sup.result()
    assert r["reason"] is None, f"119.5 GiB < 120 GiB must not kill: {r}"
    assert r["peak_rss_gib"] >= 119.0


def test_120_gib_breach_kills_child():
    """Live (no model): child at 121 GiB breaches the 120 GiB effective
    ceiling and is terminated; reason reports the 120.0 GiB bound."""
    child, sup = _sup({"child_rss": lambda pid: 121 * GIB},
                      rss_ceiling_gib=120.0)
    try:
        r = _wait_result(sup)
        assert r["reason"] and "rss" in r["reason"], r["reason"]
        assert "120.0 GiB" in r["reason"], r["reason"]
        assert child.poll() is not None
    finally:
        _cleanup(child)


def test_independent_safeguards_unchanged():
    """The memory-pressure/swap/disk guards must still fire independently
    of the raised RSS ceiling: each breaches with RSS far BELOW 120 GiB."""
    child, sup = _sup({"child_rss": lambda pid: 50 * GIB,
                       "rss_ceiling_gib": 120.0, "mem_free_pct": lambda: 12.0})
    try:
        r = _wait_result(sup)
        assert "WARNING" in r["reason"], r["reason"]
    finally:
        _cleanup(child)
    child, sup = _sup({"child_rss": lambda pid: 50 * GIB,
                       "rss_ceiling_gib": 120.0, "mem_free_pct": lambda: 3.0})
    try:
        r = _wait_result(sup)
        assert "CRITICAL" in r["reason"], r["reason"]
    finally:
        _cleanup(child)
    n = {"swap": 7 * GIB}
    def swap():
        n["swap"] += 30 * GIB
        return n["swap"]
    child, sup = _sup({"child_rss": lambda pid: 50 * GIB,
                       "rss_ceiling_gib": 120.0, "swap_used": swap})
    try:
        r = _wait_result(sup)
        assert "swap" in r["reason"], r["reason"]
    finally:
        _cleanup(child)
    child, sup = _sup({"child_rss": lambda pid: 50 * GIB,
                       "rss_ceiling_gib": 120.0, "disk_free": lambda p: 19 * GIB})
    try:
        r = _wait_result(sup)
        assert "disk" in r["reason"], r["reason"]
    finally:
        _cleanup(child)



def test_pilot_gate_peak_rss():
    from run_pipeline import pilot_gate
    dec = {"slice_s": 1832.4, "pilot_s": 300.0}
    # near-ceiling pilot with healthy pressure + mps -> parts may proceed
    st = {"pilot": {"status": "done", "wall_s": 600,
                   "supervisor": {"min_mem_free_pct": 30.0},
                   "meta_summary": {"gen_s": 300.0, "peak_rss_gib": 104.0,
                                    "device": "mps:0"}}}
    assert pilot_gate(st, dec) is None
    # same pilot but system pressure dropped to warning territory -> stop
    st["pilot"]["supervisor"] = {"min_mem_free_pct": 12.0}
    assert "memory free" in pilot_gate(st, dec)


def test_pilot_gate_rejects_non_mps():
    from run_pipeline import pilot_gate
    st = {"pilot": {"status": "done", "wall_s": 600,
                   "supervisor": {"min_mem_free_pct": 30.0},
                   "meta_summary": {"gen_s": 300.0, "peak_rss_gib": 80.0,
                                    "device": "cpu"}}}
    assert "not mps" in pilot_gate(st, {"slice_s": 1832.4, "pilot_s": 300.0})


def test_device_string_regression_mps0():
    """The live pilot failed with 'model not on mps: mps:0' — regression guard."""
    from infer_part import is_mps_device
    assert is_mps_device("mps:0")
    assert is_mps_device("mps")
    assert not is_mps_device("cpu")
    import torch
    assert is_mps_device(torch.device("mps", 0))
    assert torch.device("mps", 0).type == "mps"
    assert not is_mps_device(torch.device("cpu"))


def test_pilot_gate_extreme_implied_time():
    from run_pipeline import pilot_gate
    # 3560 s gen on 5 min audio -> 6.03 h implied per part (> 6 h cap)
    st = {"pilot": {"status": "done", "wall_s": 3600,
                   "meta_summary": {"gen_s": 3560.0, "peak_rss_gib": 80.0,
                                    "device": "mps"}}}
    assert "implies" in pilot_gate(st, {"slice_s": 1832.4, "pilot_s": 300.0})


def test_child_rss_real_includes_child_and_descendants():
    """Real ps: tree sum must include a real grandchild that allocates ~400 MiB,
    and must match the independent per-pid `ps -o rss` sum within 10%."""
    import subprocess as _sp
    from supervisor import _child_rss_bytes
    hold_code = "import time; x = bytearray(400 * 1024 * 1024); time.sleep(60)"
    py = sys.executable
    child = _sp.Popen([py, "-c",
                       "import subprocess,sys,time; "
                       f"c = subprocess.Popen([sys.executable, '-c', {hold_code!r}]); "
                       "time.sleep(60)"], preexec_fn=os.setsid)
    try:
        time.sleep(3.0)  # let the grandchild actually allocate
        tree = _child_rss_bytes(child.pid)
        # the tree must reflect the grandchild's ~400 MiB, far above the
        # two small python processes' own RSS
        assert tree > 300 * 1024 ** 2, f"tree rss {tree / 1024 ** 2:.0f} MiB too small"
        # independent cross-check: sum `ps -o rss=` for child + grandchild
        out = _sp.run(["ps", "-eo", "pid=,ppid=,rss="], capture_output=True,
                      text=True, check=True).stdout
        ppid_of, rss_of = {}, {}
        for line in out.splitlines():
            p = line.split()
            if len(p) >= 3:
                ppid_of[int(p[0])] = int(p[1])
                rss_of[int(p[0])] = int(p[2]) * 1024
        targets = {child.pid}
        changed = True
        while changed:
            changed = False
            for c, par in ppid_of.items():
                if par in targets and c not in targets:
                    targets.add(c)
                    changed = True
        expected = sum(rss_of.get(t, 0) for t in targets)
        assert len(targets) >= 2, "grandchild not found in process tree"
        assert abs(tree - expected) / expected < 0.10, \
            f"tree {tree / 1024 ** 2:.0f} MiB vs ps sum {expected / 1024 ** 2:.0f} MiB"
    finally:
        try:
            os.killpg(os.getpgid(child.pid), 9)
        except (ProcessLookupError, PermissionError):
            pass
        child.wait(timeout=10)


def test_startup_monitor_failure_terminates_owned_child():
    """Startup failure, as observed live (monitor exception on the very first
    sample): a real owned child (sleep, own session) must be terminated and
    the reason must say fail-closed. Real ps is exercised via the metrics
    object's other (unbroken) sources."""
    from supervisor import _child_rss_bytes  # noqa: F401  (import-path regression guard)
    calls = {"n": 0}

    def rss_crash_on_first(pid):
        calls["n"] += 1
        raise UnboundLocalError(
            "cannot access local variable 'total' (reproduces live pilot abort)")

    metrics = Metrics(child_rss=rss_crash_on_first)
    child = subprocess.Popen(["sleep", "60"], preexec_fn=os.setsid)
    sup = Supervisor(child, metrics, "/tmp", interval=0.2, grace_s=2.0).start()
    try:
        r = None
        t0 = time.time()
        while time.time() - t0 < 15:
            r = sup.result()
            if r and r["reason"]:
                break
            time.sleep(0.1)
        assert r is not None and r["reason"], "expected a fail-closed stop"
        assert "fail-closed" in r["reason"]
        assert "UnboundLocalError" in r["reason"]
        assert calls["n"] >= 1
        assert child.poll() is not None, "owned child must be terminated"
    finally:
        _cleanup(child)


def test_midrun_monitor_failure_after_real_sample_terminates_child():
    """First sample real (ps works), then the RSS source dies: still fail-closed,
    and the real RSS must have been recorded before the crash."""
    from supervisor import _child_rss_bytes
    calls = {"n": 0}

    def rss_then_crash(pid):
        calls["n"] += 1
        real = _child_rss_bytes(pid)  # real ps output on first call
        if calls["n"] >= 2:
            raise RuntimeError("monitor source died mid-run")
        return real

    metrics = Metrics(child_rss=rss_then_crash)
    child = subprocess.Popen(["sleep", "60"], preexec_fn=os.setsid)
    sup = Supervisor(child, metrics, "/tmp", interval=0.2, grace_s=2.0).start()
    try:
        r = None
        t0 = time.time()
        while time.time() - t0 < 15:
            r = sup.result()
            if r and r["reason"]:
                break
            time.sleep(0.1)
        assert r is not None and r["reason"], "expected a fail-closed stop"
        assert "fail-closed" in r["reason"]
        assert calls["n"] >= 2, "first (real-ps) sample must have succeeded"
        assert child.poll() is not None, "owned child must be terminated"
        assert r["peak_rss_bytes"] > 0, "real RSS must have been sampled before crash"
    finally:
        _cleanup(child)


def test_monitor_real_metrics_smoke():
    """Real macOS metrics, benign child: must sample cleanly with no breach."""
    metrics = Metrics()
    child = subprocess.Popen(["sleep", "1.5"], preexec_fn=os.setsid)
    sup = Supervisor(child, metrics, "/tmp", interval=0.3, grace_s=2.0).start()
    child.wait(timeout=10)
    time.sleep(1.0)
    sup.stop()
    r = sup.result()
    assert r is not None
    assert r["reason"] is None, f"benign run must not breach: {r}"
    assert r["samples"] >= 1
    assert r["peak_rss_bytes"] > 0
    assert r["min_mem_free_pct"] is not None
    assert r["min_disk_free_gib"] is not None


def test_ru_maxrss_unit_semantics_macos():
    """macOS ru_maxrss is in BYTES: allocating 200 MiB must land the
    /1024**3 conversion inside a sane GiB band (catches MiB-as-GiB bugs)."""
    import resource
    x = bytearray(200 * 1024 ** 2)
    x[0] = 1  # touch
    gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3
    assert 0.1 <= gib < 8.0, f"ru_maxrss/1024**3 out of band: {gib}"  # noqa: F841 (x kept alive)


def test_swap_parser_matches_real_output():
    val = _swap_used_bytes()
    assert 0 <= val < 100 * GIB  # sane range on a 128 GiB machine


def test_mem_free_percent_parser_matches_real_output():
    val = _mem_free_percent()
    assert 0.0 <= val <= 100.0
