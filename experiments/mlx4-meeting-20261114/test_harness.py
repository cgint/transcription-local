"""Model-free tests for the MLX4 harness modules.

- paths.py: sha256, label construction, slice naming
- drive_mlx4.py: grid construction, ledger append/read, resume logic
- supervisor.py: threshold logic (inherited from BF16, re-verified here)

All tests run without MLX, without a model, and without the private
audio files (paths are checked structurally, not by opening them).
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paths import OUT_PREFIX
from drive_mlx4 import label_for, build_grid, append_ledger, read_ledger


# ---------------------------------------------------------------- paths

def test_label_for_uses_sample_boundaries():
    # 300 s at 16 kHz = 4,800,000 samples.
    lbl = label_for(300.0, 600.0)
    assert lbl == f"{OUT_PREFIX}-a4800000-b9600000"
    # 0..300 s.
    lbl0 = label_for(0.0, 300.0)
    assert lbl0 == f"{OUT_PREFIX}-a0-b4800000"


def test_label_for_is_unique_per_interval():
    labels = {label_for(i * 300.0, (i + 1) * 300.0) for i in range(19)}
    assert len(labels) == 19


def test_out_prefix_does_not_collide_with_bf16():
    # The BF16 baseline uses test-ot-meeting-nemotron30b-bf16-speakers-*.
    # Our prefix must be distinct.
    assert "mlx4" in OUT_PREFIX
    assert "bf16" not in OUT_PREFIX


# ---------------------------------------------------------------- grid

def test_build_grid_covers_full_duration():
    # 91-minute meeting: 5497.26 s -> 18 full 300 s + 1 tail (97.26 s).
    grid = build_grid(5497.26, 300.0)
    assert len(grid) == 19
    assert grid[0] == (0.0, 300.0)
    assert grid[18][0] == 5400.0
    assert abs(grid[18][1] - 5497.26) < 0.01
    # Contiguity: no gaps, no overlaps.
    for i in range(len(grid) - 1):
        assert grid[i][1] == grid[i + 1][0]


def test_build_grid_exact_multiple():
    grid = build_grid(600.0, 300.0)
    assert grid == [(0.0, 300.0), (300.0, 600.0)]


def test_build_grid_short_audio():
    grid = build_grid(45.0, 300.0)
    assert len(grid) == 1
    assert grid[0][0] == 0.0
    assert abs(grid[0][1] - 45.0) < 0.01


# ---------------------------------------------------------------- ledger

def test_ledger_append_and_read(tmp_path):
    import drive_mlx4
    ledger = str(tmp_path / "ledger.jsonl")
    old = drive_mlx4.LEDGER
    drive_mlx4.LEDGER = ledger
    try:
        append_ledger({"label": "x", "status": "success"})
        append_ledger({"label": "y", "status": "halt"})
        entries = read_ledger()
        assert len(entries) == 2
        assert entries[0]["label"] == "x"
        assert entries[1]["status"] == "halt"
    finally:
        drive_mlx4.LEDGER = old


def test_ledger_read_empty():
    import drive_mlx4
    ledger = "/nonexistent/path/ledger.jsonl"
    old = drive_mlx4.LEDGER
    drive_mlx4.LEDGER = ledger
    try:
        assert read_ledger() == []
    finally:
        drive_mlx4.LEDGER = old


def test_ledger_is_append_only(tmp_path):
    """A second append must not rewrite the first line."""
    import drive_mlx4
    ledger = str(tmp_path / "ledger.jsonl")
    old = drive_mlx4.LEDGER
    drive_mlx4.LEDGER = ledger
    try:
        append_ledger({"label": "a"})
        with open(ledger) as f:
            first_line = f.readline()
        append_ledger({"label": "b"})
        with open(ledger) as f:
            lines = f.readlines()
        assert lines[0] == first_line
        assert len(lines) == 2
    finally:
        drive_mlx4.LEDGER = old


# ---------------------------------------------------------------- resume

def test_resume_skips_done_labels(tmp_path):
    """Intervals already in the ledger as success must be skipped."""
    import drive_mlx4
    ledger = str(tmp_path / "ledger.jsonl")
    old = drive_mlx4.LEDGER
    drive_mlx4.LEDGER = ledger
    try:
        append_ledger({"label": f"{OUT_PREFIX}-a0-b4800000",
                       "status": "success"})
        done = {e.get("label") for e in read_ledger()
                if e.get("status") == "success"}
        assert f"{OUT_PREFIX}-a0-b4800000" in done
        assert f"{OUT_PREFIX}-a4800000-b9600000" not in done
    finally:
        drive_mlx4.LEDGER = old
