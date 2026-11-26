"""Tests for seam.py — model-free, no audio fixtures needed (synthetic PCM)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seam  # noqa: E402


def pcm(*segments):
    """segments: list of (n_samples, amplitude)."""
    out = []
    for n, amp in segments:
        out.extend([amp] * n)
    return out


RATE = 16000


def test_rms_empty_is_zero():
    assert seam.rms([], 0, 5) == 0.0
    assert seam.rms([1] * 10, 5, 5) == 0.0


def test_rms_matches_amplitude():
    assert seam.rms([3000] * 100, 0, 100) == 3000.0


def test_classify_silence_nearby():
    # 20 s: 5 s silence, 5 s loud (5..10 s), 10 s silence
    audio = pcm((5 * RATE, 0), (5 * RATE, 20000), (10 * RATE, 0))
    r = seam.classify_seam(audio, RATE, 15.0)  # seam in the quiet zone
    assert r["classification"] == "silence_nearby"
    assert r["energy_rms"] == 0.0
    assert r["quiet_point_s"] is not None


def test_classify_mid_energy():
    # seam in the loud zone, quiet zones at the ends
    audio = pcm((8 * RATE, 0), (24 * RATE, 20000), (8 * RATE, 0))
    r = seam.classify_seam(audio, RATE, 20.0)
    assert r["classification"] == "mid-energy"
    assert r["energy_rms"] > 10000


def test_classify_unmeasurable_without_audio():
    r = seam.classify_seam([], RATE, 10.0)
    assert r["classification"] == "unmeasurable"
    assert r["energy_rms"] is None


def test_quiet_point_is_local_minimum():
    # loud everywhere except a 2-s dip at 30 s
    audio = pcm((29 * RATE, 20000), (2 * RATE, 50), (2 * RATE, 20000))
    r = seam.classify_seam(audio, RATE, 31.0)
    assert r["quiet_point_s"] is not None
    assert abs(r["quiet_point_s"] - 30.0) < 5.0


def test_nudge_respects_radius():
    assert seam.nudge_to_quiet(100.0, 103.0) == 103.0
    assert seam.nudge_to_quiet(100.0, 100.0) == 100.0
    assert seam.nudge_to_quiet(100.0, 115.0) == 100.0  # > max_nudge
    assert seam.nudge_to_quiet(100.0, None) == 100.0


def test_nudge_never_invents_timing_beyond_measured():
    # nudge only moves to a measured quiet point, never elsewhere
    assert seam.nudge_to_quiet(0.0, 0.0) == 0.0
    assert seam.nudge_to_quiet(5497.0, 5497.0) == 5497.0
