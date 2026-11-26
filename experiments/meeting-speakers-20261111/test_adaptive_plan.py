"""Tests for adaptive_plan.py — exact cover, recursion bound, failure
handling, uniqueness of labels. Model-free (no torch, no audio)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_plan as ap  # noqa: E402


RATE = 16000
TOTAL = 5497 * RATE  # ~91 min of 16k samples


def test_grid_exact_cover():
    grid = ap.build_grid(TOTAL, RATE)
    assert grid[0][0] == 0
    assert grid[-1][1] == TOTAL
    for (a, b), (c, d) in zip(grid, grid[1:]):
        assert b == c, "tiles must be contiguous"
        assert b > a
    # 300 s intervals: 5497/300 = 18.32 -> 19 intervals, last clamped (297 s)
    assert len(grid) == 19
    assert grid[-1][1] - grid[-1][0] == TOTAL - 18 * 300 * RATE


def test_grid_rejects_bad_input():
    with pytest.raises(ValueError):
        ap.build_grid(0, RATE)
    with pytest.raises(ValueError):
        ap.build_grid(TOTAL, 0)


def test_mid_split_interior_and_balanced():
    (a, m), (m2, b) = ap.mid_split(0, 300 * RATE, RATE)
    assert m == m2
    assert 0 < m < 300 * RATE
    # sample-exact half: 150.0 s each
    assert (m - 0) / RATE == pytest.approx(150.0)
    assert (b - m) / RATE == pytest.approx(150.0)
    # 301 s odd-second interval: halves differ by at most 1 sample
    (a1, m1), (m1b, b1) = ap.mid_split(0, 301 * RATE, RATE)
    assert m1 == m1b
    assert abs((m1 / RATE) - (b1 / RATE - m1 / RATE)) <= 1.0 / RATE


def test_labels_unique_and_stable():
    p = ap.Plan(TOTAL, RATE)
    labs = [l for l in p.order]
    assert len(set(labs)) == len(labs)
    # same range re-derived gives same label (deterministic)
    assert ap.label_for(0, 300 * RATE, 0) == p.nodes[labs[0]]["label"]


def test_split_replaces_parent_and_keeps_cover():
    p = ap.Plan(TOTAL, RATE)
    first = p.order[0]
    n0 = p.nodes[first]
    la, lb = p.split(first)
    assert p.nodes[first]["status"] == "superseded"
    a, b = p.nodes[la], p.nodes[lb]
    assert a["a"] == n0["a"] and b["b"] == n0["b"] and a["b"] == b["a"]
    assert a["depth"] == 1 and b["depth"] == 1
    assert a["parent"] == first and b["parent"] == first
    # child labels must not collide with any OTHER node's label
    assert la not in {p.nodes[l]["label"] for l in p.order
                      if l not in (la, lb)}
    # coverage accounting invariant: success samples + gap samples = total
    cov = p.coverage()
    assert cov["success_samples"] + cov["gap_samples"] == TOTAL
    # children pending -> the whole parent range is an honest gap
    gaps = cov["gap_ranges_s"]
    assert any(g["start_s"] <= n0["a"] / RATE + 1e-3 and
               g["end_s"] >= n0["b"] / RATE - 1e-3 for g in gaps)
    # nothing succeeded yet -> the entire waveform is one merged gap
    assert cov["gap_samples"] == TOTAL
    assert gaps == [{"start_s": 0.0, "end_s": 5497.0}]


def test_recursion_bound_min_75s():
    p = ap.Plan(600 * RATE, RATE)  # two 300 s intervals
    first = p.order[0]
    la, lb = p.split(first)            # 150 s
    l1, l2 = p.split(la)               # 75 s
    n75 = p.nodes[l1]
    assert (n75["b"] - n75["a"]) / RATE == pytest.approx(75.0)
    with pytest.raises(ValueError):
        p.split(l1)                     # depth 2: cannot split below 75 s
    with pytest.raises(ValueError):
        p.split(l2)


def test_min_failure_marks_unresolved_others_continue():
    p = ap.Plan(900 * RATE, RATE)  # three 300 s intervals
    first = p.order[0]
    la, lb = p.split(first)
    l1, l2 = p.split(la)
    p.mark_unresolved(l1, "loop at 75s")
    assert p.nodes[l1]["status"] == "unresolved"
    assert l2 in p.pending()           # sibling still pending
    assert lb in p.pending()           # independent interval continues
    cov = p.coverage()
    # exact sample accounting: gaps == total (nothing succeeded yet)
    assert cov["gap_samples"] == 900 * RATE
    assert cov["success_samples"] + cov["gap_samples"] == 900 * RATE
    # the unresolved 75 s node's range is contained in a gap
    n1 = p.nodes[l1]
    gaps = cov["gap_ranges_s"]
    assert any(g["start_s"] <= n1["a"] / RATE + 1e-3 and
               g["end_s"] >= n1["b"] / RATE - 1e-3 for g in gaps)


def test_success_coverage_no_gap():
    p = ap.Plan(600 * RATE, RATE)  # two 300 s intervals
    for l in p.order:
        p.mark_success(l)
    cov = p.coverage()
    assert cov["success_samples"] == 600 * RATE
    assert cov["gap_ranges_s"] == []
    # two 300 s base intervals, each its own success range
    assert cov["success_count"] == 2
    assert cov["success_samples"] + cov["gap_samples"] == 600 * RATE
    assert p.all_settled()


def test_full_success_is_exact_accounting():
    p = ap.Plan(600 * RATE, RATE)
    for l in p.order:
        p.mark_success(l)
    assert p.coverage()["exact_full_wave_accounted"] is True


def test_sibling_successes_are_both_reported_no_false_gap():
    p = ap.Plan(300 * RATE, RATE)
    la, lb = p.split(p.order[0])
    p.mark_success(la)
    p.mark_success(lb)
    cov = p.coverage()
    # both adjacent 150 s successes reported as their own intervals;
    # no false gap between them (gap list is empty)
    assert cov["success_count"] == 2
    assert cov["success_samples"] == 300 * RATE
    assert [(g["start_s"], g["end_s"]) for g in cov["success_ranges_s"]] == \
        [(0.0, 150.0), (150.0, 300.0)]
    assert cov["gap_ranges_s"] == []
    assert cov["success_samples"] + cov["gap_samples"] == 300 * RATE


def test_superseded_parent_excluded_from_success():
    p = ap.Plan(600 * RATE, RATE)
    la, lb = p.split(p.order[0])
    p.mark_success(la)
    p.mark_success(lb)
    p.mark_success(p.order[1])
    cov = p.coverage()
    # sibling pair + second base interval = 3 success ranges
    assert cov["success_count"] == 3
    assert cov["success_samples"] == 600 * RATE
    # the parent label itself never appears as a success range
    parent = p.order[0]
    for g in cov["success_ranges_s"]:
        assert parent not in g["label"].split("+")
    assert cov["success_samples"] + cov["gap_samples"] == 600 * RATE


def test_split_eligibility_semantics():
    # EOS done, no loop -> not eligible
    assert not ap.is_split_eligible({"status": "done", "loop_detected": False})
    # loop (live stop) -> eligible
    assert ap.is_split_eligible({"status": "loop"})
    # truncated non-EOS -> eligible
    assert ap.is_split_eligible({"status": "truncated"})
    # resource failure -> NOT eligible (driver HALTs instead)
    assert not ap.is_split_eligible(
        {"status": "failed", "error": "supervisor: child rss ... > ceiling"})


def test_stats_summary_counts():
    p = ap.Plan(600 * RATE, RATE)
    la, lb = p.split(p.order[0])
    p.mark_success(la)
    p.mark_unresolved(lb)
    p.mark_success(p.order[1])
    s = ap.stats_summary(p)
    # nodes: 2 base + 2 children = 4
    assert s == {"total_nodes": 4, "success": 2, "superseded": 1,
                 "unresolved": 1, "failed": 0}


def test_max_new_tokens_table_covers_all_depths():
    assert set(ap.MAX_NEW_TOKENS) == {300.0, 150.0, 75.0}
    # tokens scale with interval length (loosely)
    assert ap.MAX_NEW_TOKENS[300.0] > ap.MAX_NEW_TOKENS[150.0] > \
        ap.MAX_NEW_TOKENS[75.0]
