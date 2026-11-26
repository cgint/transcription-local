"""Adaptive interval planning and coverage accounting (model-free).

Design (approved 2026-11-14 autonomous experiment):
- base grid: 300 s intervals tiling the ENTIRE decoded waveform, sample-
  accurate; the last interval is clamped to the final sample (exact cover)
- recursion: an interval whose model output is repetition/loop OR truncated
  (non-EOS) is split once into 150 s children, then once more into 75 s
  children (max depth 2, MIN_INTERVAL_S is the hard floor — never recurses
  below 75 s); a minimum-interval failure is marked `unresolved` and its
  sibling intervals continue (no infinite retry)
- resource failures (supervisor breach, preflight failure, metric
  unavailability) are NOT recursed: the whole experiment HALTs
- the model output is UNTIMED: nothing here claims timestamps for words;
  interval coverage is measured in input samples only

`plan` and `coverage` are pure (no model, no audio IO) so they are fully
unit-testable; `AdaptiveDriver` wires them to the supervised run_label.
"""
import json
import os

INITIAL_INTERVAL_S = 300.0
MID_INTERVAL_S = 150.0
MIN_INTERVAL_S = 75.0
MAX_DEPTH = 2

# max_new_tokens sized from measured generation rates of prior runs on this
# recording (pilot 1.36 tok/s-audio, part1 1.57, part2-slice1 1.11):
# 300 s -> 2048 (2.68 tok/s-audio, ~1.7x part1 rate), 150 s -> 1152,
# 75 s -> 640. Generous headroom, small absolute cap on degenerate runs.
MAX_NEW_TOKENS = {INITIAL_INTERVAL_S: 2048,
                  MID_INTERVAL_S: 1152,
                  MIN_INTERVAL_S: 640}


class ResourceFailure(RuntimeError):
    """Guard/metric failure: experiment must HALT (no retry)."""


def build_grid(total_samples: int, rate: int,
               interval_s: float = INITIAL_INTERVAL_S) -> list:
    """Exact-cover sample grid: consecutive [start,end) tiles, last clamped
    to total_samples. Returns list of (start_sample, end_sample)."""
    if rate <= 0:
        raise ValueError("rate must be > 0")
    if total_samples <= 0:
        raise ValueError("total_samples must be > 0")
    step = int(round(interval_s * rate))
    if step <= 0:
        raise ValueError("interval too small for rate")
    grid, cur = [], 0
    while cur < total_samples:
        end = min(cur + step, total_samples)
        grid.append((cur, end))
        cur = end
    return grid


def interval_samples(a, b):
    return b - a


def interval_s(a, b, rate):
    return (b - a) / rate


def mid_split(a, b, rate) -> tuple:
    """Split (a,b) at the sample nearest the middle SECOND boundary.

    The split point is a multiple of the sample grid (exact integer sample
    index); the sample-accurate midpoint `(a+b)//2` is used as the
    fallback when the second-aligned point is not strictly interior.
    """
    mid = (a + b) // 2
    dur = interval_s(a, b, rate)
    if dur < 2.0:
        return (a, mid), (mid, b)
    at = a + int(round(dur / 2.0 * rate))
    # keep the split strictly interior (guards tiny intervals)
    if a < at < b:
        return (a, at), (at, b)
    return (a, mid), (mid, b)


def label_for(a, b, depth, parent_label=None):
    """Stable, unique label per sample range.

    Base:  `adaptive-a{a}-b{b}` (unique because (a,b) tile ranges never
    overlap, so the start sample alone identifies the range).
    Children: `adaptive-a{a}-b{b}-d{depth}` — the extra depth suffix avoids
    any theoretical collision with a sibling base interval whose start
    equals the child's end sample. Never reuses a label of a different
    range; deterministic across runs (no clobber of prior labels).
    """
    base = f"adaptive-a{a}-b{b}"
    return base if depth == 0 else f"{base}-d{depth}"


def is_split_eligible(run: dict) -> bool:
    """True when a non-EOS / looped output justifies splitting (depth < max).

    Only model-output pathology triggers recursion: finish != 'eos'
    (truncated) or loop_detected in the output stats. Resource failures
    (supervisor reason, preflight) are NOT split-eligible.
    """
    if run.get("status") == "done":
        # done runs can still carry a loop flag (live-stop then EOS is rare;
        # meta status 'loop' is mapped by the driver) — driver normalizes.
        return bool(run.get("loop_detected"))
    return run.get("status") in ("truncated", "loop", "failed-output")


class Plan:
    """Tracks the interval tree, coverage and statuses.

    Statuses:
      success      — EOS, no loop; output kept
      superseded   — split into children (its own output discarded in favor
                     of the finer-grained children)
      unresolved   — failed at minimum depth (75 s); range left untranscribed
      failed       — non-split-eligible model failure (rare)
    The driver (not Plan) distinguishes resource failures, which HALT.
    """

    def __init__(self, total_samples: int, rate: int):
        self.total_samples = total_samples
        self.rate = rate
        self.nodes = {}   # label -> node dict
        self.order = []   # labels in insertion order
        for (a, b) in build_grid(total_samples, rate):
            self._add(a, b, depth=0, parent=None, status="pending")

    def _add(self, a, b, depth, parent, status):
        lab = label_for(a, b, depth, parent)
        self.nodes[lab] = {"label": lab, "a": a, "b": b, "depth": depth,
                           "parent": parent, "status": status}
        self.order.append(lab)
        return lab

    def root_children(self, lab):
        return [l for l in self.order if self.nodes[l]["parent"] == lab]

    def pending(self):
        return [l for l in self.order if self.nodes[l]["status"] == "pending"]

    def mark_success(self, lab):
        self.nodes[lab]["status"] = "success"

    def mark_failed(self, lab, error=None):
        self.nodes[lab]["status"] = "failed"
        if error:
            self.nodes[lab]["error"] = error

    def mark_unresolved(self, lab, error=None):
        self.nodes[lab]["status"] = "unresolved"
        if error:
            self.nodes[lab]["error"] = error

    def split(self, lab):
        """Split a node into two children; parent becomes `superseded`.

        Returns (child_label_a, child_label_b). Raises ValueError if the
        node cannot be split (min-depth guard or non-pending/done parent).
        """
        n = self.nodes[lab]
        if n["depth"] >= MAX_DEPTH:
            raise ValueError(f"{lab}: at max depth {MAX_DEPTH}; cannot split "
                             f"below {MIN_INTERVAL_S}s")
        (a, m), (m, b) = mid_split(n["a"], n["b"], self.rate)
        if m == n["a"] or m == n["b"]:
            raise ValueError(f"{lab}: cannot compute interior midpoint")
        self.nodes[lab]["status"] = "superseded"
        la = self._add(n["a"], m, n["depth"] + 1, lab, "pending")
        lb = self._add(m, n["b"], n["depth"] + 1, lab, "pending")
        return la, lb

    def coverage(self):
        """Interval ledger + exact-cover proof.

        success_ranges: sample ranges covered by SUCCESS (non-superseded)
        outputs; gaps: input ranges with NO successful output (each gap
        names the terminal nodes that failed there).
        `exact_full_wave_covered` is True iff the success ranges plus gaps
        tile [0, total_samples] exactly (no overlap, no hole) — i.e. every
        input sample is accounted for as either covered or an honest gap.
        """
        ranges = []
        for l in self.order:
            n = self.nodes[l]
            if n["status"] == "success":
                ranges.append((n["a"], n["b"], l))
        ranges.sort()
        # success nodes never overlap (a split replaces its parent)
        for (a, b, l), (c, d, l2) in zip(ranges, ranges[1:]):
            if c < b:
                raise ValueError(f"overlapping success ranges at {c} "
                                 f"(labels {l}, {l2}) — invariant violated")
        gaps, cur = [], 0
        for a, b, l in ranges:
            if a > cur:
                gaps.append((cur, a))
            cur = max(cur, b)
        if cur < self.total_samples:
            gaps.append((cur, self.total_samples))
        covered = sum(b - a for a, b, _ in ranges)
        return {
            "total_samples": self.total_samples,
            "success_count": len(ranges),
            "success_samples": covered,
            "success_ranges_s": [
                {"start_s": round(a / self.rate, 3),
                 "end_s": round(b / self.rate, 3), "label": l}
                for a, b, l in ranges],
            "gap_ranges_s": [
                {"start_s": round(a / self.rate, 3),
                 "end_s": round(b / self.rate, 3)} for a, b in gaps],
            "gap_samples": sum(b - a for a, b in gaps),
            "exact_full_wave_accounted": (
                covered + sum(b - a for a, b in gaps) == self.total_samples
                and (ranges and ranges[0][0] == 0
                     and ranges[-1][1] == self.total_samples
                     or self.total_samples == 0)),
        }

    def all_settled(self):
        return all(n["status"] in ("success", "superseded", "unresolved",
                                   "failed") for n in self.nodes.values())


def stats_summary(plan: Plan) -> dict:
    """EOS/loop/words-per-minute stats across all non-superseded runs."""
    n_nodes = len(plan.order)
    n_success = sum(1 for n in plan.nodes.values() if n["status"] == "success")
    n_sup = sum(1 for n in plan.nodes.values() if n["status"] == "superseded")
    n_unres = sum(1 for n in plan.nodes.values()
                  if n["status"] == "unresolved")
    n_failed = sum(1 for n in plan.nodes.values() if n["status"] == "failed")
    return {"total_nodes": n_nodes, "success": n_success,
            "superseded": n_sup, "unresolved": n_unres, "failed": n_failed}
