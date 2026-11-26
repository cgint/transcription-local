"""Model-free regression tests for the _RepStop token-feeding contract
(2026-11-14 slice1 false-stop incident).

The HF StoppingCriteria receives the CUMULATIVE sequence
(prompt + all generated so far) at every decode step. _RepStop must feed
each newly generated token to the RepMonitor EXACTLY ONCE (only the tail
beyond the last-consumed length). The buggy pattern — feeding
`input_ids[0, prompt_len:]` every step — overcounts N(N+1)/2 tokens and
makes the monitor see an artificial repeat stream: on the observed 35-step
false stop it fed exactly 630 = 35*36/2 tokens and requested a stop at
614, killing a healthy 22-word output.

No model, no MPS: the _RepStop class is extracted from infer_part.py via
AST (so importing infer_part and its heavy deps is never required) and
driven with plain integer "tensors" (objects with the same indexing/shape
contract the class uses).
"""
import ast
import os
import re
import sys

import pytest  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rep_monitor import RepMonitor  # noqa: E402


PROMPT = 100
PROMPT_TOK = 0


# ------------------------------------------------------ extract _RepStop

def _extract_replstop():
    src = open(os.path.join(HERE, "infer_part.py")).read()
    tree = ast.parse(src)
    cls = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_RepStop":
            cls = node
            break
    assert cls is not None, "_RepStop class not found in infer_part.py"
    mod = ast.Module(body=[cls], type_ignores=[])
    ns = {"RepMonitor": RepMonitor}
    exec(compile(mod, "infer_part.py:_RepStop", "exec"), ns)
    return ns["_RepStop"]


RepStop = _extract_replstop()


class _FakeIds:
    """Minimal stand-in for the cumulative input_ids tensor: 2-D indexing
    ``ids[0, a:b]`` and ``shape[-1]`` — exactly the surface _RepStop uses."""

    def __init__(self, seq):
        self._seq = list(seq)

    def __getitem__(self, key):
        row, sl = key
        assert row == 0
        return _ListWithToList(self._seq[sl])

    @property
    def shape(self):
        return (1, len(self._seq))


class _ListWithToList(list):
    """list slice stand-in for a torch 1-D tensor slice (.tolist())."""

    def tolist(self):
        return list(self)


def _drive(steps_seqs, prompt_len=PROMPT):
    """Feed the stopper a series of cumulative sequences (prompt + growing
    tail) as HF would at each decode step; return (stopper, monitor, calls)."""
    m = RepMonitor()
    stopper = RepStop(m)
    stopper.set_prompt_len(prompt_len)
    results = []
    for seq in steps_seqs:
        results.append(stopper(_FakeIds([PROMPT_TOK] * prompt_len + seq), None))
    return stopper, m, results


def test_stopper_feeds_each_token_exactly_once():
    """50 distinct generated tokens over 50 steps: monitor must see exactly
    50 tokens (the bug saw 50*51/2 = 1275) and must NOT request a stop."""
    gens = list(range(1, 51))  # all distinct
    steps = [gens[: i + 1] for i in range(50)]
    stopper, m, results = _drive(steps)
    assert m._n == 50, (
        f"monitor consumed {m._n} tokens; expected 50 (cumulative-prefix "
        f"overcount bug would give 1275)")
    assert not any(results), "healthy stream must not trigger a stop"
    assert m.report()["stop_requested_at"] is None


def test_stopper_stops_on_genuine_loop():
    """A real rigid loop in the actual token stream must still trigger a
    stop (the fix must not blind the monitor)."""
    loop = [101, 202, 303, 404]
    full = loop * 300  # 1200 tokens
    steps = [full[: i + 1] for i in range(0, 1200, 8)]  # 8 tokens/step
    stopper, m, results = _drive(steps)
    rep = m.report()
    assert rep["loop_detected"], f"genuine loop must be detected: {rep}"
    assert rep["stop_requested_at"] is not None
    assert 1100 <= m._n <= 1200, (
        f"tokens fed ~once each (stop latched mid-stream at "
        f"{rep['stop_requested_at']}): {m._n}")
    # stop fires the first time it is requested and stays latched after
    first_true = results.index(True)
    assert all(results[first_true:]), (
        "once requested, the stop flag must stay True for every later call")
    assert not any(results[:first_true])


def test_stopper_idempotent_on_stale_or_same_length_call():
    """Criteria may be called multiple times per step with an unchanged
    sequence: no duplicate feeding, no spurious stop, state unchanged."""
    gens = list(range(1, 61))
    stopper, m, results = _drive([
        gens[:10],
        gens[:10],     # duplicate call, same length
        gens[:20],
        gens[:20],     # duplicate call, same length
        gens[:30],
    ])
    assert m._n == 30, f"duplicate calls must not double-feed: {m._n}"
    assert not any(results)
    assert stopper._seen == 30 + PROMPT


def test_observed_false_stop_signature_not_reproduced():
    """Replay the observed healthy 35-token output profile: 35 DISTINCT
    tokens (real 22-word German sentence cadence, tags sparse) over 35
    steps must NOT trigger a stop. The buggy code fed 630 tokens here and
    requested a stop at 614."""
    gens = list(range(1, 36))
    steps = [gens[: i + 1] for i in range(35)]
    stopper, m, results = _drive(steps)
    assert m._n == 35, (
        f"expected exactly 35 fed tokens (bug signature was 630 = 35*36/2): "
        f"{m._n}")
    assert not any(results), "the 35-token false stop must not recur"


def test_source_pattern_guard():
    """Source-level guard: the buggy whole-prefix feed pattern must not
    reappear; the tail-only contract must be present."""
    src = open(os.path.join(HERE, "infer_part.py")).read()
    assert "input_ids[0, self._prompt_len:]" not in src, (
        "buggy cumulative-prefix feed pattern is back")
    # the fix: feed only the tail beyond self._seen
    assert re.search(r"input_ids\[0,\s*self\._seen\s*:\s*cur_len\]", src)
    assert "self._seen = cur_len" in src
    # prompt length still recorded (set_prompt_len)
    assert "def set_prompt_len" in src
