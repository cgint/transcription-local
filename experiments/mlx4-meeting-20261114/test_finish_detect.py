"""Model-free tests for finish_detect (EOS vs cap detection).

These tests never import MLX or load a model. They exercise:
- the observation bookkeeping (wrap_stream) against synthetic token streams
  that mimic the port's generate_step contract exactly
- the monkey-patch install/restore cycle on a fake module namespace
- classify_finish for every termination shape, including the ambiguous
  "EOS exactly at max_tokens" edge (which by the port's contract must be
  reported as 'eos', since the port breaks BEFORE counting that token)
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finish_detect import (EOSObservation, classify_finish, install_tracking,
                           tracked_generate_step, wrap_stream)


# ---------------------------------------------------------------- helpers

def _fake_generate_stream(tokens):
    """Mimic the port's generate_step: yield (token, None) per token.

    The real primitive yields every decoded token INCLUDING the terminating
    EOS token (the consumer breaks after consuming it); here we simply yield
    the full list. `max_tokens` is not enforced — the caller supplies the
    exact token list that the port would have produced.
    """
    for t in tokens:
        yield t, None


def _run_wrap(tokens, eos_ids, max_tokens):
    obs = EOSObservation(eos_ids)
    out = list(wrap_stream(obs, _fake_generate_stream(tokens)))
    return obs, out


# ---------------------------------------------------------------- wrap_stream

def test_wrap_stream_eos_before_cap():
    # 5 non-EOS tokens then EOS (id 11); cap 100.
    obs, out = _run_wrap([1, 2, 3, 4, 5, 11], eos_ids=[11], max_tokens=100)
    assert obs.eos_terminated is True
    assert obs.eos_token_id == 11
    assert obs.n_non_eos == 5
    assert obs.n_yielded == 6
    assert [t for t, _ in out] == [1, 2, 3, 4, 5, 11]
    assert classify_finish(obs, 100) == "eos"


def test_wrap_stream_cap_exhaustion_no_eos():
    # Exactly max_tokens non-EOS tokens, no EOS id ever yielded.
    # (Token ids 1..19; eos id is 11 so use ids that exclude 11.)
    tokens = list(range(1, 20))  # 19 tokens, none equal 11... wait 11 is in 1..19
    # Correct: pick 20 ids that do NOT include 11.
    tokens = [i for i in range(1, 22) if i != 11]  # 20 tokens, no 11
    obs, out = _run_wrap(tokens, eos_ids=[11], max_tokens=20)
    assert obs.eos_terminated is None
    assert obs.n_non_eos == 20
    assert obs.n_yielded == 20
    assert len(out) == 20
    assert classify_finish(obs, 20) == "max_tokens"


def test_wrap_stream_eos_exactly_at_cap_is_still_eos():
    # The ambiguous edge: the 20th (== max_tokens-th) decoded token is the
    # EOS id itself. The port's loop `while count != max_tokens` would have
    # terminated on the cap anyway, but the LAST yielded token was EOS.
    # By the port's break-before-count convention the model DID reach EOS,
    # so the correct classification is 'eos' — NOT 'max_tokens'.
    obs, out = _run_wrap([i for i in range(1, 20) if i != 11] + [11],
                         eos_ids=[11], max_tokens=20)
    assert obs.eos_terminated is True
    assert obs.n_non_eos == 18
    assert obs.n_yielded == 19
    assert classify_finish(obs, 20) == "eos"


def test_wrap_stream_empty_stream():
    obs, out = _run_wrap([], eos_ids=[11], max_tokens=16)
    assert obs.eos_terminated is None
    assert obs.n_non_eos == 0
    assert obs.n_yielded == 0
    assert classify_finish(obs, 16) == "no_output"


def test_wrap_stream_preserves_logprobs():
    # logprobs payloads must pass through untouched.
    pairs = [(1, "lp1"), (2, "lp2"), (11, "lp3")]
    obs = EOSObservation([11])
    out = list(wrap_stream(obs, iter(pairs)))
    assert out == pairs
    assert obs.eos_terminated is True


def test_observation_as_dict_roundtrip():
    obs = EOSObservation([11, 50])
    obs.eos_terminated = True
    obs.eos_token_id = 50
    obs.n_non_eos = 3
    obs.n_yielded = 4
    d = obs.as_dict()
    assert d == {"eos_terminated": True, "eos_token_id": 50,
                 "n_non_eos": 3, "n_yielded": 4}
    # eos ids are normalized to a frozenset of ints
    assert obs.eos_ids == frozenset({11, 50})


# ---------------------------------------------------------------- classify_finish

def test_classify_exhausted_is_never_completed():
    obs = EOSObservation([11])
    obs.eos_terminated = None
    obs.n_non_eos = 7
    obs.n_yielded = 7
    # Fewer than the cap, no EOS — abnormal per the port contract.
    assert classify_finish(obs, 16) == "exhausted"


def test_classify_no_output():
    obs = EOSObservation([11])
    assert classify_finish(obs, 16) == "no_output"


# ---------------------------------------------------------------- install/restore

class _FakeModelModule:
    """Mimic the relevant part of the nemotron_transcribe module namespace."""

    def __init__(self):
        self.calls = []

        def _fake_generate_step(prompt, model, *, max_tokens=256, **kw):
            self.calls.append((prompt, max_tokens))
            yield 7, None
            yield 11, None

        self.generate_step = _fake_generate_step
        self._original = _fake_generate_step


def test_install_tracking_replaces_and_restores():
    import finish_detect
    mod = _FakeModelModule()
    obs = EOSObservation([11])
    real = finish_detect._original_generate_step
    finish_detect._original_generate_step = lambda: _fake_primitive
    restore = install_tracking(mod, obs)
    try:
        assert mod.generate_step is not mod._original
        # Calling the patched name must route through tracked_generate_step
        # and record the EOS observation.
        out = list(mod.generate_step(None, None, max_tokens=64))
        assert [t for t, _ in out] == [7, 11]
        assert obs.eos_terminated is True
        assert obs.n_non_eos == 1
    finally:
        finish_detect._original_generate_step = real
        restore()
    assert mod.generate_step is mod._original, "restore() must put the original back"
    # After restore, calling the original does not touch the observation.
    obs2 = EOSObservation([11])
    list(mod.generate_step(None, None, max_tokens=64))
    assert obs2.eos_terminated is None


def _fake_primitive(prompt, model, *, max_tokens=256, **kw):
    yield 7, None
    yield 11, None


def test_restore_is_idempotent():
    mod = _FakeModelModule()
    restore = install_tracking(mod, EOSObservation([11]))
    restore()
    restore()  # second call must be a no-op
    assert mod.generate_step is mod._original


def test_tracked_generate_step_delegates_to_installed_original():
    # tracked_generate_step must call the SAME primitive the model would.
    # We simulate by monkey-patching `_ORIGINAL_GENERATE_STEP` in the
    # finish_detect namespace with a deterministic fake.
    import finish_detect

    captured = {}

    def _fake(prompt, model, *, max_tokens=256, sampler=None,
              logits_processors=None, max_kv_size=None, prompt_cache=None,
              prefill_step_size=2048, prompt_progress_callback=None,
              input_embeddings=None):
        captured.update(prompt=prompt, max_tokens=max_tokens,
                        prefill_step_size=prefill_step_size)
        yield 1, None
        yield 11, None

    real = finish_detect._original_generate_step
    finish_detect._original_generate_step = lambda: _fake
    try:
        obs = EOSObservation([11])
        out = list(tracked_generate_step(
            "P", "M", max_tokens=42, eos_obs=obs,
            prefill_step_size=128))
    finally:
        finish_detect._original_generate_step = real
    assert captured == {"prompt": "P", "max_tokens": 42, "prefill_step_size": 128}
    assert [t for t, _ in out] == [1, 11]
    assert obs.eos_terminated is True
    assert obs.n_non_eos == 1
