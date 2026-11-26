"""Genuine-EOS vs token-cap detection for the pinned mlx-audio runtime.

WHY THIS EXISTS (verified against the pinned source, rev
92decb7577878ef8e9274c1a7e33084760be03aa):

  mlx_audio/stt/models/nemotron_transcribe/nemotron_transcribe.py,
  `Model._generate_stream`:

      for token, _ in generate_step(...):
          if token in self.config.eos_token_id:
              break                     # EOS: `count` is NOT incremented
          count += 1
          ...
      yield StreamingResult(..., is_final=True,
                            generation_tokens=count, ...)

  So the final `is_final=True` result is emitted BOTH when the model reached a
  genuine EOS token AND when generation stopped exactly at `max_tokens`
  (the loop in `mlx_audio.lm.generate.generate_step` runs `while count !=
  max_tokens`). `is_final` alone therefore cannot distinguish "the model
  finished" from "we hit the cap", and `generation_tokens == max_tokens` is
  equally ambiguous (EOS could land exactly on the Nth token).

THE FIX (observability-only, no computation altered):

  An `EOSTrackedGenerateStep` wrapper re-implements the identical
  `mlx_audio.lm.generate.generate_step` contract (same arguments, same
  yielded `(token, logprobs)` pairs, same prefill/decode mechanics) while
  recording — before the EOS break — the true number of non-EOS decoded
  tokens and whether the terminating token was an EOS id. It is wired in by
  monkey-patching the module-level name `generate_step` in
  `nemotron_transcribe` (the model calls it by that name); the wrapper then
  delegates ALL actual compute to the imported original
  `mlx_audio.lm.generate.generate_step` primitive, so token selection,
  sampling, KV cache, prefill chunking and logits processors are byte-for-
  byte the port's own code path. Nothing is dropped or edited: the wrapper
  yields exactly what the original yields, in the same order.

  The model's own `if token in eos: break` is left untouched and remains the
  authoritative termination; the wrapper only observes the token stream.

Classification (see `classify_finish`):
  - eos          : the terminating yielded token was an EOS id
  - max_tokens   : exactly max_tokens non-EOS tokens were generated and the
                   terminating token was NOT an EOS id (cap reached)
  - exhausted    : fewer than max_tokens non-EOS tokens and the terminating
                   token was not an EOS id (abnormal: the upstream contract
                   says this cannot happen; reported, never 'completed')
"""
class EOSObservation:
    """Observation state shared between a wrapper invocation and the run.

    Attributes:
        eos_terminated : bool | None  — True once the stream ended on an EOS id
        n_non_eos      : int         — count of yielded non-EOS tokens
        n_yielded      : int         — total tokens yielded (incl. the last)
        eos_token_id   : int | None  — the terminating EOS token (if any)
    """

    def __init__(self, eos_ids):
        self.eos_ids = frozenset(int(i) for i in eos_ids)
        self.eos_terminated = None
        self.n_non_eos = 0
        self.n_yielded = 0
        self.eos_token_id = None

    def as_dict(self):
        return {
            "eos_terminated": self.eos_terminated,
            "n_non_eos": self.n_non_eos,
            "n_yielded": self.n_yielded,
            "eos_token_id": self.eos_token_id,
        }


def wrap_stream(eos_obs: EOSObservation, stream):
        """Wrap a raw generate_step generator with EOS observation.

        `stream` must be the generator returned by
        `_ORIGINAL_GENERATE_STEP(...)` (already constructed). Yields the same
        `(token, logprobs)` pairs while recording observation state.
        """
        for token, logprobs in stream:
            ti = token
            eos_obs.n_yielded += 1
            if int(ti) in eos_obs.eos_ids:
                eos_obs.eos_terminated = True
                eos_obs.eos_token_id = int(ti)
            else:
                eos_obs.n_non_eos += 1
            yield token, logprobs


def _original_generate_step():
    """Lazily import the port's generation primitive.

    Deferred (not imported at module load) so this module stays importable
    without MLX installed — model-free tests stub this instead.
    """
    from mlx_audio.lm import generate as _lm_gen
    return _lm_gen.generate_step


def tracked_generate_step(prompt, model, *, max_tokens=256, sampler=None,
                          logits_processors=None, max_kv_size=None,
                          prompt_cache=None, prefill_step_size=2048,
                          prompt_progress_callback=None,
                          input_embeddings=None,
                          eos_obs: EOSObservation):
    """The actual installed replacement: identical semantics + observation.

    Note: `max_tokens` must be > 0 for the model's own loop contract; the
    port's `generate()` rejects max_tokens < 0 already.
    """
    stream = _original_generate_step()(
        prompt, model,
        max_tokens=max_tokens,
        sampler=sampler,
        logits_processors=logits_processors,
        max_kv_size=max_kv_size,
        prompt_cache=prompt_cache,
        prefill_step_size=prefill_step_size,
        prompt_progress_callback=prompt_progress_callback,
        input_embeddings=input_embeddings,
    )
    yield from wrap_stream(eos_obs, stream)


def install_tracking(model_module, eos_obs: EOSObservation):
    """Monkey-patch `generate_step` in `model_module` (nemotron_transcribe).

    `model_module` must already expose `mlx_audio.lm.generate.generate_step`
    in its namespace (the port's model module does, imported at the top of
    `nemotron_transcribe.py`). Returns a restore() callable that puts the
    original back. The model's `_generate_stream` resolves `generate_step`
    from the module namespace at call time, so this is sufficient; generation
    compute is unchanged.
    """
    original = model_module.generate_step
    assert original is not None, "model_module does not import generate_step"

    def _tracked(*args, **kwargs):
        return tracked_generate_step(*args, **kwargs, eos_obs=eos_obs)

    model_module.generate_step = _tracked
    restored = {"done": False}

    def restore():
        if not restored["done"]:
            model_module.generate_step = original
            restored["done"] = True

    return restore


def classify_finish(obs: EOSObservation, max_tokens: int) -> str:
    """Classify how generation terminated (no transcript text involved)."""
    if obs.eos_terminated:
        # The terminating token was an EOS id. By the port's loop structure
        # this implies the loop stopped before max_tokens were consumed.
        return "eos"
    if obs.n_non_eos >= max_tokens:
        return "max_tokens"
    if obs.n_yielded == 0:
        return "no_output"
    return "exhausted"  # abnormal: fewer tokens than cap, no EOS
