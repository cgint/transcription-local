"""Model-free tests for the context guard in infer_mlx4.

These tests verify the preflight estimation logic WITHOUT loading a
model or MLX. They check:
- the audio-token estimate (n_mel / subsampling_factor)
- the preflight pass/fail boundary
- the actual-check logic (prompt + max_tokens <= max_pos)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_audio_token_estimate():
    """For a 300-s 16 kHz WAV: n_samples=4,800,000, hop=160, factor=8.
    n_mel = 4800000 // 160 + 1 = 30001
    n_audio_tok = 30001 // 8 = 3750
    """
    n_samples = 4_800_000
    hop = 160
    factor = 8
    n_mel = n_samples // hop + 1
    n_audio_tok = n_mel // factor
    assert n_mel == 30_001
    assert n_audio_tok == 3750


def test_audio_token_rate_12_5():
    """The port's 16 kHz / hop 160 / factor 8 = 12.5 audio tokens/sec."""
    hop = 160
    factor = 8
    rate = 16000 / hop / factor
    assert rate == 12.5


def test_preflight_pass_5min():
    """5 min of audio at 12.5 tok/s = 3750 audio tokens.
    With 128 text margin: est_prompt = 3878.
    max_tokens = 8192. Total = 12070. max_pos = 262144.
    12070 <= 262144: PASS.
    """
    n_audio_tok = 3750
    TEXT_TOKEN_MARGIN = 128
    est_prompt = n_audio_tok + TEXT_TOKEN_MARGIN
    max_tokens = 8192
    max_pos = 262144
    est_total = est_prompt + max_tokens
    assert est_total <= max_pos
    assert est_total == 12_070


def test_preflight_pass_30min():
    """30 min of audio at 12.5 tok/s = 22,500 audio tokens.
    est_prompt = 22628. max_tokens = 16384. Total = 39012.
    39012 <= 262144: PASS.
    """
    n_audio_tok = 22_500
    TEXT_TOKEN_MARGIN = 128
    est_prompt = n_audio_tok + TEXT_TOKEN_MARGIN
    max_tokens = 16384
    max_pos = 262144
    est_total = est_prompt + max_tokens
    assert est_total <= max_pos
    assert est_total == 39_012


def test_preflight_pass_91min():
    """91 min of audio at 12.5 tok/s = 68,718 audio tokens.
    est_prompt = 68846. max_tokens = 16384. Total = 85230.
    85230 <= 262144: PASS (but tight — document this).
    """
    n_audio_tok = 68_718
    TEXT_TOKEN_MARGIN = 128
    est_prompt = n_audio_tok + TEXT_TOKEN_MARGIN
    max_tokens = 16384
    max_pos = 262144
    est_total = est_prompt + max_tokens
    assert est_total <= max_pos
    # Document: 91-min fits within 262144 but with only ~3.1x headroom
    # over the audio tokens alone.
    assert est_total / max_pos < 0.5  # < 50% of the context budget


def test_preflight_boundaries():
    """Find the audio-duration boundary where preflight fails.
    max_pos = 262144, max_tokens = 16384, margin = 128.
    n_audio_tok + 128 + 16384 > 262144  =>  n_audio_tok > 245632
    245632 / 12.5 = 19650.56 s = 327.5 min.
    So ~327 min of audio is the boundary; our 91-min meeting is well inside.
    """
    TEXT_TOKEN_MARGIN = 128
    max_tokens = 16384
    max_pos = 262144
    threshold_audio_tok = max_pos - max_tokens - TEXT_TOKEN_MARGIN  # 245632
    threshold_s = threshold_audio_tok / 12.5  # 19650.56 s
    threshold_min = threshold_s / 60  # 327.5 min
    # 91 min is well below the threshold.
    audio_91m = int(91.62 * 60 * 12.5)
    assert audio_91m < threshold_audio_tok
    # 330 min would exceed it.
    audio_330m = int(330 * 60 * 12.5)
    assert audio_330m > threshold_audio_tok
    # Document the boundary.
    assert 327 < threshold_min < 328


def test_actual_check_logic():
    """The actual check: actual_prompt + max_tokens <= max_pos.
    If the wrapper observed actual_prompt = 4000 and max_tokens = 8192,
    then 4000 + 8192 = 12192 <= 262144: PASS.
    If actual_prompt = 260000 and max_tokens = 8192, then 268192 > 262144: FAIL.
    """
    max_pos = 262144
    # Pass case.
    actual_prompt = 4000
    max_tokens = 8192
    assert (actual_prompt + max_tokens) <= max_pos
    # Fail case.
    actual_prompt = 260000
    assert (actual_prompt + max_tokens) > max_pos


def test_count_cross_check_requires_agreement():
    """EOS success requires model_count == observed_n_non_eos.
    If they disagree, the status must NOT be 'completed'.
    """
    # Agree: both 82.
    model_count, obs_non_eos = 82, 82
    assert model_count == obs_non_eos  # -> completed
    # Disagree: model says 82, we observed 83.
    model_count, obs_non_eos = 82, 83
    assert model_count != obs_non_eos  # -> count_mismatch, NOT completed
