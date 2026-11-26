"""TDD tests for the BF16 test. Red-first: these must fail before the env/model work is proven,
then pass once the recognition + inference scripts actually succeed.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIFY_JSON = HERE / "evidence" / "verify.json"
INFER_JSON = HERE / "evidence" / "infer.json"


def test_processor_and_model_recognition():
    """verify.py ran offline against the local dir and recognized both processor and model."""
    assert VERIFY_JSON.exists(), f"missing {VERIFY_JSON}; run: uv run verify.py"
    log = json.loads(VERIFY_JSON.read_text())
    assert log["processor"] == "Nemotron3_5TranscribeProcessor", f"processor: {log['processor']}"
    assert log["model"] == "Nemotron3_5TranscribeForConditionalGeneration", f"model: {log['model']}"
    assert log["weights_dtype"] == "torch.bfloat16", f"dtype: {log['weights_dtype']}"
    assert log["input_ids_shape"][0] == 1
    assert log["offline"] is True
    assert log["trust_remote_code"] is False


def test_clip_is_local_20s():
    from paths import CLIP

    import wave

    w = wave.open(str(CLIP), "rb")
    dur = w.getnframes() / w.getframerate()
    assert 19.0 <= dur <= 21.0, f"clip duration {dur}s"


def test_mps_bf16_inference_succeeded():
    assert INFER_JSON.exists(), f"missing {INFER_JSON}; run: uv run infer.py"
    log = json.loads(INFER_JSON.read_text())
    assert log["device"] == "mps"
    assert log["weights_dtype"] == "torch.bfloat16"
    assert "mps" in log["param_device"], f"param_device: {log['param_device']} (asserts actual BF16 placement, not a guess)"
    assert log["generate_s"] is not None and log["generate_s"] > 0
    assert log["new_token_count"] > 0
    assert log["transcript_words"] > 0
    assert Path(log["transcript_path"]).exists()
    # objective quality: a 20s clip should yield a real transcript, not 0 tokens
    assert log["transcript_chars"] >= 10, "transcript too short to be a real transcription"


def test_watchdog_did_not_kill():
    log = json.loads(INFER_JSON.read_text())
    assert log["watchdog"]["reason"] is None, f"watchdog triggered: {log['watchdog']}"
