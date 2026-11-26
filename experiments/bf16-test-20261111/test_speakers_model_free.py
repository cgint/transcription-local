"""test_speakers_model_free.py — verify the adapted speaker-attributed prompt and the
output-handling path WITHOUT loading the 30B model (processor only, offline).

Model-free pre-run gate (task requirement). Asserts:
  1. The speaker prompt is EXACTLY the model-card prompt (README 1269-1305).
  2. processor.apply_chat_template (the OFFICIAL speaker-attributed call: add_generation_prompt,
     enable_thinking=False, return_dict) builds valid model inputs from the LOCAL clip path —
     no network, audio embedded (input_features present), batch of 1.
  3. The clip is a local 20s 16kHz mono WAV.
  4. Output handling: processor.extract_speaker_dict parses a fabricated speaker-tagged string
     into one dict per turn, and _tag_stats counts tags without exposing text.
  5. The final deliverable is absent (no-overwrite precondition before the heavy run).

Run:  cd project/scratch/bf16-test-20261111 && uv run python test_speakers_model_free.py
"""
import json
import re
import wave

from paths import EVIDENCE
from paths_speakers import CLIP_SPK, FINAL_TRANSCRIPT
from infer_speakers import PROMPT, _tag_stats

MODEL_CARD_PROMPT = (
    "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write "
    "numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."
)

results = {}


def test_prompt_is_model_card_prompt():
    assert PROMPT == MODEL_CARD_PROMPT, "speaker prompt diverges from the model-card prompt (README 1269-1305)"
    results["prompt_is_model_card_prompt"] = "PASS"


def test_clip_local_20s():
    assert CLIP_SPK.exists(), f"clip missing: {CLIP_SPK}"
    w = wave.open(str(CLIP_SPK), "rb")
    dur = w.getnframes() / w.getframerate()
    assert 19.0 <= dur <= 21.0, f"clip duration {dur}s"
    assert w.getframerate() == 16000 and w.getnchannels() == 1, "expected 16kHz mono"
    results["clip"] = {"duration_s": round(dur, 2), "sr": w.getframerate(), "ch": w.getnchannels()}


def test_chat_template_builds_inputs():
    from transformers import AutoProcessor
    from paths_speakers import MODEL_DIR

    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "audio", "path": str(CLIP_SPK)},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=True, return_dict=True, enable_thinking=False
    )
    keys = sorted(k for k in inputs.keys())
    assert hasattr(inputs, "input_ids"), f"no input_ids in {keys}"
    shape = list(inputs.input_ids.shape)
    assert shape[0] == 1 and shape[1] > 0, f"unexpected input_ids shape {shape}"
    # Audio must be embedded from the local path (no network): some audio feature tensor present.
    audio_key = next((k for k in keys if k in ("input_features", "input_features_mask", "feature_attention_mask")), None)
    assert audio_key is not None, f"no audio feature tensor in {keys}"
    results["chat_template"] = {
        "input_ids_shape": shape,
        "input_keys": keys,
        "audio_key": audio_key,
        "prompt_len_for_slice": shape[1],
    }


def test_output_handling_speaker_dict():
    from transformers import AutoProcessor
    from paths_speakers import MODEL_DIR

    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    # Fabricated, tag-only structure (no real transcript content) to exercise the parse path.
    sample = "<spk:0> First utterance here. <spk:1> Second utterance. <spk:0> Third utterance."
    turns = processor.extract_speaker_dict(sample)
    assert isinstance(turns, (list, tuple)), f"extract_speaker_dict returned {type(turns)}"
    assert len(turns) >= 1, "expected at least one speaker turn"
    stats = _tag_stats(sample)
    assert stats["tag_occurrences"] == 3, f"tag count {stats}"
    assert stats["distinct_tags"] == 2, f"distinct tags {stats}"
    assert "<spk:0>" in stats["per_tag_count"] and "<spk:1>" in stats["per_tag_count"]
    results["output_handling"] = {
        "turns_parsed": len(turns),
        "tag_stats": stats,
        "turn_keys": sorted(list(turns[0].keys())) if turns and isinstance(turns[0], dict) else None,
    }


def test_deliverable_absent():
    assert not FINAL_TRANSCRIPT.exists(), f"deliverable already exists (would overwrite): {FINAL_TRANSCRIPT}"
    results["deliverable_absent"] = "PASS"


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    fns = [test_prompt_is_model_card_prompt, test_clip_local_20s, test_chat_template_builds_inputs,
           test_output_handling_speaker_dict, test_deliverable_absent]
    for fn in fns:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            results[fn.__name__] = f"FAIL: {type(e).__name__}: {e}"
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
            continue
        if fn.__name__ not in results:
            results[fn.__name__] = "PASS"
        print(f"PASS {fn.__name__}")
    (EVIDENCE / "speakers_model_free.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    failed = [k for k, v in results.items() if isinstance(v, str) and v.startswith("FAIL")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
