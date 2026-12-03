from demo_core import PALETTE, UNLABELLED, agreement, to_demo_json


def test_agreement_perfect_with_relabel():
    a = [{"s": 0, "e": 2, "spk": 1}, {"s": 3, "e": 5, "spk": 2}]
    b = [{"s": 0, "e": 2, "spk": 9}, {"s": 3, "e": 5, "spk": 4}]
    r = agreement(a, b, 6)
    assert r["speech_frame_agree"] == 1.0 and r["mapping_ours_to_ref"] == {1: 9, 2: 4}


def test_to_demo_json_adapts_diarscribe_output():
    src = {
        "meta": {"source": "call.m4a", "duration": 10.0},
        "speakers": [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}],
        "segments": [{"start": 0.0, "end": 4.0, "speaker_id": 1}],
        "words": [{"word": "Hello", "start": 0.1, "end": 0.4, "speaker_id": 1}],
    }
    out = to_demo_json(src, title="Demo", start="10:00", end="10:10")
    assert out["meta"]["title"] == "Demo"
    assert out["meta"]["unlabelled_color"] == UNLABELLED
    assert out["speakers"][0] == {"id": 1, "name": "Alice", "color": PALETTE[0]}
    assert out["segments"] == [{"s": 0.0, "e": 4.0, "spk": 1}]
    assert out["words"] == [{"w": "Hello", "s": 0.1, "e": 0.4, "spk": 1}]
