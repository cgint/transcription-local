"""Unit tests for overlay.py (synthetic words only — no meeting text)."""
import json

import pytest

import overlay as ov


def mk(text, t0=0.0, spk=0, step=0.5):
    return [{"id": i, "w": w, "s": round(t0 + i * step, 2), "e": round(t0 + i * step + 0.4, 2), "spk": spk}
            for i, w in enumerate(text.split())]


P = ov.Params()


def prop(ids, new, old=None):
    d = {"ids": ids, "new": new}
    if old is not None:
        d["old"] = old
    return d


def test_norm_and_similarity():
    assert ov.norm_text("Qwen 3,") == "qwen3"
    assert ov.norm_text("Würde") == "wurde"
    assert ov.similarity("Quin 3", "Qwen 3") >= 0.6
    assert ov.similarity("Tabelle", "Liste") < 0.6
    assert ov.similarity("you", "aber") < 0.6


def test_accepts_plausible_replacement_and_projects():
    words = mk("wir nutzen Quin 3 dafür")
    o = ov.Overlay()
    rec = o.consider(prop([2, 3], "Qwen 3", "Quin 3"), words, now=10.0, params=P, run=1, model="m", prompt_ver="p1")
    assert rec["status"] == "applied" and rec["old"] == "Quin 3" and rec["new"] == "Qwen 3"
    assert rec["t0"] == words[2]["s"] and rec["t1"] == words[3]["e"] and rec["version"] == 1
    v = o.view(words)
    assert v[2]["text"] == "Qwen 3" and v[2]["corrected"] and v[2]["orig"] == "Quin"
    assert v[3]["elided"] and v[3]["text"] == ""
    assert v[0]["text"] == "wir" and not v[0]["corrected"]
    assert o.text(words) == "wir nutzen Qwen 3 dafür"


def test_guard_rejects_implausible_and_logs_it():
    words = mk("die Tabelle ist da")
    o = ov.Overlay()
    rec = o.consider(prop([1], "Liste"), words, 10.0, P, 1, "m", "p1")
    assert rec["status"] == "rejected" and rec["reason"] == "similarity"
    assert o.view(words)[1]["text"] == "Tabelle"
    assert len(o.records) == 1  # rejected proposals stay in the log


def test_rejections_window_recent_background_old_span():
    words = mk("a b c d e f g h", spk=0)
    words[4]["spk"] = -1
    o = ov.Overlay()
    def r(p, now=100.0, params=P):
        return o.consider(p, words, now, params, 1, "m", "p1")["reason"]
    assert r(prop([1], "bb"), now=1000.0) == "outside_window"        # older than the window
    assert r(prop([7], "hh"), now=4.0) == "too_recent"               # ends within 2 s of now
    assert r(prop([4], "ee")) == "background"
    assert r(prop([99], "x")) == "unknown_id"
    assert r(prop([0, 1, 2, 3], "abcd")) == "too_long"
    assert r(prop([0, 2], "ac")) == "not_contiguous"
    assert r(prop([1], "b c d e f")) == "too_long_new"
    assert r(prop([1], "")) == "empty"
    assert r(prop([1], "b!")) == "noop"                              # punctuation only
    assert r(prop([1], "xxxxxx")) == "similarity"
    assert r(prop([1], "bb", old="zzz")) == "old_mismatch"
    assert r(prop([], "bb")) == "no_ids"


def test_final_pass_has_no_window_or_lag():
    words = mk("a b c")
    o = ov.Overlay()
    p = ov.Params(window_s=None, edit_lag_s=0.0)
    assert o.consider(prop([1], "bb"), words, 1000.0, p, 1, "m", "p1")["status"] == "applied"


def test_newer_proposal_replaces_older_and_versions_count():
    words = mk("wir sehen Quin Dre")
    o = ov.Overlay()
    o.consider(prop([2, 3], "Quen Drei"), words, 50.0, P, 1, "m", "p1")
    r2 = o.consider(prop([2, 3], "Qwen Drei"), words, 60.0, P, 2, "m", "p1")
    assert r2["version"] == 2
    assert o.text(words) == "wir sehen Qwen Drei"
    assert len(o.active) == 1
    assert [x["status"] for x in o.records] == ["applied", "applied"]


def test_partial_overlap_supersedes_whole_older_record():
    words = mk("wir sehen Quin Dre jetzt")
    o = ov.Overlay()
    o.consider(prop([2, 3], "Qwen Drei"), words, 50.0, P, 1, "m", "p1")
    o.consider(prop([3], "Drei"), words, 60.0, P, 2, "m", "p1")
    # the first record is gone completely: word 2 is back to its source, word 3 shows the new record
    assert o.text(words) == "wir sehen Quin Drei jetzt"
    assert o.view(words)[2]["text"] == "Quin" and not o.view(words)[2]["corrected"]


def test_same_proposal_again_is_unchanged_no_new_version():
    words = mk("wir sehen Kwen")
    o = ov.Overlay()
    o.consider(prop([2], "Qwen"), words, 50.0, P, 1, "m", "p1")
    r = o.consider(prop([2], "qwen"), words, 60.0, P, 2, "m", "p1")
    assert r["status"] == "rejected" and r["reason"] == "unchanged"


def test_revert_to_source_is_recorded_and_flip_flop_is_disputed():
    words = mk("wir sehen Kwen")
    o = ov.Overlay()
    o.consider(prop([2], "Qwen"), words, 50.0, P, 1, "m", "p1")
    rev = o.consider(prop([2], "Kwen"), words, 60.0, P, 2, "m", "p1")
    assert rev["status"] == "applied" and rev["kind"] == "revert"
    assert o.text(words) == "wir sehen Kwen"
    assert o.view(words)[2]["disputed"]                        # source -> B -> source is a flip-flop (source counts as A)
    o.consider(prop([2], "Qwen"), words, 70.0, P, 3, "m", "p1")
    v = o.view(words)[2]
    assert v["text"] == "Qwen" and v["disputed"] and v["version"] == 3


def test_flip_flop_a_b_a_is_disputed():
    words = mk("wir sehen Kwen")
    o = ov.Overlay()
    o.consider(prop([2], "Qwen"), words, 50.0, P, 1, "m", "p1")
    o.consider(prop([2], "Gwen"), words, 60.0, P, 2, "m", "p1")
    assert not o.view(words)[2]["disputed"]                    # A(src) -> B -> C: just a revision
    o.consider(prop([2], "Qwen"), words, 70.0, P, 3, "m", "p1")  # B again
    assert o.view(words)[2]["disputed"] and o.view(words)[2]["text"] == "Qwen"


def test_jsonl_roundtrip_is_append_only(tmp_path):
    words = mk("wir sehen Kwen")
    path = tmp_path / "ov.jsonl"
    o = ov.Overlay(path)
    o.consider(prop([2], "Qwen"), words, 50.0, P, 1, "m", "p1", ctx={"name": "t", "sha": "ab", "hits": ["Qwen 3"]})
    o.consider(prop([0], "zzzzzz"), words, 50.0, P, 1, "m", "p1")
    lines = path.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["ctx"]["hits"] == ["Qwen 3"]
    o2 = ov.Overlay.load(path)
    assert o2.text(words) == "wir sehen Qwen" and len(o2.records) == 2


def test_parse_response_lenient():
    ok = '{"corrections":[{"ids":[3,4],"old":"a b","new":"c d"}]}'
    assert ov.parse_response(ok) == ([{"ids": [3, 4], "old": "a b", "new": "c d"}], True)
    fenced = "Hier:\n```json\n{\"corrections\":[{\"id\":5,\"new\":\"x\"}]}\n```"
    props, okp = ov.parse_response(fenced)
    assert okp and props == [{"ids": [5], "new": "x"}]
    assert ov.parse_response("kein json") == ([], False)
    assert ov.parse_response('{"corrections": []}') == ([], True)
    props, okp = ov.parse_response('{"corrections":[{"ids":"x"},{"ids":[1],"new":"y"}]}')
    assert props == [{"ids": [1], "new": "y"}] and okp


def test_prompt_window_selection_and_context():
    words = mk("a b c d e f g h i j", step=5.0)         # a..j at 0,5,..,45 s
    o = ov.Overlay()
    msgs, info = ov.build_messages(words, o, now=47.0, params=ov.Params(prompt_s=20.0), context=None)
    user = msgs[-1]["content"]
    assert info["ids"] == [6, 7, 8, 9] or info["ids"][0] >= 5
    assert "0|a" not in user and "9|j" in user
    assert "Begriffsverzeichnis" not in user
    ctx = ov.Context("terms.txt", "Qwen 3\nParakeet\n")
    msgs, info = ov.build_messages(words, o, 47.0, ov.Params(prompt_s=20.0), ctx)
    assert "Qwen 3" in msgs[-1]["content"] and info["ctx"]["name"] == "terms.txt" and len(info["ctx"]["sha"]) == 8


def test_prompt_lists_current_corrections_and_marks_editable_limit():
    words = mk("wir sehen Quin Dre jetzt", step=1.0)
    o = ov.Overlay()
    o.consider(prop([2, 3], "Qwen Drei"), words, 20.0, P, 1, "m", "p1")
    msgs, info = ov.build_messages(words, o, now=7.0, params=P, context=None)
    user = msgs[-1]["content"]
    assert "Quin Dre" in user and "Qwen Drei" in user and "Version 1" in user
    assert "bis id 4" in user


def test_background_words_are_not_shown():
    words = mk("a b c d")
    words[1]["spk"] = -1
    msgs, info = ov.build_messages(words, ov.Overlay(), 30.0, P, None)
    assert 1 not in info["ids"] and "1|b" not in msgs[-1]["content"]


def test_context_excerpt_retrieval_for_long_documents():
    doc = "\n\n".join([f"Absatz {i} über Dinge und Sachen" for i in range(200)] + ["Der Parakeet Decoder nutzt Metal."])
    ctx = ov.Context("doc.md", doc)
    ex = ctx.excerpt_for("wir reden über den Parakeet Decoder", budget=300)
    assert "Parakeet Decoder" in ex and len(ex) <= 300
    short = ov.Context("t.txt", "Qwen 3\n")
    assert short.excerpt_for("irgendwas", budget=300) == "Qwen 3"
    assert short.hits("Qwen 3 ist da") == ["Qwen 3"]
