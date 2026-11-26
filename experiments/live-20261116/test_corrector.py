"""Corrector + eval scoring with a stubbed LLM (synthetic words only)."""
import asyncio
import json

import corrector as cr
import overlay as ov


def words():
    toks = "wir nutzen Kwen 3 für das Modell und es läuft gut hier".split()
    return [{"id": i, "w": w, "s": float(i), "e": i + 0.4, "spk": 0} for i, w in enumerate(toks)]


def make(reply, ctx=None):
    c = cr.Corrector("http://x/v1", "stub", ov.Overlay(), ov.Params(), ctx)
    calls = []

    async def fake(messages):
        calls.append(messages)
        return (reply if isinstance(reply, str) else reply.pop(0)), 12
    c._chat = fake
    return c, calls


def test_run_applies_valid_and_logs_rejected():
    reply = json.dumps({"corrections": [{"ids": [2, 3], "old": "Kwen 3", "new": "Qwen 3"}, {"ids": [5], "old": "das", "new": "Tabelle"}]})
    c, calls = make(reply, ov.Context("terms.txt", "Qwen 3\n"))
    recs = asyncio.run(c.run_once(words(), now=20.0))
    assert [r["status"] for r in recs] == ["applied", "rejected"] and recs[1]["reason"] == "similarity"
    assert recs[0]["ctx"]["hits"] == ["Qwen 3"] and recs[0]["model"] == "stub" and recs[0]["prompt_ver"] == ov.PROMPT_VER
    assert c.overlay.text(words()).startswith("wir nutzen Qwen 3 für")
    assert "Qwen 3" in calls[0][-1]["content"]
    assert c.stats["applied"] == 1 and c.stats["rejected"]["similarity"] == 1


def test_second_run_sees_earlier_proposal_and_can_revise():
    c, calls = make([json.dumps({"corrections": [{"ids": [2], "new": "Qwen"}]}), json.dumps({"corrections": [{"ids": [2], "new": "Gwen"}]})])
    asyncio.run(c.run_once(words(), 20.0))
    recs = asyncio.run(c.run_once(words(), 30.0))
    assert "Version 1" in calls[1][-1]["content"]
    assert recs[0]["version"] == 2 and c.overlay.text(words()).startswith("wir nutzen Gwen 3")


def test_garbage_reply_is_counted_not_applied():
    c, _ = make("das ist kein json")
    assert asyncio.run(c.run_once(words(), 20.0)) == []
    assert c.stats["parse_fail"] == 1


def test_nothing_editable_yet_makes_no_llm_call():
    c, calls = make("{}")
    assert asyncio.run(c.run_once(words(), now=0.3)) == [] and calls == []


def test_eval_score_counts_fixed_and_broken():
    import eval_llm as ev
    ref = "wir nutzen qwen 3 für das modell".split()
    base = "wir nutzen kwen 3 für das modell".split()
    assert ev.score(base, "wir nutzen qwen 3 für das modell".split(), ref)["fixed"] == 1
    r = ev.score(base, "wir nutzen kwen 3 für die modell".split(), ref)
    assert r["broken"] == 1 and r["fixed"] == 0
