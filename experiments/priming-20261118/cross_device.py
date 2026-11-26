"""Voice priming across devices (rules: docs/live-lanes.md "Voice priming across devices"). Prints counts only.

  uv run --project ../live-20261116 python cross_device.py          (from this folder)
A: MacBook clips [user, Speaker 2] -> phone meeting excerpts X1, X2.   B: phone clips [S2, S1, S3] -> MacBook session 175114.
"""
import json
import numpy as np
import priming_core as pc
import run_priming as rp

S = rp.SESSIONS / "live-20261116-175114"


def speaker2_clip(max_s=20.0):
    words = json.load(open(f"{S}.json"))["words"]
    spans, tot = [], 0.0
    for w in words:                       # merge consecutive Speaker 2 words (live slot 1) into spans
        if w["spk"] != 1:
            continue
        if spans and w["s"] - spans[-1][1] < 0.6:
            spans[-1][1] = w["e"]
        else:
            spans.append([w["s"], w["e"]])
    out = []
    for a, b in spans:
        if b - a >= 1.0 and tot < max_s:
            out.append((a, b)); tot += b - a
    wav = pc.concat_spans(lambda a, b: pc.read_wav(f"{S}.wav", a, b), out)
    pc.write_wav(rp.OUT / "speaker2.wav", wav)
    return wav, out


def part_a(diar, speaker2):
    for exc in ("X1", "X2"):
        t0, t1 = rp.EXC[exc]
        r = pc.prime(diar, [("user", pc.read_wav(rp.OUT / "user.wav")), ("speaker2", speaker2)], gap_s=1.0)
        pc.stream(diar, r, pc.read_wav(rp.MEETING, t0, t1))
        rows = pc.scored(pc.word_rows(rp.meeting_words(t0, t1), r.track, r.offset_s, rp.segments(), rp.IDMAP, t0))
        s2 = [x for x in rows if x["ref"] == "S2"]; other = [x for x in rows if x["ref"] != "S2"]
        others_slots = {}
        for x in other:
            others_slots.setdefault(x["ref"], {}).setdefault(x["slot"], 0)
            others_slots[x["ref"]][x["slot"]] += 1
        print(f"A {exc}: prime map {r.slot_to_name} issues {r.issues} | S2 in slot0 {sum(x['slot'] == 0 for x in s2)}/{len(s2)}"
              f" | S1/S3 in slot0 {sum(x['slot'] == 0 for x in other)}/{len(other)}"
              f" | any in Speaker 2 slot1 {sum(x['slot'] == 1 for x in rows)}/{len(rows)} | S1/S3 slots {others_slots}")


def part_b(diar):
    words = json.load(open(f"{S}.json"))["words"]
    for start in (0.0, 4.8):
        r = pc.prime(diar, [(n, pc.read_wav(rp.OUT / f"{n}.wav")) for n in ("S2", "S1", "S3")], gap_s=1.0)
        pc.stream(diar, r, pc.read_wav(f"{S}.wav")[int(start * pc.SR):])
        cnt = {}
        for w in words:
            if w["s"] < start - 1e-6:
                continue
            who = "user" if w["spk"] == 0 else "speaker2" if w["spk"] == 1 else "other"
            slot = r.track.speaker_for(r.offset_s + w["s"] - start, r.offset_s + w["e"] - start)
            slot = "pending" if slot is pc.lc.PENDING else slot
            cnt.setdefault(who, {}).setdefault(slot, 0)
            cnt[who][slot] += 1
        print(f"B from {start:g}s: prime map {r.slot_to_name} issues {r.issues} | word slots per person {cnt}")


def user_clip_175114():
    """Post-hoc (not in the frozen rules): user clip from 175114 (MacBook, normal gain) instead of 172345 (gain-test session)."""
    words = json.load(open(f"{S}.json"))["words"]
    spans = []
    for w in words:
        if w["spk"] != 0:
            continue
        if spans and w["s"] - spans[-1][1] < 0.6:
            spans[-1][1] = w["e"]
        else:
            spans.append([w["s"], w["e"]])
    return pc.concat_spans(lambda a, b: pc.read_wav(f"{S}.wav", a, b), [(a, b) for a, b in spans if b - a >= 1.0])


def part_a_posthoc(diar, speaker2):
    u2 = user_clip_175114()
    for label, clips in (("user175114", [("user", u2)]), ("user175114+speaker2", [("user", u2), ("speaker2", speaker2)])):
        for exc in ("X1", "X2"):
            t0, t1 = rp.EXC[exc]
            r = pc.prime(diar, clips, gap_s=1.0)
            pc.stream(diar, r, pc.read_wav(rp.MEETING, t0, t1))
            d = {}
            for x in pc.scored(pc.word_rows(rp.meeting_words(t0, t1), r.track, r.offset_s, rp.segments(), rp.IDMAP, t0)):
                d.setdefault(x["ref"], {}).setdefault(x["slot"], 0)
                d[x["ref"]][x["slot"]] += 1
            print(f"A post-hoc {label} {exc}: map {r.slot_to_name} slots per ref {d}")


if __name__ == "__main__":
    diar = rp.load_diar()
    speaker2, spans = speaker2_clip()
    print(f"speaker2 clip {len(speaker2) / pc.SR:.1f}s from {len(spans)} spans")
    part_a(diar, speaker2)
    part_b(diar)
    part_a_posthoc(diar, speaker2)
