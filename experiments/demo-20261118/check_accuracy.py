"""Optional: compare demo.json's speaker timeline with a reference diarization (e.g. a global run over the whole recording).

Usage: check_accuracy.py DEMO_JSON REF_JSON --offset SECONDS [--ref-names ref_names.json --write-names names.json]
REF_JSON: {"segments": [{"s":..,"e":..,"spk":..}, ...]} in full-recording time. REF_NAMES: {"<ref spk id>": "Name"}.
--write-names writes a names list (order of first appearance in the demo) from the best 1:1 speaker mapping.
"""
import argparse, json

from demo_core import agreement

ap = argparse.ArgumentParser()
ap.add_argument("demo"); ap.add_argument("ref"); ap.add_argument("--offset", type=float, default=0.0)
ap.add_argument("--ref-names"); ap.add_argument("--write-names")
a = ap.parse_args()
d = json.load(open(a.demo, encoding="utf-8"))
dur = d["meta"]["duration"]
ref = []
for g in json.load(open(a.ref))["segments"]:
    s, e = g["s"] - a.offset, g["e"] - a.offset
    if e > 0 and s < dur:
        ref.append({"s": max(0.0, s), "e": min(dur, e), "spk": int(g["spk"])})
r = agreement(d["segments"], ref, dur)
print(json.dumps(r, indent=1))
print(f"agreement: identical active-speaker set in {r['active_set_equal_all_frames']*100:.1f}% of all 50 ms frames; "
      f"{r['speech_frame_agree']*100:.1f}% of frames where either side has speech")
if a.ref_names and a.write_names:
    rn = json.load(open(a.ref_names, encoding="utf-8"))
    names = [rn.get(str(r["mapping_ours_to_ref"].get(sp["id"])), f"Speaker {sp['id']}") for sp in d["speakers"]]
    json.dump(names, open(a.write_names, "w"), ensure_ascii=False)
    print("wrote", a.write_names, "(order of first appearance)")
