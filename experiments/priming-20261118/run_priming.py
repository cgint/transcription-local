"""Voice-priming experiments (rules: docs/live-lanes.md "Voice priming"). Private outputs: transcripts/test-ot-priming-*.

  uv run --project ../live-20261116 python run_priming.py smoke                       # API shapes with noise only
  uv run --project ../live-20261116 python run_priming.py clips                       # build enrollment clips from the offline segments
  uv run --project ../live-20261116 python run_priming.py a                           # (a) slot assignment, orders x gaps (priming only)
  uv run --project ../live-20261116 python run_priming.py t1 X1 S1,S2,S3 1.0          # (b)-(d): excerpt, clip order ('none' = baseline), gap
  uv run --project ../live-20261116 python run_priming.py t2 175114 0 user            # Test 2: session, start s, prime ('user' | 'none')
  uv run --project ../live-20261116 python run_priming.py report                      # tables from the saved runs
"""
import itertools
import json
import pathlib
import sys
import time

import numpy as np

import priming_core as pc

HERE = pathlib.Path(__file__).resolve().parent
TR = HERE.parent.parent / "transcripts"
OUT = TR / "test-ot-priming"            # gitignored (test-ot-*): private clips + outputs
MEETING = TR / "mlx4-slices" / "full-16k.wav"
SEGS = TR / "test-ot-combine-expC-nemodiar.json"
TOKENS = TR / "test-ot-combine-spkref-parakeetv3-tokens.json"
SESSIONS = TR / "live-sessions"
IDMAP = {0: "S1", 3: "S2", 1: "S3"}            # clips.json names; id 2 (1.8 s) ignored
EXC = {"X1": (5100.0, 5280.0), "X2": (3600.0, 3780.0), "L": (2400.0, 3600.0)}
USER_CLIP = ("live-20261116-172345", 36.0, 57.0)
BLOCK_S = 300.0


def load_diar():
    from mlx_audio.vad import load as load_vad
    d = load_vad("mlx-community/Nemotron-3-Diarization")
    d.set_streaming_config("low")
    return d


def segments():
    return json.load(open(SEGS))["segments"]


def build_clips():
    OUT.mkdir(exist_ok=True)
    segs, meta = segments(), {}
    for ident, name in IDMAP.items():
        spans = pc.select_clip(segs, ident)
        wav = pc.concat_spans(lambda a, b: pc.read_wav(MEETING, a, b), spans)
        pc.write_wav(OUT / f"{name}.wav", wav)
        meta[name] = {"spans": [[round(a, 2), round(b, 2)] for a, b in spans], "seconds": round(len(wav) / pc.SR, 1)}
    f, a, b = USER_CLIP
    pc.write_wav(OUT / "user.wav", pc.read_wav(SESSIONS / f"{f}.wav", a, b))
    meta["user"] = {"spans": [[a, b]], "source": f, "seconds": b - a}
    # post-hoc extra (not in the frozen rules): a short user clip from the next-room session 170614 (0.5-3.5 s + 28.5-33.0 s)
    spans = [(0.5, 3.5), (28.5, 33.0)]
    pc.write_wav(OUT / "user170614.wav", pc.concat_spans(lambda a, b: pc.read_wav(SESSIONS / "live-20261116-170614.wav", a, b), spans))
    meta["user170614"] = {"spans": spans, "source": "live-20261116-170614", "seconds": 7.8}
    json.dump(meta, open(OUT / "clips.json", "w"), indent=1)
    print(json.dumps(meta))


def load_clips(order, clip_s=None):
    """clip_s (post-hoc extras only): keep the first clip_s seconds of each clip."""
    return [(n, pc.read_wav(OUT / f"{n}.wav", 0.0, clip_s)) for n in order]


def smoke():
    diar = load_diar()
    rng = np.random.default_rng(0)
    clips = [(n, (rng.standard_normal(pc.SR * 4) * 0.01).astype(np.float32)) for n in "AB"]
    r = pc.prime(diar, clips, gap_s=1.0)
    print("frame_s, n_spk", pc.diar_geometry(diar), "| track", r.track.p.shape, "covered", r.track.covered_until, "offset", r.offset_s)
    print("report", r.report, "issues", r.issues)
    pc.stream(diar, r, clips[0][1][:pc.SR])
    print("after stream", r.track.p.shape, r.fed_s)


def run_a():
    diar = load_diar()
    res = {}
    for order in itertools.permutations(["S1", "S2", "S3"]):
        for gap in (0.0, 1.0, 2.0):
            if gap != 1.0 and order not in (("S1", "S2", "S3"), ("S3", "S2", "S1")):
                continue
            t = time.time()
            r = pc.prime(diar, load_clips(order), gap_s=gap)
            res[f"{','.join(order)}|{gap}"] = {"report": r.report, "map": {str(k): v for k, v in r.slot_to_name.items()}, "issues": r.issues,
                                              "assumed_ok": r.assumed_ok, "offset_s": r.offset_s, "wall_s": round(time.time() - t, 1)}
            print(f"{','.join(order)} gap {gap}: slots {[x['slot'] for x in r.report]} shares {[x['share'] for x in r.report]} "
                  f"issues {r.issues} assumed_ok {r.assumed_ok} ({res[f'{order}|{gap}'.replace(chr(39), '')] if False else round(time.time() - t, 1)} s)", flush=True)
    json.dump(res, open(OUT / "a.json", "w"), indent=1)


def meeting_words(t0, t1):
    toks = json.load(open(TOKENS))["tokens"]
    return [(w, a, b) for w, a, b in pc.lc.words_from_tokens(toks) if t0 <= a and b <= t1]


def run_t1(exc, order, gap, clip_s=None):
    t0, t1 = EXC[exc]
    diar = load_diar()
    audio = pc.read_wav(MEETING, t0, t1)
    t = time.time()
    if order == "none":
        fs, n = pc.diar_geometry(diar)
        r = pc.PrimeResult(diar.init_streaming_state(), pc.lc.SpeakerTrack(fs, n), {}, 0.0, [])
    else:
        r = pc.prime(diar, load_clips(order.split(","), clip_s), gap_s=gap)
    t_prime = time.time() - t
    pc.stream(diar, r, audio)
    wall = time.time() - t
    rows = pc.word_rows(meeting_words(t0, t1), r.track, r.offset_s, segments(), IDMAP, t0)
    tag = f"{exc}-{order.replace(',', '')}-g{gap:g}" + (f"-c{clip_s:g}" if clip_s else "")
    json.dump({"exc": exc, "order": order, "gap": gap, "offset_s": r.offset_s, "map": {str(k): v for k, v in r.slot_to_name.items()},
               "report": r.report, "issues": r.issues, "rows": rows, "prime_wall_s": round(t_prime, 1), "wall_s": round(wall, 1),
               "audio_s": len(audio) / pc.SR}, open(OUT / f"t1-{tag}.json", "w"))
    print(tag, "map", r.slot_to_name, "issues", r.issues, f"words {len(rows)} wall {wall:.0f}s for {len(audio) / pc.SR:.0f}s audio")


def run_t2(session, start, prime_name):
    audio_full = pc.read_wav(SESSIONS / f"live-20261116-{session}.wav")
    audio = audio_full[int(start * pc.SR):]
    words = [(w["w"], w["s"] - start, w["e"] - start) for w in json.load(open(SESSIONS / f"live-20261116-{session}.json"))["words"] if w["s"] >= start - 1e-6]
    live = [w["spk"] for w in json.load(open(SESSIONS / f"live-20261116-{session}.json"))["words"] if w["s"] >= start - 1e-6]
    diar = load_diar()
    if prime_name == "none":
        fs, n = pc.diar_geometry(diar)
        r = pc.PrimeResult(diar.init_streaming_state(), pc.lc.SpeakerTrack(fs, n), {}, 0.0, [])
    else:
        r = pc.prime(diar, load_clips([prime_name]), gap_s=1.0)
    pc.stream(diar, r, audio)
    slots = [("pending" if (s := r.track.speaker_for(r.offset_s + a, r.offset_s + b)) is pc.lc.PENDING else s) for _, a, b in words]
    gated = pc.gate_replay(audio, words, slots)
    tag = f"{session}-from{start:g}-{prime_name}"
    json.dump({"session": session, "start": start, "prime": prime_name, "map": {str(k): v for k, v in r.slot_to_name.items()}, "report": r.report,
               "issues": r.issues, "words": [{"w": w, "s": a, "e": b, "slot": s, "gated": g, "live": lv} for (w, a, b), s, g, lv in zip(words, slots, gated, live)]},
              open(OUT / f"t2-{tag}.json", "w"), ensure_ascii=False)
    print(tag, "map", r.slot_to_name, "report", r.report, "issues", r.issues)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "smoke":
        smoke()
    elif cmd == "clips":
        build_clips()
    elif cmd == "a":
        run_a()
    elif cmd == "t1":
        run_t1(sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif cmd == "t2":
        run_t2(sys.argv[2], float(sys.argv[3]), sys.argv[4])
    elif cmd == "report":
        import report
        report.main()
