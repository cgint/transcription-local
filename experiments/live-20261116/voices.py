"""Own-voice enrollment + loading for voice priming (pure logic, no model import; the diarizer is passed in).

A voice = a WAV (16 kHz mono 16-bit) plus the name it represents (`NAME=clip.wav`, or `X.wav` + `X.json` {"name": ...}).
Voice clips are biometric data: only your own voice, local only (transcripts/voices/ is gitignored).
Rules and results: docs/live-lanes.md ("Voice priming", "Own-voice priming wired").
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "priming-20261118"))
import priming_core as pc  # noqa: E402

SR = pc.SR

# Enrollment policy. NOT calibrated to separate good from bad clips (docs/live-lanes.md, "Own-voice priming wired"):
HARD_MIN_S = 5.0         # below: refused. Priming worked with 4.4-5 s of active speech (post-hoc extras), so this is the evidence floor.
RECOMMENDED_S = 10.0     # policy from the cross-device finding ("≥ 10 s"); 5-10 s = accepted with a warning
LEVEL_BAND_DBFS = (-40.0, -10.0)   # sanity band for the speech level (rms over the active frames): all 18 saved sessions have a
                                   # foreground word p90 of -18...-24 dBFS, phone meeting -19.5. Only catches near-silent/hot clips.
MAX_CLIP_FRAC = 0.005    # share of samples at full scale
OVERLAP_WARN, OVERLAP_REFUSE = 0.05, 0.15   # share of active frames with two voices at once (a second person in the clip)


def spans_from_words(words, speaker, max_gap=0.6, min_len=1.0):
    """[(s, e)] of one speaker's consecutive words (gaps < max_gap), spans shorter than min_len dropped.
    words: [{'s', 'e', 'spk'}] as saved by the live server (--save-audio)."""
    spans = []
    for w in words:
        if w.get("spk") != speaker:
            continue
        if spans and w["s"] - spans[-1][1] < max_gap:
            spans[-1][1] = w["e"]
        else:
            spans.append([w["s"], w["e"]])
    return [(a, b) for a, b in spans if b - a >= min_len]


def level_stats(wav, frame=320):
    """Speech level facts of a clip: rms over the active frames (within 30 dB of the 95th percentile), clipping share,
    seconds of energy-active frames (floor + 15 dB)."""
    k = len(wav) // frame
    x = wav[:k * frame].reshape(k, frame).astype(np.float64)
    f = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-9)
    p95, floor = np.percentile(f, 95), np.percentile(f, 10)
    act = f > p95 - 30
    return {"rms_active_dbfs": float(10 * np.log10((10 ** (f[act] / 10)).mean())), "clip_frac": float((np.abs(wav) >= 0.99).mean()),
            "energy_speech_s": float((f > floor + 15).sum() * frame / SR), "peak": float(np.abs(wav).max()),
            "snr_db": float(p95 - floor)}


def overlap_share(p, frame_s, t0, t1, th=0.5):
    """Share of the active frames in [t0, t1) where two or more slots are active at once."""
    seg = p[int(t0 / frame_s):int(np.ceil(t1 / frame_s))]
    act = seg.max(1) > th if len(seg) else np.zeros(0, dtype=bool)
    return float(((seg[act] > th).sum(1) >= 2).mean()) if act.any() else 0.0


def assess(stats, report, issues, overlap):
    """-> (OK | MARGINAL | REFUSED, [reasons]). `report` = the clip's PrimeResult.report entry (slot, active_s)."""
    refuse, warn = [], []
    speech_s = report["active_s"]
    if issues or report["slot"] is None:
        refuse.append(f"priming does not land the clip in its own slot ({', '.join(issues) or 'no slot'})")
    if speech_s < HARD_MIN_S:
        refuse.append(f"only {speech_s:.1f} s of speech (need >= {HARD_MIN_S:g} s, recommended >= {RECOMMENDED_S:g} s)")
    elif speech_s < RECOMMENDED_S:
        warn.append(f"{speech_s:.1f} s of speech is marginal (< {RECOMMENDED_S:g} s): record 20-30 s of normal speaking")
    lo, hi = LEVEL_BAND_DBFS
    if not lo <= stats["rms_active_dbfs"] <= hi:
        refuse.append(f"speech level {stats['rms_active_dbfs']:.0f} dBFS is outside the sane band {lo:g}...{hi:g}")
    if stats["clip_frac"] > MAX_CLIP_FRAC:
        refuse.append(f"clipping: {stats['clip_frac'] * 100:.1f} % of the samples at full scale")
    if overlap > OVERLAP_REFUSE:
        refuse.append(f"{overlap * 100:.0f} % of the speech frames hold two voices at once (a second person in the clip?)")
    elif overlap > OVERLAP_WARN:
        warn.append(f"{overlap * 100:.0f} % of the speech frames hold two voices at once")
    return ("REFUSED" if refuse else "MARGINAL" if warn else "OK"), refuse + warn


def enrollment_check(diar, name, wav, frame_s=None, n_spk=None):
    """Prime a fresh diarizer with the clip alone; verdict + the facts behind it."""
    r = pc.prime(diar, [(name, wav)], gap_s=1.0, frame_s=frame_s, n_spk=n_spk)
    fs = frame_s or pc.diar_geometry(diar)[0]
    st = level_stats(wav)
    ov = overlap_share(r.track.p, fs, *r.clip_spans[0][1:])
    verdict, reasons = assess(st, r.report[0], r.issues, ov)
    return {"verdict": verdict, "reasons": reasons, "name": name, "slot": r.report[0]["slot"], "share": r.report[0]["share"],
            "speech_s": r.report[0]["active_s"], "overlap": round(ov, 3), "seconds": round(len(wav) / SR, 1),
            **{k: round(v, 3) for k, v in st.items()}}


def load_voices(prime_args=(), prime_dir=None):
    """[(name, wav)]: `--prime NAME=clip.wav` in the given order, then every *.wav of the directory sorted by file name
    (name from the matching .json {"name": ...}, else the file stem). Duplicate names are an error."""
    out = []
    for a in prime_args:
        name, sep, path = a.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--prime expects NAME=clip.wav, got {a!r}")
        out.append((name, pc.read_wav(path)))
    if prime_dir:
        for wav in sorted(pathlib.Path(prime_dir).glob("*.wav")):
            meta = wav.with_suffix(".json")
            name = json.loads(meta.read_text()).get("name") if meta.exists() else None
            out.append((name or wav.stem, pc.read_wav(wav)))
    names = [n for n, _ in out]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise ValueError(f"duplicate voice name(s): {sorted(dup)}")
    return out


def write_voice(out_dir, stem, wav, name, source, spans):
    """The private pair out_dir/stem.wav + stem.json {name, source, spans, seconds}."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pc.write_wav(out_dir / f"{stem}.wav", wav)
    meta = {"name": name, "source": source, "spans": [[round(a, 2), round(b, 2)] for a, b in spans], "seconds": round(len(wav) / SR, 1)}
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False))
    return meta
