"""Enroll YOUR OWN voice for voice priming: build the private pair NAME.wav + NAME.json and run the enrollment check.

Own voice only (biometric data, privacy): never enroll a clip of another person. Output goes to a gitignored folder.

  # from a saved live session (--save-audio): the words of one live speaker (here speaker 0 = you)
  uv run python enroll.py build --name YOURNAME --session ../../transcripts/live-sessions/live-YYYYMMDD-HHMMSS --speaker 0
  # from a fresh recording (any audio file ffmpeg reads; 20-30 s of normal speaking, normal mic gain, only you)
  uv run python enroll.py build --name YOURNAME --wav recording.m4a [--spans 0.5-12,15-30]
  # check an existing clip
  uv run python enroll.py check ../../transcripts/voices/me.wav

Options: --out-dir (default ../../transcripts/voices), --stem (default me), --force (write even if refused).
The check (voices.py): speech seconds (diarizer-active), level sanity band, clipping, a second voice inside the clip,
and "does priming land the clip in its own slot". Verdict OK / MARGINAL (accepted, warning) / REFUSED (not written).
"""
import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

import voices as vc

HERE = pathlib.Path(__file__).resolve().parent
pc = vc.pc


def load_audio(path):
    """16 kHz mono float32; non-conforming files go through ffmpeg."""
    try:
        return pc.read_wav(path)
    except (AssertionError, Exception):
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "x.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(out)], check=True)
            return pc.read_wav(out)


def parse_spans(text):
    return [tuple(float(x) for x in part.split("-")) for part in text.split(",") if part]


def foreign_words(words, speaker, spans, margin=0.3):
    """Words of other speakers within `margin` s of the clip spans (label based; blind to overlapping speech)."""
    return [w for w in words if w.get("spk") != speaker and w.get("spk") is not None
            and any(w["e"] > a - margin and w["s"] < b + margin for a, b in spans)]


def second_voice_in_spans(diar, audio, spans, th=0.5):
    """Unprimed diarizer pass over the whole session: {slot: share of the span frames where it is active}, and the share of
    frames with two voices at once. A second slot active inside the spans means someone else is audible there."""
    fs, n = pc.diar_geometry(diar)
    res = pc.PrimeResult(diar.init_streaming_state(), pc.lc.SpeakerTrack(fs, n), {}, 0.0, [])
    pc.stream(diar, res, audio)
    rows = np.concatenate([res.track.p[int(a / fs):int(np.ceil(b / fs))] for a, b in spans])
    act = rows > th
    return {int(s): round(float(act[:, s].mean()), 3) for s in range(act.shape[1]) if act[:, s].any()}, round(float((act.sum(1) >= 2).mean()), 3)


def print_check(c):
    print(f"enrollment check: {c['verdict']}  | speech {c['speech_s']:.1f} s (clip {c['seconds']} s, energy-active {c['energy_speech_s']:.1f} s)"
          f" | slot {c['slot']} share {c['share']} | level {c['rms_active_dbfs']:.1f} dBFS peak {c['peak']:.2f} clip {c['clip_frac'] * 100:.2f} %"
          f" | two voices {c['overlap'] * 100:.0f} % | snr {c['snr_db']:.0f} dB")
    for r in c["reasons"]:
        print("  -", r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--name", required=True, help="the name this voice stands for (your own)")
    b.add_argument("--session", help="saved live session stem (STEM.wav + STEM.json)")
    b.add_argument("--speaker", type=int, default=0, help="live speaker index in the session (default 0)")
    b.add_argument("--wav", help="a recording of you (any audio file)")
    b.add_argument("--spans", help="sections to keep, 'a-b,c-d' in seconds (default: whole file)")
    b.add_argument("--out-dir", default=str(HERE.parent.parent / "transcripts" / "voices"))
    b.add_argument("--stem", default="me")
    b.add_argument("--source", help="free text stored in the json (default: session / file name)")
    b.add_argument("--force", action="store_true", help="write the pair even if the check refuses it")
    c = sub.add_parser("check")
    c.add_argument("wav")
    c.add_argument("--name", default="me")
    a = ap.parse_args()

    from mlx_audio.vad import load as load_vad
    diar = load_vad("mlx-community/Nemotron-3-Diarization")
    diar.set_streaming_config("low")

    if a.cmd == "check":
        res = vc.enrollment_check(diar, a.name, load_audio(a.wav))
        print_check(res)
        sys.exit(2 if res["verdict"] == "REFUSED" else 0)

    if bool(a.session) == bool(a.wav):
        ap.error("give exactly one of --session / --wav")
    print("note: own voice only - a voice clip is biometric data; the pair is stored local and gitignored.")
    if a.session:
        audio, words = load_audio(f"{a.session}.wav"), json.load(open(f"{a.session}.json"))["words"]
        spans, source = vc.spans_from_words(words, a.speaker), pathlib.Path(a.session).name
        foreign = foreign_words(words, a.speaker, spans)
        print(f"spans {[(round(x, 2), round(y, 2)) for x, y in spans]}; other-speaker words within 0.3 s of them: {len(foreign)}")
        if foreign and not a.force:
            sys.exit("refused: other speakers' words touch the clip spans (use --force or --wav/--spans)")
        slots, two = second_voice_in_spans(diar, audio, spans)
        print(f"unprimed diarizer over the session: active slots inside the spans {slots}, two voices at once {two * 100:.1f} % of the frames")
        if two > vc.OVERLAP_REFUSE and not a.force:
            sys.exit("refused: the diarizer hears two voices at once in more than %d %% of the span frames (use --force to override)" % (vc.OVERLAP_REFUSE * 100))
        if two > vc.OVERLAP_WARN:
            print("warning: a second voice is active in some span frames - listen to the clip once")
    else:
        audio, spans, source = load_audio(a.wav), None, pathlib.Path(a.wav).name
        spans = parse_spans(a.spans) if a.spans else [(0.0, len(audio) / pc.SR)]
    wav = pc.concat_spans(lambda s, e: audio[int(s * pc.SR):int(e * pc.SR)], spans)
    res = vc.enrollment_check(diar, a.name, wav)
    print_check(res)
    if res["verdict"] == "REFUSED" and not a.force:
        print("not written.")
        sys.exit(2)
    meta = vc.write_voice(a.out_dir, a.stem, wav, a.name, a.source or source, spans)
    print(f"written {pathlib.Path(a.out_dir) / (a.stem + '.wav')} + .json  {json.dumps({k: v for k, v in meta.items() if k != 'spans'})}")


if __name__ == "__main__":
    main()
