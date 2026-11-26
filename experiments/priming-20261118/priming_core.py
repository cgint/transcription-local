"""Voice priming for the streaming Nemotron-3-Diarization: pure logic (no model import, no I/O except `read_wav`).

Idea: feed short stored clips of known people into the streaming diarizer before the live audio; slots are assigned in
arrival order, so clip k should get slot k and keep that person afterwards. Rules and results: docs/live-lanes.md
("Voice priming"). The diarizer is passed in (`diar.init_streaming_state()`, `diar.feed(chunk, state, sr, final)` ->
(result with .speaker_probs, new state)), so unit tests use a stub.
"""
import itertools
import pathlib
import sys
import wave
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "live-20261116"))
import live_core as lc  # noqa: E402  (SpeakerTrack, PENDING, LevelGate, word_db)

SR = 16000


def read_wav(path, start_s=0.0, end_s=None):
    """16 kHz mono 16-bit WAV (or a section of it) as float32 in [-1, 1]."""
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16 kHz mono 16-bit"
        w.setpos(int(start_s * SR))
        n = w.getnframes() - w.tell() if end_s is None else int((end_s - start_s) * SR)
        return np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768


def write_wav(path, audio):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


# --- clip selection (deterministic, from reference segments only) ---

def clean_spans(segments, ident, max_gap=0.6, margin=0.5, min_len=1.5):
    """Spans of one person (consecutive segments, gaps <= max_gap) with no other id's segment within `margin` of them."""
    mine = sorted((s["s"], s["e"]) for s in segments if s["spk"] == ident)
    others = [(s["s"], s["e"]) for s in segments if s["spk"] != ident]
    spans = []
    for a, b in mine:
        if spans and a - spans[-1][1] <= max_gap + 1e-9:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return [(a, b) for a, b in spans
            if b - a >= min_len and not any(oe > a - margin and os_ < b + margin for os_, oe in others)]


def select_clip(segments, ident, windows=(1200.0, 1800.0), long_s=15.0, cap_s=30.0, target_s=20.0):
    """Clip spans [(s, e)] in time order. A clean span >= long_s -> the longest, cut to cap_s. Otherwise the longest clean
    spans until target_s (concatenated by `concat_spans`). If that gives < long_s, the next (wider) window is tried;
    the last window's result is returned either way (the caller checks the total)."""
    chosen = []
    for w in windows:
        sp = [x for x in clean_spans(segments, ident) if x[0] < w]
        long = [x for x in sp if x[1] - x[0] >= long_s]
        if long:
            best = max(long, key=lambda x: x[1] - x[0])
            return [(best[0], min(best[1], best[0] + cap_s))]
        chosen, tot = [], 0.0
        for x in sorted(sp, key=lambda x: x[0] - x[1]):  # longest first
            chosen.append(x)
            tot += x[1] - x[0]
            if tot >= target_s:
                break
        chosen.sort()
        if tot >= long_s:
            break
    return chosen


def concat_spans(audio_of, spans, gap_s=0.3):
    """Waveform of the spans (audio_of(s, e) -> float32) joined by gap_s of digital silence."""
    parts = []
    for i, (a, b) in enumerate(spans):
        if i:
            parts.append(np.zeros(int(gap_s * SR), dtype=np.float32))
        parts.append(audio_of(a, b))
    return np.concatenate(parts)


# --- priming ---

def diar_geometry(diar):
    """(frame seconds, number of slots) of a loaded mlx-audio Nemotron diarizer (same as the live server)."""
    proc = diar._processor_config
    return proc.hop_length / diar.sample_rate * diar.config.output_subsampling_factor, diar.config.num_speakers


def clip_slot(p, frame_s, t0, t1, th=0.5, min_share=0.9, min_active_s=3.0):
    """(slot or None, share, active seconds): dominant slot over the active frames of [t0, t1)."""
    seg = p[int(t0 / frame_s):int(np.ceil(t1 / frame_s))]
    act = seg.max(1) > th if len(seg) else np.zeros(0, dtype=bool)
    n = int(act.sum())
    if not n:
        return None, 0.0, 0.0
    counts = np.bincount(seg[act].argmax(1), minlength=seg.shape[1])
    slot = int(counts.argmax())
    share, active_s = float(counts[slot] / n), n * frame_s
    return (slot if share >= min_share and active_s >= min_active_s else None), share, active_s


def derive_map(clip_slots):
    """clip_slots: [(name, slot or None)] in clip order -> (slot_to_name, issues). A collision or a missing slot is an issue."""
    mapping, issues = {}, []
    for k, (name, slot) in enumerate(clip_slots):
        if slot is None:
            issues.append(f"no_slot:{name}")
        elif slot in mapping:
            issues.append(f"collision:{mapping[slot]}+{name}@{slot}")
        else:
            mapping[slot] = name
    return mapping, issues


@dataclass
class PrimeResult:
    state: object
    track: lc.SpeakerTrack
    slot_to_name: dict
    offset_s: float                    # audio time at which the live audio starts (priming + trailing silence)
    clip_spans: list                   # [(name, t0, t1)] in the timeline
    report: list = field(default_factory=list)   # [{name, slot, share, active_s}]
    issues: list = field(default_factory=list)
    fed_s: float = 0.0

    @property
    def ok(self):
        return not self.issues

    @property
    def assumed_ok(self):
        """Clip k got slot k (0-based, clip order) for every clip."""
        return self.ok and all(r["slot"] == k for k, r in enumerate(self.report))


def stream(diar, res, audio, chunk_s=0.1, sr=SR):
    """Feed audio in chunks through the primed state (never final); frames go into res.track. Returns the audio time where it started."""
    t0 = res.fed_s
    step = int(chunk_s * sr)
    for i in range(0, len(audio), step):
        r, res.state = diar.feed(audio[i:i + step], res.state, sr, final=False)
        res.track.add(np.array(r.speaker_probs))
    res.fed_s += len(audio) / sr
    return t0


def prime(diar, clips, gap_s=1.0, trail_s=2.0, chunk_s=0.1, frame_s=None, n_spk=None, sr=SR, align_frames=False, **slot_kw):
    """clips: [(name, float32 wav)] in order -> PrimeResult with the observed slot -> name map and the live-audio offset.

    align_frames (live server): lengthen the trailing silence so the offset is a whole number of diarizer frames and set
    `track.skip` to it; the track is then a live-time view (live_core.SpeakerTrack)."""
    if frame_s is None or n_spk is None:
        frame_s, n_spk = diar_geometry(diar)
    parts, spans, t = [], [], 0.0
    for i, (name, wav) in enumerate(clips):
        if i and gap_s:
            parts.append(np.zeros(int(gap_s * sr), dtype=np.float32)); t += gap_s
        parts.append(np.asarray(wav, dtype=np.float32))
        spans.append((name, t, t + len(wav) / sr)); t += len(wav) / sr
    trail = int(trail_s * sr)
    if align_frames:
        fs = frame_s * sr
        assert abs(fs - round(fs)) < 1e-6, "diarizer frame is not a whole number of samples"
        trail += (-(sum(len(x) for x in parts) + trail)) % int(round(fs))
    parts.append(np.zeros(trail, dtype=np.float32))
    res = PrimeResult(diar.init_streaming_state(), lc.SpeakerTrack(frame_s, n_spk), {}, 0.0, spans)
    stream(diar, res, np.concatenate(parts), chunk_s, sr)
    res.offset_s = res.fed_s
    slots = []
    for name, a, b in spans:
        if res.track.covered_until < b:
            res.issues.append(f"not_covered:{name}")
        slot, share, act = clip_slot(res.track.p, frame_s, a, b, **slot_kw)
        res.report.append({"name": name, "slot": slot, "share": round(share, 3), "active_s": round(act, 2)})
        slots.append((name, slot))
    res.slot_to_name, issues = derive_map(slots)
    res.issues += issues
    if align_frames:                       # last: from here on the track is a live-time view
        res.track.skip = int(round(res.offset_s / frame_s))
    return res


# --- scoring ---

def ref_name(segments, idmap, t):
    """Reference name of the segment containing time t (None: no segment or an ignored id)."""
    for s in segments:
        if s["s"] <= t <= s["e"]:
            return idmap.get(s["spk"])
    return None


def word_rows(words, track, offset_s, segments, idmap, t0):
    """words: [(w, s, e)] in absolute meeting time; the excerpt started at t0 and its audio at offset_s in the timeline.
    -> rows {w, t (absolute midpoint), slot (int | None | 'pending'), ref (name | None)}."""
    rows = []
    for w, a, b in words:
        slot = track.speaker_for(offset_s + a - t0, offset_s + b - t0)
        rows.append({"w": w, "t": (a + b) / 2, "slot": "pending" if slot is lc.PENDING else slot,
                     "ref": ref_name(segments, idmap, (a + b) / 2)})
    return rows


def scored(rows):
    return [r for r in rows if isinstance(r["slot"], int) and r["ref"] is not None]


def unlabelled_share(rows):
    base = [r for r in rows if r["slot"] != "pending" and r["ref"] is not None]
    return sum(r["slot"] is None for r in base) / len(base) if base else 0.0


def agreement(rows, mapping):
    """Fixed mapping slot -> name: (correct share, n scored). A slot outside the map is wrong."""
    sc = scored(rows)
    return (sum(mapping.get(r["slot"]) == r["ref"] for r in sc) / len(sc) if sc else float("nan")), len(sc)


def best_mapping(rows, names):
    """Best injective slot -> name map for the scored rows (exhaustive). Returns (mapping, agreement, n)."""
    sc = scored(rows)
    slots = sorted({r["slot"] for r in sc})
    cnt = {(r["slot"], r["ref"]): 0 for r in sc}
    for r in sc:
        cnt[(r["slot"], r["ref"])] += 1
    best, best_c = {}, -1
    options = slots + [None] * len(names)
    for assign in set(itertools.permutations(options, len(names))):   # name i -> slot (or None)
        c = sum(cnt.get((s, n), 0) for s, n in zip(assign, names) if s is not None)
        if c > best_c:
            best_c, best = c, {s: n for s, n in zip(assign, names) if s is not None}
    return best, (best_c / len(sc) if sc else float("nan")), len(sc)


def per_speaker(rows, mapping, names, min_words=20):
    """{name: (agreement or None if fewer than min_words, n)} with the fixed mapping."""
    out = {}
    for n in names:
        sc = [r for r in scored(rows) if r["ref"] == n]
        out[n] = ((sum(mapping.get(r["slot"]) == n for r in sc) / len(sc)) if len(sc) >= min_words else None, len(sc))
    return out


def block_rows(rows, t0, block_s):
    """Split rows (absolute time) into consecutive blocks of block_s starting at t0."""
    out = {}
    for r in rows:
        out.setdefault(int((r["t"] - t0) // block_s), []).append(r)
    return [out[k] for k in sorted(out)]


# --- Test 2 helpers ---

def gate_replay(audio, words, slots, sr=SR, gap_db=35.0):
    """As the live server: words in order; a word with a slot is background (gated) if far below the foreground level.
    audio and word times are in the same (excerpt) time base. Returns a list of True (gated) / False / None (no slot)."""
    gate, out = lc.LevelGate(gap_db=gap_db), []
    for (w, a, b), slot in zip(words, slots):
        if not isinstance(slot, int):
            out.append(None)
            continue
        db = lc.word_db(audio, sr, a, b)
        bg = gate.is_background(db)
        if not bg:
            gate.add(db)
        out.append(bg)
    return out
