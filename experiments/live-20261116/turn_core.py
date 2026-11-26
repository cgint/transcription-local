"""Turn-taking events for the live lanes (pure logic, no models, no I/O).

`TurnTracker` turns per-speaker sound flags (a voice-activity detector) and an
optional per-speaker "claims the floor" probability (Kuroko) into events:
turn_start, turn_end, interrupt, backchannel. The detector + timing rules are
the same with or without the model (claim=None) -- the model is the only
difference, so a comparison isolates what it adds.

Timing numbers come from Kuroko's policy.json (Apache-2.0, cloud0day3/kuroko);
the rule structure follows the Kuroko write-up (turn-1-mini timing rules).
It is our re-implementation, not their code.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Policy:
    known_s: float = 0.26      # silence that certifies a sound has ended
    wait_s: float = 0.35       # earliest turn-end commit after the stop
    partner_s: float = 1.5     # partner heard this long without break -> turn ended
    deadline_s: float = 2.45   # timer commit
    resumed_s: float = 0.55    # speaker back this long drops the candidate
    held_s: float = 2.9        # partner already talked this long when speaker stopped
    partner_claim: float = 0.5  # model: partner sound claims the floor
    claim_from_s: float = 0.32  # interruption: claim is read from this long after onset
    claim_fire: float = 0.9
    claim_rise: float = 0.99
    sustained_s: float = 1.3   # length rule: a sound this long claims the floor
    holder_window_s: float = 2.0  # a sound within this after the partner's talk "begins while partner holds"
    turn_start_gap_s: float = 0.35  # silence of everyone before an onset = a turn start
    turn_start_confirm_s: float = 0.64  # window after onset to confirm a turn start
    turn_start_claim: float = 0.5
    turn_start_len_s: float = 0.5  # no model: a turn start must last this long


@dataclass
class _Spk:
    on: bool = False
    onset: float = 0.0
    last_sound: float = -1e9
    unit_open: bool = False
    unit_start: float = 0.0
    prev_unit_end: float = -1e9   # last_sound of the previous closed unit
    fired: bool = False           # interrupt already committed for this unit
    kind: str = ""                # "start" | "after_holder" | ""
    start_confirmed: bool = False
    holder: int = None            # speaker who held the floor when this unit began


@dataclass
class _Cand:
    spk: int
    stop: float
    opened: float
    partner_run_at_stop: float
    resumed_since: float = None


class TurnTracker:
    """Feed `update(t, sound, claim)` every tick (any regular step, e.g. 40 ms); returns new events.

    t: time (s) at the end of the tick; sound: list[bool] per speaker; claim: list[float] or None.
    Event dicts have 't' (when it became known), 'spk', 'type' and type-specific times.
    """

    def __init__(self, n_spk, policy=None):
        self.n, self.p = n_spk, policy or Policy()
        self.s = [_Spk() for _ in range(n_spk)]
        self.cands = []
        self.last_any_sound = -1e9  # last time anyone made sound

    # ---- helpers
    def _partner_run(self, spk, t):
        """Longest unbroken sound run (s) of any other speaker ending now."""
        return max([t - self.s[o].onset for o in range(self.n) if o != spk and self.s[o].on] or [0.0])

    def _holder_at(self, spk, onset):
        """Another speaker who talks at `onset` or stopped within holder_window_s before it."""
        best = None
        for o in range(self.n):
            if o == spk:
                continue
            so = self.s[o]
            if so.on and so.onset < onset - 1e-9:
                return o
            if so.last_sound >= onset - self.p.holder_window_s and so.last_sound < onset and (best is None or so.last_sound > self.s[best].last_sound):
                best = o
        return best

    def update(self, t, sound, claim=None):
        ev, p = [], self.p
        for i in range(self.n):
            st = self.s[i]
            if sound[i]:
                if not st.on:  # sound begins
                    st.on, st.onset = True, t
                    if not st.unit_open:  # a new unit (not a continuation after a short gap)
                        st.unit_open, st.unit_start = True, t
                        quiet = t - self.last_any_sound >= p.turn_start_gap_s
                        holder = self._holder_at(i, t)
                        st.kind = "after_holder" if holder is not None else ("start" if quiet else "")
                        st.fired = st.start_confirmed = False
                        st.holder = holder
                st.last_sound = t
            else:
                st.on = False
        for i in range(self.n):  # claims + per-unit events
            st = self.s[i]
            if not st.unit_open:
                continue
            c = None if claim is None else claim[i]
            run = t - st.unit_start
            if st.kind == "after_holder" and not st.fired:
                if c is not None and run >= p.claim_from_s and st.on and (c >= p.claim_fire):
                    st.fired = True
                    ev.append(dict(t=t, type="interrupt", spk=i, onset=st.unit_start, reason="claim", over=st.holder))
                elif run >= p.sustained_s and st.on:
                    st.fired = True
                    ev.append(dict(t=t, type="interrupt", spk=i, onset=st.unit_start, reason="length", over=st.holder))
            if st.kind == "start" and not st.start_confirmed:
                ok = (c is not None and run >= p.claim_from_s - 0.16 and run <= p.turn_start_confirm_s and st.on and c >= p.turn_start_claim) \
                    if claim is not None else (st.on and run >= p.turn_start_len_s)
                if ok:
                    st.start_confirmed = True
                    ev.append(dict(t=t, type="turn_start", spk=i, onset=st.unit_start))
        for i in range(self.n):  # unit ends
            st = self.s[i]
            if st.unit_open and not st.on and t - st.last_sound >= p.known_s:
                st.unit_open = False
                start, end = st.unit_start, st.last_sound
                if st.kind == "after_holder" and not st.fired:
                    ev.append(dict(t=t, type="backchannel", spk=i, start=start, end=end, over=st.holder))
                pr = max([t - self.s[o].onset for o in range(self.n) if o != i and self.s[o].on] or [0.0])
                self.cands.append(_Cand(i, end, t, pr))
                ev.append(dict(t=t, type="unit_end", spk=i, start=start, end=end))
        any_sound = any(sound)
        # candidate turn ends
        keep = []
        for c in self.cands:
            si = self.s[c.spk]
            if si.on and si.unit_open and si.unit_start > c.stop:  # speaker back
                if c.resumed_since is None:
                    c.resumed_since = si.onset
                if t - c.resumed_since >= p.resumed_s:
                    continue  # dropped
            else:
                c.resumed_since = None
            reason = None
            if t >= c.stop + p.wait_s:
                if c.partner_run_at_stop >= p.held_s and self._partner_run(c.spk, t) > 0:
                    reason = "held"
                elif self._partner_run(c.spk, t) >= p.partner_s:
                    reason = "partner"
                elif claim is not None and any(self.s[o].on and claim[o] >= p.partner_claim and t - self.s[o].unit_start >= p.claim_from_s - 0.16
                                               for o in range(self.n) if o != c.spk):
                    reason = "claim"
                elif t >= c.stop + p.deadline_s:
                    reason = "timer"
            if reason:
                ev.append(dict(t=t, type="turn_end", spk=c.spk, stop=c.stop, reason=reason))
            else:
                keep.append(c)
        self.cands = keep
        if any_sound:
            self.last_any_sound = t
        return ev


def pseudo_masks(p, frame_s, n_spk, a, b, sr=16000, th=0.5, smooth=160, prev_raw=None):
    """Per-speaker activity masks at sample resolution for samples [a, b) (needs p to cover b).

    Binary (p > th) per diarization frame, then a causal moving average over `smooth` samples
    (10 ms) so the masked channel has no hard clicks. `prev_raw` = last smooth-1 raw samples
    (n_spk, smooth-1) before a. Returns (masks (n_spk, b-a), new prev_raw).
    """
    idx = np.minimum((np.arange(a, b) / (frame_s * sr)).astype(int), len(p) - 1)
    raw = (p[idx] > th).T.astype(np.float32)[:n_spk]
    if prev_raw is None:
        prev_raw = np.zeros((n_spk, smooth - 1), np.float32)
    ext = np.concatenate([prev_raw, raw], axis=1)
    cs = np.cumsum(np.concatenate([np.zeros((n_spk, 1), np.float32), ext], axis=1), axis=1)
    out = (cs[:, smooth:] - cs[:, :-smooth]) / smooth
    return out[:, :b - a], ext[:, -(smooth - 1):]


def pseudo_pair(audio, masks, spk, leak=0.0):
    """Two-channel input for speaker `spk`: (own = audio * mask_spk, partner = audio * max other masks)."""
    others = np.delete(masks, spk, axis=0)
    partner = others.max(0) if len(others) else np.zeros(masks.shape[1], np.float32)
    g = lambda m: leak + (1.0 - leak) * m
    return np.stack([audio * g(masks[spk]), audio * g(partner)]).astype(np.float32)


# ---- uses of the events in the lanes -------------------------------------------------

def paragraph_breaks(words, events, pause_s=None):
    """Word ids that start a new paragraph in their lane (turn-based; one lane = one speaker).

    A word starts a paragraph if it is the speaker's first word, or a committed turn_end of that
    speaker lies between this speaker's previous word end and this word start. `words`: list of dicts
    with id, s, e, spk (spk >= 0). `events`: tracker events (turn_end uses 'stop').
    """
    breaks, last = [], {}
    ends = {}
    for ev in events:
        if ev["type"] == "turn_end":
            ends.setdefault(ev["spk"], []).append(ev["stop"])
    for w in words:
        if w["spk"] is None or w["spk"] < 0:
            continue
        prev = last.get(w["spk"])
        if prev is None or any(prev["e"] - 0.3 <= s <= w["s"] for s in ends.get(w["spk"], [])):
            breaks.append(w["id"])
        last[w["spk"]] = w
    return breaks


def pause_breaks(words, min_gap=1.0):
    """Baseline paragraph rule without model: a pause >= min_gap in a speaker's lane, or another speaker's word between."""
    breaks, last, last_any = [], {}, None
    for w in words:
        if w["spk"] is None or w["spk"] < 0:
            continue
        prev = last.get(w["spk"])
        if prev is None or w["s"] - prev["e"] >= min_gap or (last_any is not None and last_any["spk"] != w["spk"] and last_any["e"] > prev["e"]):
            breaks.append(w["id"])
        last[w["spk"]] = w
        last_any = w
    return breaks


def backchannel_words(words, events, max_words=3):
    """Word ids of short stretches that form a backchannel: words of a backchannel event's span (<= max_words)."""
    out = set()
    for ev in events:
        if ev["type"] != "backchannel":
            continue
        inside = [w for w in words if w["spk"] == ev["spk"] and w["e"] > ev["start"] - 0.1 and w["s"] < ev["end"] + 0.1]
        if 0 < len(inside) <= max_words:
            out.update(w["id"] for w in inside)
    return out


def suspicious_changes(words, events, window=1.0):
    """Speaker changes between consecutive lane words with no supporting turn event (turn_end of the old
    speaker, or turn_start / interrupt / backchannel of the new one) near the change time. Returns word ids
    (the first word after the change). Input for a later LLM re-check, never auto-corrects."""
    sup = [(e.get("stop", e.get("onset", e.get("start", e["t"]))), e["spk"], e["type"]) for e in events
           if e["type"] in ("turn_end", "turn_start", "interrupt", "backchannel")]
    flagged, prev = [], None
    for w in words:
        if w["spk"] is None or w["spk"] < 0:
            continue
        if prev is not None and prev["spk"] != w["spk"]:
            tc = w["s"]
            ok = any((typ == "turn_end" and s_ == prev["spk"] and prev["e"] - window <= tm <= tc + 0.3) or
                     (typ != "turn_end" and s_ == w["spk"] and tc - window <= tm <= tc + window)
                     for tm, s_, typ in sup)
            if not ok:
                flagged.append(w["id"])
        prev = w
    return flagged
