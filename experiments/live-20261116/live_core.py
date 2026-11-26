"""Pure logic for the live speaker-lane prototype (no models, no I/O)."""
import re

import numpy as np

PENDING = object()  # speaker not decidable yet (diarization has not reached this time)


def words_from_tokens(toks):
    """Join subword tokens (leading space = new word) into (surface word, start, end)."""
    words, cur, s, e = [], "", None, None
    for tk in toks:
        if tk["t"].startswith(" ") and cur:
            words.append((cur, s, e))
            cur = ""
        if not cur:
            s = tk["s"]
        cur += tk["t"].strip()
        e = tk["e"]
    if cur:
        words.append((cur, s, e))
    return words


class WordCommitter:
    """Local-agreement style commit: words ending before window_end - margin are final."""

    def __init__(self, stable_margin=1.5):
        self.margin = stable_margin
        self.committed_until = 0.0

    def update(self, words, window_end):
        new, partial = [], []
        limit = window_end - self.margin
        for w in words:
            _, s, e = w
            if e <= self.committed_until + 0.05 or (s + e) / 2 < self.committed_until:
                continue  # already committed (re-decoded overlap)
            (new if e <= limit else partial).append(w)
        if new:
            self.committed_until = max(self.committed_until, new[-1][2])
        return new, partial


class SpeakerTrack:
    """Accumulates streaming diarization frame probabilities and answers 'who spoke [s, e]'.

    `skip` (voice priming): the first `skip` frames belong to priming audio fed before the live audio; every
    time and `covered_until` refer to the live audio, `live_p` is the matching view of the frames (default 0: all frames).
    """

    def __init__(self, frame_s, n_spk, threshold=0.5):
        self.frame_s, self.th = frame_s, threshold
        self.p = np.zeros((0, n_spk), dtype=np.float32)
        self.skip = 0

    @property
    def live_p(self):
        return self.p[self.skip:]

    @property
    def covered_until(self):
        return round(max(0, len(self.p) - self.skip) * self.frame_s, 6)

    def add(self, probs):
        if len(probs):
            self.p = np.concatenate([self.p, np.asarray(probs, dtype=np.float32)])

    def speaker_for(self, s, e):
        if e > self.covered_until:
            return PENDING
        a = int(s / self.frame_s)
        b = max(a + 1, int(np.ceil(e / self.frame_s)))
        seg = self.live_p[a:b]
        act = seg.max(1) > self.th
        if not act.any():
            return None
        return int(np.bincount(seg[act].argmax(1)).argmax())


class NameFinder:
    """Find a self-introduced name in a speaker's first words (German/English)."""

    PAT = re.compile(
        r"\b(?:ich bin|ich heiße|ich heisse|mein name ist|hier ist|i am|i'm|my name is|this is)\s+"
        r"([A-ZÄÖÜ][\wäöüß-]+(?:\s+[A-ZÄÖÜ][\wäöüß-]+)?)",
        re.IGNORECASE,
    )

    def find(self, text):
        for m in self.PAT.finditer(text):
            name = m.group(1)
            parts = [p for p in name.split() if p[0].isupper()]
            if parts:
                return " ".join(parts)
        return None


def _norm(w):
    return re.sub(r"[^\w]+", "", w.casefold())


class AgreementCommitter:
    """Commit the longest prefix on which two consecutive decodes agree (LocalAgreement-2).

    Words older than force_after seconds before the window end are committed anyway (bounded delay).
    """

    TAIL = 8     # committed words used as text anchor
    DRIFT = 0.4  # s; a re-decoded copy starts within this of the committed original

    def __init__(self, force_after=4.0):
        self.force_after = force_after
        self.committed_until = 0.0
        self.prev = []
        self.tail = []  # (normalized text, start) of the last committed words

    def _fresh(self, words):
        """Words not yet committed. Re-decodes shift timestamps, so anchor on text first:
        drop the longest prefix (near the commit point) that repeats the committed tail."""
        near = [w for w in words if w[2] > self.committed_until - 1.5]
        for k in range(min(len(self.tail), len(near)), 0, -1):
            tail = self.tail[-k:]
            if all(_norm(w[0]) == t and abs(w[1] - ts) < self.DRIFT for w, (t, ts) in zip(near[:k], tail)):
                return near[k:]  # re-decoded copies of committed words (same text, start within DRIFT)
        fresh = [w for w in words if not (w[2] <= self.committed_until + 0.05 or (w[1] + w[2]) / 2 < self.committed_until)]
        while fresh and self.tail and _norm(fresh[0][0]) == self.tail[-1][0] and fresh[0][1] < self.committed_until + 0.05:
            fresh = fresh[1:]  # copy of the last committed word overlapping it in time
        return fresh

    def update(self, words, window_end):
        cur = self._fresh(words)
        prev = self._fresh(self.prev)
        n = 0
        while n < min(len(cur), len(prev)) and _norm(cur[n][0]) == _norm(prev[n][0]):
            n += 1
        while n < len(cur) and cur[n][2] <= window_end - self.force_after:
            n += 1
        if window_end == float("inf"):
            n = len(cur)
        new, partial = cur[:n], cur[n:]
        if new:
            self.committed_until = max(self.committed_until, new[-1][2])
            self.tail = (self.tail + [(_norm(w[0]), w[1]) for w in new])[-self.TAIL:]
        self.prev = words
        return new, partial


    def flush(self, partial, upto):
        """Commit the not-yet-agreed prefix of `partial` (from the last update) that ends by `upto`
        (a pause was detected there). Returns (committed, rest)."""
        n = 0
        while n < len(partial) and partial[n][2] <= upto:
            n += 1
        new, rest = partial[:n], partial[n:]
        if new:
            self.committed_until = max(self.committed_until, new[-1][2])
            self.tail = (self.tail + [(_norm(w[0]), w[1]) for w in new])[-self.TAIL:]
        return new, rest


def word_db(audio, sr, s, e, pad=0.1):
    """RMS level (dBFS) of a word span, padded to absorb small timestamp errors."""
    seg = audio[max(0, int((s - pad) * sr)):max(int((s - pad) * sr) + 1, int((e + pad) * sr))]
    return float(20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-9)) if len(seg) else -120.0


class LevelGate:
    """Words far quieter than the session's foreground speech are background (e.g. next room).

    Reference = 90th percentile of word levels seen so far (default until min_words);
    threshold = reference - gap_db. Tuned on one test: gap 35 dB gated 0.38 % of real
    meeting words and all faint next-room words.
    """

    def __init__(self, gap_db=35.0, default_ref_db=-20.0, min_words=8):
        self.gap, self.default, self.min_words = gap_db, default_ref_db, min_words
        self.levels = []

    def add(self, db):
        self.levels.append(db)

    @property
    def threshold(self):
        ref = float(np.percentile(self.levels, 90)) if len(self.levels) >= self.min_words else self.default
        return ref - self.gap

    def is_background(self, db):
        return db < self.threshold


def neighbour_speaker(w, prev, nxt, max_gap=1.0):
    """Speaker of the closest neighbouring word within max_gap seconds (None if none qualifies).

    Used for words above the loudness gate that the diarizer gave no speaker
    (typically the first word of a turn, before diarization reacts).
    """
    cands = []
    if prev and prev["spk"] is not None and prev["spk"] >= 0:
        cands.append((w["s"] - prev["e"], prev["spk"]))
    if nxt and nxt["spk"] is not None and nxt["spk"] >= 0:
        cands.append((nxt["s"] - w["e"], nxt["spk"]))
    cands = [c for c in cands if c[0] <= max_gap]
    return min(cands)[1] if cands else None
