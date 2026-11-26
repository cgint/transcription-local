"""Repetition monitoring and slicing helpers for the part2 retry.

Model-free by design (no torch, no MPS): the live monitor consumes raw token
ids via on_token() and may request a stop through an injected callback; the
text analyzer computes loop statistics on decoded text; the planners compute
sample-accurate slice boundaries from decode_state.json.

Design notes (from the observed part2 failure):
- part2 degenerated into a rigid loop (speaker tag + filler) filling the
  entire 16,384-token budget; 98% trigram repeat rate; tag density 0.5 per
  word in every window after ~20% of the output.
- Healthy part1 (control): 8.2% trigram repeat, max 8-gram count 5, tag
  density <= 0.13 per word.
- Thresholds are set with margin between those two measured regimes:
  trigram rate 0.90 (vs 8.2% / 98%), max-8gram 20 (vs 5 / 3000+),
  tag density 0.45 (vs 0.13 / 0.50).

The live monitor never edits or drops tokens: it only *requests* an early
stop; everything generated up to the stop point is kept.
"""
import re
from collections import Counter, deque

SPEAKER_TAG_RE = re.compile(r"<spk:(\d+)>")

# Thresholds (measured regime separation, see above).
TRIGRAM_REPEAT_RATE_LOOP = 0.90
TRIGRAM_TAIL_TOKENS = 600        # suffix window for the repeat rate
MAX_8GRAM_LOOP = 20              # any 8-phrase repeating > 20x is a loop
TAG_DENSITY_LOOP = 0.45          # speaker-tag tokens per window token
TAG_WINDOW_TOKENS = 256
STOP_CONFIRM_TOKENS = 256        # tokens of sustained suspicion before stop


# ------------------------------------------------------------- text analysis

def _trigram_repeat_rate(words, tail=TRIGRAM_TAIL_TOKENS):
    if len(words) < 3:
        return 0.0
    words = words[-tail:]
    tris = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    seen, repeats = set(), 0
    for t in tris:
        if t in seen:
            repeats += 1
        else:
            seen.add(t)
    return repeats / len(tris) if tris else 0.0


def _max_8gram_count(words):
    if len(words) < 8:
        return 0
    return Counter(tuple(words[i:i + 8]) for i in range(len(words) - 7)).most_common(1)[0][1]


def _max_tag_density_window(words, window=256):
    """Max fraction of window-words that are speaker tags (sliding, step 128)."""
    if not words:
        return 0.0
    n = len(words)
    if n <= window:
        return sum(1 for w in words if w.startswith("<spk:")) / n
    best = 0.0
    for start in range(0, n - window, 128):
        w = words[start:start + window]
        best = max(best, sum(1 for x in w if x.startswith("<spk:")) / window)
    return best


def analyze_text(text):
    """Loop statistics on decoded text. Returns a stats dict (no raw text)."""
    words = text.split()
    tags = {}
    for m in SPEAKER_TAG_RE.finditer(text):
        k = f"spk:{m.group(1)}"
        tags[k] = tags.get(k, 0) + 1
    rate = _trigram_repeat_rate(words)
    g8 = _max_8gram_count(words)
    dens = _max_tag_density_window(words)
    loop = (rate >= TRIGRAM_REPEAT_RATE_LOOP or g8 >= MAX_8GRAM_LOOP
            or dens >= TAG_DENSITY_LOOP)
    return {
        "n_words": len(words),
        "speaker_tags": tags,
        "trigram_repeat_rate": round(rate, 4),
        "max_8gram_count": g8,
        "max_tag_density_window": round(dens, 4),
        "loop_detected": bool(loop),
    }


# ------------------------------------------------------------- live monitor

class RepMonitor:
    """Streaming repetition monitor over raw token ids.

    Feeds on_token(id) per generated token. When a loop indicator is sustained
    for STOP_CONFIRM_TOKENS consecutive tokens, it calls the registered stop
    callback (wired by the inference child to GenerationMixin.stop()) and
    records where the stop was requested. No tokens are edited or dropped.
    """

    def __init__(self, trigram_window=TRIGRAM_TAIL_TOKENS,
                 max_8gram=MAX_8GRAM_LOOP,
                 tag_window=TAG_WINDOW_TOKENS,
                 tag_density=TAG_DENSITY_LOOP,
                 stop_confirm=STOP_CONFIRM_TOKENS,
                 rate_threshold=TRIGRAM_REPEAT_RATE_LOOP):
        if trigram_window < 12 or tag_window < 12:
            raise ValueError("trigram_window and tag_window must be >= 12")
        if stop_confirm < 1:
            raise ValueError("stop_confirm must be >= 1")
        self.trigram_window = trigram_window
        self.max_8gram = max_8gram
        self.tag_window = tag_window
        self.tag_density = tag_density
        self.stop_confirm = stop_confirm
        self.rate_threshold = rate_threshold

        self._n = 0
        self._recent = deque(maxlen=2)
        self._trigrams = deque(maxlen=trigram_window)
        self._tri_count = Counter()
        self._tail8 = deque(maxlen=7)
        self._gram8 = Counter()
        self._tag_flags = deque(maxlen=tag_window)
        self._tag_token_ids = set()
        self._suspect = False
        self._suspect_tokens = 0
        self._stop_requested_at = None
        self._stop_cb = None

    def on_stop(self, callback):
        self._stop_cb = callback

    def set_tag_token_ids(self, ids):
        self._tag_token_ids = set(ids)

    def on_token(self, tok):
        self._n += 1

        # trigram bookkeeping over a sliding window
        if len(self._recent) == 2:
            tri = (self._recent[0], self._recent[1], tok)
            self._tri_count[tri] += 1
            if len(self._trigrams) == self.trigram_window:
                old = self._trigrams[-1]
                self._tri_count[old] -= 1
                if self._tri_count[old] <= 0:
                    del self._tri_count[old]
            self._trigrams.append(tri)
        self._recent.append(tok)

        # 8-gram bookkeeping
        if len(self._tail8) == 7:
            g = tuple(self._tail8) + (tok,)
            self._gram8[g] += 1
            if self._gram8[g] >= self.max_8gram:
                self._suspect = True
        self._tail8.append(tok)

        # tag density over a sliding token window
        is_tag = tok in self._tag_token_ids
        self._tag_flags.append(is_tag)

        self._evaluate()

    def _trigram_rate(self):
        if len(self._trigrams) < 12:
            return 0.0
        repeats = sum(c - 1 for c in self._tri_count.values() if c > 1)
        return repeats / len(self._trigrams)

    def _tag_density(self):
        if not self._tag_flags:
            return 0.0
        return sum(self._tag_flags) / len(self._tag_flags)

    def _evaluate(self):
        if self._stop_requested_at is not None:
            return
        suspicious = (self._trigram_rate() >= self.rate_threshold
                      or (self._gram8 and max(self._gram8.values()) >= self.max_8gram)
                      or self._tag_density() >= self.tag_density)
        if not suspicious:
            self._suspect_tokens = 0
            return
        self._suspect_tokens += 1
        if self._suspect_tokens >= self.stop_confirm:
            self._stop_requested_at = self._n
            if self._stop_cb is not None:
                self._stop_cb()

    def report(self):
        g8 = max(self._gram8.values()) if self._gram8 else 0
        return {
            "n_tokens": self._n,
            "trigram_repeat_rate": round(self._trigram_rate(), 4),
            "max_8gram_count": g8,
            "max_tag_density_window": round(self._tag_density(), 4),
            "loop_detected": bool(self._suspect
                                  or self._stop_requested_at is not None
                                  or g8 >= self.max_8gram
                                  or self._trigram_rate() >= self.rate_threshold
                                  or self._tag_density() >= self.tag_density),
            "stop_requested_at": self._stop_requested_at,
        }


# ------------------------------------------------------------- planning

def _slice_label(part: int, i: int) -> str:
    return f"part{part}-slice{i}" if i else f"part{part}"


def _plan_slices(decode_state: dict, part: int, n: int) -> list:
    a, b = decode_state["boundaries_samples"][part - 1], \
        decode_state["boundaries_samples"][part]
    total = b - a
    base = total // n
    rem = total % n
    out, cur = [], a
    for i in range(1, n + 1):
        end = cur + base + (1 if i <= rem else 0)
        dur = (end - cur) / decode_state["rate"]
        # max_new_tokens: 8192 covers the pilot-implied density with ~2x
        # margin for ~10-min audio (pilot: ~4.55 gen tokens/s of audio ->
        # ~2,780 tokens for 610.8 s; part1: ~2.57 -> ~1,570). 8192 is
        # safe headroom while still capping a degenerate run at 8,192
        # tokens instead of 16,384.
        out.append({
            "part": part,
            "label": _slice_label(part, i),
            "start_sample": cur,
            "end_sample": end,
            "start_s": cur / decode_state["rate"],
            "end_s": end / decode_state["rate"],
            "duration_s": dur,
            "max_new_tokens": 8192,
        })
        cur = end
    return out


def plan_part2_slices(decode_state: dict) -> list:
    """Three equal sample-accurate slices tiling the original part2 range."""
    return _plan_slices(decode_state, part=2, n=3)


def plan_part3_slice(decode_state: dict) -> dict:
    """The original part3 range, unsplit (approved 3-part logic)."""
    a, b = decode_state["boundaries_samples"][2], decode_state["boundaries_samples"][3]
    return {"part": 3, "label": "part3",
            "start_sample": a, "end_sample": b,
            "start_s": a / decode_state["rate"],
            "end_s": b / decode_state["rate"],
            "duration_s": (b - a) / decode_state["rate"],
            "max_new_tokens": 16384}


def plan_part_slice(decode_state: dict, part: int, n_slices: int = 3) -> dict:
    """Single sub-slice or whole part. For n_slices==1, the whole part range."""
    if part not in (1, 2, 3):
        raise ValueError(f"part must be 1..3: {part}")
    if n_slices == 1:
        a, b = decode_state["boundaries_samples"][part - 1], \
            decode_state["boundaries_samples"][part]
        return {"part": part, "label": f"part{part}",
                "start_sample": a, "end_sample": b,
                "start_s": a / decode_state["rate"],
                "end_s": b / decode_state["rate"],
                "duration_s": (b - a) / decode_state["rate"],
                "max_new_tokens": 16384}
    return _plan_slices(decode_state, part, n_slices)[0]
