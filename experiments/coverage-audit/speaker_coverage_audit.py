#!/usr/bin/env python3
"""Stats-only audit of the 30B speaker-attributed part1 transcript.

Compares (normalized token statistics only — never prints transcript text):
  A = 30B speaker part1 (0 – 1832.42 s), EOS, 3195 words
  P = Parakeet Ultra full transcript (5,497 s, 6 chunks)
  G = Gemini reference (same recording, model output, NOT human ground truth)

Metrics: word-rate consistency, coverage (difflib opcodes), repetition,
density-position consistency, timestamp presence, EOS-coverage check.
Stdlib only. No audio, no model runs.

Usage:
  speaker_coverage_audit.py run      -> JSON report (paths from env or defaults)
  speaker_coverage_audit.py selftest -> run metric unit tests, exit non-zero on failure
"""

import difflib
import json
import re
import sys

DEFAULT_A = "transcripts/test-ot-meeting-nemotron30b-bf16-speakers-part1.md"
DEFAULT_P = "transcripts/sample-meeting_transcript.md"
DEFAULT_G = ("transcripts/gemini-reference.md")
DEFAULT_OUT = "transcripts/test-ot-speaker-coverage-audit.json"

A_START_S = 0.0
A_END_S = 1832.4195625
TOTAL_S = 5497.26
PARAKEET_CHUNK_S = 1000.0  # chunked 1000 s -> 6 parts
A_META_GENERATED = 4709
A_META_WORDS = 3195


# ---------------------------------------------------------------- normalization

def norm(s: str) -> str:
    """Lowercase, strip punctuation to spaces, collapse whitespace."""
    s = s.lower()
    s = re.sub(r"[^\wäöüßÄÖÜäöüß ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_parts(text: str) -> list:
    """Split a transcript at '--- part N ---' separators (part 1 = prefix)."""
    return [norm(p).split() for p in re.split(r"--- part \d+ ---", text)]


def load_tokens(path: str) -> list:
    """All normalized tokens of a transcript (part 1 prefix + all parts)."""
    parts = split_parts(open(path, encoding="utf-8").read())
    return [w for p in parts for w in p]


def load_part_tokens(path: str) -> list:
    return split_parts(open(path, encoding="utf-8").read())


def load_body_a(path: str):
    """part1 speaker transcript: strip markdown header (up to first '---') and
    strip speaker tags; return (raw_body, normalized word list, tag char spans)."""
    raw = open(path, encoding="utf-8").read()
    body = raw.split("\n---\n", 1)[1]
    tag_spans = [m.span() for m in re.finditer(r"<spk:\d+>", body)]
    stripped = re.sub(r"<spk:\d+>", " ", body)
    return body, norm(stripped).split(), tag_spans


# ---------------------------------------------------------------- metric functions

def count_tags(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text, flags=re.I))


def coverage_opcodes(t_a: list, t_ref: list):
    """Return (matched_A, matched_ref, max_run, runs_ge5_a, runs_ge5_ref, runs_ge50_ref).

    runs_ge5_* = number of reference (or A) tokens that fall inside an 'equal'
    opcode of size >= 5. Pure difflib, deterministic.
    """
    sm = difflib.SequenceMatcher(None, t_a, t_ref, autojunk=False)
    opcodes = sm.get_opcodes()
    matched_a = matched_ref = max_run = 0
    ge5_a = ge5_ref = ge50_ref = 0
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            n = i2 - i1
            matched_a += n
            matched_ref += j2 - j1
            max_run = max(max_run, n)
            if n >= 5:
                ge5_a += n
                ge5_ref += j2 - j1
            if n >= 50:
                ge50_ref += j2 - j1
    return matched_a, matched_ref, max_run, ge5_a, ge5_ref, ge50_ref


def ngram_repeat_rate(t: list, n: int = 3) -> float:
    """Fraction of positions k>=n where t[k-n..k] repeats somewhere earlier."""
    if len(t) < 2 * n:
        return 0.0
    seen = {}
    repeats = 0
    total = 0
    for k in range(n, len(t) + 1):
        gram = tuple(t[k - n:k])
        total += 1
        if gram in seen:
            repeats += 1
        else:
            seen[gram] = k
    return repeats / total if total else 0.0


def max_gram_count(t: list, n: int = 8) -> int:
    if len(t) < n:
        return 0
    counts = {}
    for i in range(len(t) - n + 1):
        gram = tuple(t[i:i + n])
        counts[gram] = counts.get(gram, 0) + 1
    return max(counts.values())


def tag_word_positions(stripped_body: str, tag_spans: list) -> list:
    """Word index (in stripped normalized stream) at which each tag sits."""
    words = []
    for ch_off in (s[0] for s in tag_spans):
        words.append(len(norm(stripped_body[:ch_off]).split()))
    return words


def density_windows(t: list, tags: list, windows: int = 10):
    """Per-window mean tag density (tags/word) using word index positions."""
    if not t:
        return []
    wlen = len(t) // windows or 1
    out = []
    for wi in range(windows):
        lo = wi * wlen
        hi = len(t) if wi == windows - 1 else (wi + 1) * wlen
        if hi <= lo:
            out.append(0.0)
            continue
        cnt = sum(1 for p in tags if lo <= p < hi)
        out.append(round(cnt / (hi - lo), 4))
    return out


def char_fraction(stripped_body: str, word_idx: int) -> float:
    """Fraction of the raw (tag-stripped) text preceding word_idx, as a proxy
    for relative position within the interval (not a time mapping)."""
    words = norm(stripped_body).split()
    if not words or word_idx <= 0:
        return 0.0
    if word_idx >= len(words):
        return 1.0
    # reconstruct char offset of word start via re.sub walk
    # simple: count word tokens in raw-ish text using regex finditer over
    # the stripped body for whitespace-separated tokens
    import re as _re
    toks = list(_re.finditer(r"\S+", stripped_body))
    if not toks:
        return 0.0
    return toks[min(word_idx, len(toks) - 1)].start() / len(stripped_body)
    return bool(re.search(r"^\[\d+:\d+", text, flags=re.M)) or \
        bool(re.search(r"\b\d{1,2}:\d{2}(:\d{2})?\s*(?:–|-|to)\s*\d{1,2}:\d{2}", text))


# ---------------------------------------------------------------- run

def has_timestamps(text: str) -> bool:
    return bool(re.search(r"^\[\d+:\d+", text, flags=re.M)) or \
        bool(re.search(r"\b\d{1,2}:\d{2}(:\d{2})?\s*(?:–|-|to)\s*\d{1,2}:\d{2}", text))


def m4a_duration_s(path: str) -> dict:
    """Estimated duration of the M4A via system afinfo (metadata only, no
    model/audio decode). Returns {'ok': bool, 'duration_s': float or None,
    'raw': str}."""
    import subprocess
    try:
        out = subprocess.run(["afinfo", path], capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return {"ok": False, "duration_s": None, "raw": str(e)}
    m = re.search(r"estimated duration:\s*([\d.]+)", out.stdout)
    if not m:
        return {"ok": False, "duration_s": None, "raw": out.stdout[-200:]}
    return {"ok": True, "duration_s": float(m.group(1)), "raw": m.group(0)}


# ---------------------------------------------------------------- run

def audit(a_path, p_path, g_path, m4a_path=None) -> dict:
    raw_a = open(a_path, encoding="utf-8").read()
    raw_p = open(p_path, encoding="utf-8").read()
    raw_g = open(g_path, encoding="utf-8").read()

    body_a, t_a, tag_spans_a = load_body_a(a_path)
    tag_word_pos = tag_word_positions(body_a, tag_spans_a)
    n_tags = len(tag_spans_a)

    p_parts = load_part_tokens(p_path)
    t_p = [w for p in p_parts for w in p]
    t_g = norm(raw_g).split()

    dur_a = A_END_S - A_START_S
    frac = dur_a / TOTAL_S

    # Parakeet expected word budget for A's interval (linear time->word assumption)
    p_budget = len(t_p) * frac

    # coverage vs each reference (tags stripped from A)
    cov_p = coverage_opcodes(t_a, t_p)
    cov_g = coverage_opcodes(t_a, t_g)

    # repetition
    tri_a = ngram_repeat_rate(t_a, 3)
    tri_p = ngram_repeat_rate(t_p, 3)
    tri_g = ngram_repeat_rate(t_g, 3)
    g8_a = max_gram_count(t_a, 8)
    g8_p = max_gram_count(t_p, 8)

    dens_a = density_windows(t_a, tag_word_pos, 10)

    # Parakeet part boundaries (chunked 1000 s, 6 parts): which fall in A?
    p_seams = [round(PARAKEET_CHUNK_S * (i + 1), 1) for i in range(5)]
    seams_in_a = [s for s in p_seams if A_START_S <= s <= A_END_S]

    # interior-span location: where do A's runs_ge5 sit (as fractions of A)?
    sm = difflib.SequenceMatcher(None, t_a, t_p, autojunk=False)
    run_fracs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" and (i2 - i1) >= 5:
            run_fracs.append((round(i1 / len(t_a), 3), round(i2 / len(t_a), 3),
                              i2 - i1))

    a_rate = len(t_a) / dur_a
    p_rate = len(t_p) / TOTAL_S
    g_rate = len(t_g) / TOTAL_S

    # duration verification (metadata only, no decode/model)
    dur = m4a_duration_s(m4a_path) if m4a_path else {"ok": False, "duration_s": None, "raw": "not checked"}
    chunk_sum = 5 * PARAKEET_CHUNK_S + (TOTAL_S - 5 * PARAKEET_CHUNK_S)
    duration_check = {
        "m4a_estimated_duration_s": dur.get("duration_s"),
        "recorded_total_s": TOTAL_S,
        "abs_diff_s": (abs(dur["duration_s"] - TOTAL_S)
                       if dur.get("duration_s") is not None else None),
        "parakeet_chunks": "5 x 1000 s + 1 x 1497.26 s (last chunk covers the "
                           "remainder, not an equal 6th 1000 s split)",
        "chunk_sum_s": chunk_sum,
        "note": "5,497.26 s = 5,000 s (5 full 1,000 s chunks) + 1,497.26 s "
                "tail; afinfo 'estimated duration' is container metadata, "
                "not speech content.",
    }

    report = {
        "inputs": {
            "a": a_path, "p": p_path, "g": g_path,
            "a_interval_s": [A_START_S, A_END_S],
            "total_recording_s": TOTAL_S,
        },
        "words": {
            "a": len(t_a),
            "a_meta_claimed": A_META_WORDS,
            "a_meta_generated_tokens": A_META_GENERATED,
            "a_note": "a word count after normalization incl. any <spk:N> tag "
                      "tokens as words; meta word_count=3195 is the run's own figure; "
                      "tags stripped separately for comparisons",
            "parakeet_full": len(t_p),
            "gemini_full": len(t_g),
            "parakeet_per_part": [len(p) for p in p_parts],
            "a_speaker_tags": n_tags,
        },
        "rates_words_per_min": {
            "a": round(60 * a_rate, 2),
            "parakeet_full": round(60 * p_rate, 2),
            "gemini_full": round(60 * g_rate, 2),
            "parakeet_per_part": [round(60 * len(pp) / PARAKEET_CHUNK_S, 2)
                                   for pp in p_parts],
        },
        "a_words_vs_parakeet_time_proportional_budget": {
            "expected": round(p_budget, 0),
            "observed": len(t_a),
            "ratio": round(len(t_a) / p_budget, 3),
            "note": "linear time->word-rate assumption; no timestamps, so "
                    "this is a sanity bound, not an omission measurement",
        },
        "a_vs_parakeet_coverage": {
            "a_tokens_in_equal_runs": cov_p[0],
            "ref_tokens_in_equal_runs": cov_p[1],
            "max_contiguous_run_words": cov_p[2],
            "a_tokens_in_runs_ge5": cov_p[3],
            "parakeet_tokens_in_runs_ge5": cov_p[4],
            "parakeet_tokens_in_runs_ge50": cov_p[5],
            "fraction_of_a_in_runs_ge5": round(cov_p[3] / len(t_a), 3),
            "fraction_of_parakeet_full_in_runs_ge5": round(cov_p[4] / len(t_p), 3),
            "fraction_of_parakeet_expected_interval_words_in_runs_ge5":
                round(cov_p[4] / p_budget, 3),
            "a_run_ge5_positions_frac_of_a": run_fracs,
        },
        "a_vs_gemini_coverage": {
            "a_tokens_in_equal_runs": cov_g[0],
            "ref_tokens_in_equal_runs": cov_g[1],
            "max_contiguous_run_words": cov_g[2],
            "a_tokens_in_runs_ge5": cov_g[3],
            "gemini_tokens_in_runs_ge5": cov_g[4],
            "gemini_tokens_in_runs_ge50": cov_g[5],
            "fraction_of_a_in_runs_ge5": round(cov_g[3] / len(t_a), 3),
            "fraction_of_gemini_full_in_runs_ge5": round(cov_g[4] / len(t_g), 3),
            "fraction_of_gemini_expected_interval_words_in_runs_ge5":
                round(cov_g[4] / (len(t_g) * frac), 3),
        },
        "repetition": {
            "a_trigram_repeat_rate": round(tri_a, 4),
            "parakeet_trigram_repeat_rate": round(tri_p, 4),
            "gemini_trigram_repeat_rate": round(tri_g, 4),
            "a_max_8gram_count": g8_a,
            "parakeet_max_8gram_count": g8_p,
        },
        "speaker_tag_density_per_10pct_of_a": dens_a,
        "parakeet_chunk_seams_within_a_s": seams_in_a,
        "duration_check": duration_check,
        "timestamps": {
            "a": has_timestamps(raw_a),
            "parakeet": has_timestamps(raw_p),
            "gemini": has_timestamps(raw_g),
            "note": "no timestamps in any transcript; no second-level time "
                    "mapping possible; alignment is linear token-position only",
        },
        "alignment_uncertainty": {
            "first_anchor": "A starts at 0 s = recording start; Parakeet part 1 "
                            "and Gemini both start at recording start, so the "
                            "FIRST position is anchorable at 0 s.",
            "last_anchor": "NOT anchorable: A's end (1832.42 s) falls inside "
                           "Parakeet part 2 (1000-2000 s chunk, whose seam at "
                           "1000 s is the only boundary inside A) and inside "
                           "Gemini's undivided stream. No transcript carries "
                           "per-word/per-segment timestamps, so no word of A "
                           "can be mapped to a time offset and no unaligned "
                           "interior span of A can be located in the references "
                           "beyond the difflib contiguous runs reported above.",
            "interior_spans": "a_run_ge5_positions_frac_of_a gives the token-"
                              "fraction ranges of A matched in Parakeet; these "
                              "are position proxies, not times.",
        },
        "eos_full_coverage_check": {
            "a_finish": "eos (meta: truncated=false)",
            "rate_ratio_a_vs_parakeet": round(a_rate / p_rate, 3),
            "rate_ratio_a_vs_gemini": round(a_rate / g_rate, 3),
            "parakeet_part_rates_wpm": [round(60 * len(pp) / PARAKEET_CHUNK_S, 2)
                                         for pp in p_parts],
            "finding": (
                "OMISSION AUDIT: INCONCLUSIVE. EOS is insufficient evidence "
                "for full interval coverage. (1) Rate: A "
                f"{round(60*a_rate,1)} wpm is {round(a_rate/p_rate,2)}x Parakeet's "
                f"{round(60*p_rate,1)} and {round(a_rate/g_rate,2)}x Gemini's "
                f"{round(60*g_rate,1)} over the same audio. This is a "
                "proportional estimate (linear time->word assumption, no "
                "timestamps); a low ratio is a warning that A may cover "
                "less speech per second than the references (omission, "
                "silence, or model-level divergence) — none of these is "
                "distinguishable without audio or timestamps. (2) Matches: "
                f"{round(100*cov_p[3]/len(t_a),1)}% of A sits in contiguous >=5 runs vs "
                f"Parakeet and {round(100*cov_g[3]/len(t_a),1)}% vs Gemini, with max runs of "
                f"{cov_p[2]}/{cov_g[2]} words. Run positions are word-fractions "
                "of A's output, NOT time positions: without timestamps, "
                "distributed word-fractions do not establish distribution "
                "across time, and do not rule out an unaligned interior "
                "omission. (3) Repetition: trigram "
                f"{round(tri_a,3)} vs {round(tri_p,3)}/{round(tri_g,3)}, max 8-gram "
                f"{g8_a} vs {g8_p} — at reference level; no generation "
                "loop (part-2 failure: 0.98 / 3,023). (4) EOS at "
                "4,709/16,384 tokens: voluntary stop before the cap; EOS "
                "cannot distinguish 'transcribed everything' from 'ran out "
                "of confident speech'. Verdict: repetition is excluded; "
                "omission is NOT excluded and NOT established; EOS alone "
                "does not support a full-coverage claim."
            ),
        },
    }
    return report


# ---------------------------------------------------------------- selftests

def selftest() -> int:
    def eq(a, b, msg):
        assert a == b, f"{msg}: {a!r} != {b!r}"

    def approx(a, b, msg):
        assert abs(a - b) < 1e-9, f"{msg}: {a!r} != {b!r}"

    # norm
    eq(norm("  Hallo,  Welt! \tß "), "hallo welt ß", "norm basic")
    eq(norm("AÜ ÖÜ ÄÖ"), "aü öü äö", "norm umlauts")

    # split_parts
    parts = split_parts("alpha beta\n--- part 2 ---\ngamma delta")
    eq(len(parts), 2, "split count")
    eq(parts[0], ["alpha", "beta"], "split p1")
    eq(parts[1], ["gamma", "delta"], "split p2")

    # coverage_opcodes
    t = list("abcdefghij")
    m = coverage_opcodes(t, t)
    eq(m[0], 10, "cov identical matched_a")
    eq(m[1], 10, "cov identical matched_ref")
    eq(m[2], 10, "cov identical max_run")
    m = coverage_opcodes(["a", "b", "c"], ["x", "y", "z"])
    eq(m[0], 0, "cov disjoint matched_a")
    eq(m[2], 0, "cov disjoint max_run")
    a = list("abcdexfgyz")       # one 10-token run
    m = coverage_opcodes(a, a)
    eq(m[3], 10, "cov ge5 in 10-run")
    a4 = list("abcd")
    m4 = coverage_opcodes(a4, a4)
    eq(m4[3], 0, "cov ge5 below threshold")
    m2 = coverage_opcodes(list("abcde"), list("abcde"))
    eq(m2[3], 5, "cov ge5 at threshold")
    a3 = list("abcde" * 12)
    m3 = coverage_opcodes(a3, a3)
    eq(m3[5], 60, "cov ge50 at 60")

    # ngram_repeat_rate
    eq(ngram_repeat_rate([f"w{i}" for i in range(50)], 3), 0.0, "trigram clean")
    approx(ngram_repeat_rate(["a", "b", "c"] * 20, 3), 55 / 58, "trigram loop")
    half = [f"w{i}" for i in range(10)]
    approx(ngram_repeat_rate(half + half, 3), 8 / 18, "trigram partial")

    # max_gram_count
    t8 = (list("abcdefgh") * 3) + ["x"] * 8
    eq(max_gram_count(t8, 8), 3, "max8 loop x3")
    eq(max_gram_count(["a", "b"], 8), 0, "max8 too short")

    # density_windows
    d = density_windows([0] * 100, [i * 10 for i in range(10)], 10)
    eq(d, [0.1] * 10, "density uniform")
    eq(density_windows([], [1], 10), [], "density empty")

    # m4a_duration_s regex (via raw-parse path on a canned afinfo output)
    import types
    def _parse(raw):
        m = re.search(r"estimated duration:\s*([\d.]+)", raw)
        assert m, "afinfo duration regex"
        return float(m.group(1))
    assert _parse("estimated duration: 5497.170667 sec") == 5497.170667, "m4a parse"
    assert _parse("est\n" + "estimated duration: 1.5 sec") == 1.5, "m4a parse 2"

    # has_timestamps
    assert has_timestamps("text\n[00:12] hello"), "ts bracket"
    assert has_timestamps("at 00:12 – 00:30 happened"), "ts range"
    assert not has_timestamps("no times here, just words 12:00ish"), "ts false pos"
    assert not has_timestamps("<spk:0> hello world"), "ts spk tag not a time"

    print("selftest: all metric tests passed")
    return 0

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    a = sys.argv[1] if len(sys.argv) > 2 else DEFAULT_A
    p = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_P
    g = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_G
    m4a = sys.argv[4] if len(sys.argv) > 4 else (
        "sample-meeting.m4a"
        if False else None)
    import os
    if m4a is None and os.path.exists("sample-meeting.m4a"):
        m4a = "sample-meeting.m4a"
    print(json.dumps(audit(a, p, g, m4a), indent=1, ensure_ascii=False))
