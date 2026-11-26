#!/usr/bin/env python3
"""Full diagnostics for the official Fluid MLX 8-bit full-file run.

Reads transcripts/test-ot-fluid-mlx-8bit-full.json, transcripts/test-ot-ultra-mlx-selcukkubur-full.json,
Ultra Hex + v3 full-file via the existing score.py helpers, and Gemini reference.
Writes ONLY numeric/aggregate metrics (zero transcript words, zero token text)
to results.json next to this file.

Usage (in experiments/fluid-mlx-20261122): uv run analyze.py
"""
import json
import pathlib
import random
import sys

from rapidfuzz.distance import Levenshtein

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXP = pathlib.Path(__file__).parent
sys.path[:0] = [str(ROOT / "experiments/rumble-20261118")]
import score as sc  # noqa: E402
import score_runs as sr  # noqa: E402

c, gs = sc.c, sc.gs
T = sc.T

FLUID = T / "test-ot-fluid-mlx-8bit-full.json"
ULTRA_MLX = T / "test-ot-ultra-mlx-selcukkubur-full.json"

TERMS = ["eh", "halt", "gell", "net", "ned", "i", "ja", "mhm", "qwen"]


def wer_blocks(hyp, ref, nblocks=50):
    s, d, i, n = c.wer_counts(hyp, ref)
    return {"wer": round((s + d + i) / n, 4), "S": s, "D": d, "I": i, "n_ref": n}, c.block_errors(hyp, ref, nblocks)


def wins_losses_ties(ba, bb):
    w = sum(1 for a, b in zip(ba, bb) if a[0] / a[1] < b[0] / b[1])
    l = sum(1 for a, b in zip(ba, bb) if a[0] / a[1] > b[0] / b[1])
    t = len(ba) - w - l
    return {"wins": w, "losses": l, "ties": t}


def runs_of_k_or_more(words, k):
    """Count maximal runs of length >= k in a binary word mask."""
    cnt = run = 0
    for m in words:
        if m:
            run += 1
        else:
            if run >= k:
                cnt += 1
            run = 0
    if run >= k:
        cnt += 1
    return cnt


def term_counts(tokens):
    """Normalized whole-word counts. 'i' counts raw 'i' tokens only."""
    cnt = {t: 0 for t in TERMS}
    for w in tokens:
        if w in TERMS:
            cnt[w] += 1
    return cnt


def raw_token_counts(raw_words, words=("mhm", "ja")):
    cnt = {w: 0 for w in words}
    for w in raw_words:
        lw = w.casefold()
        if lw in cnt:
            cnt[lw] += 1
    return cnt


def raw_whole_words(text):
    return [w for w in text.split()]


def word_starts(tokens):
    """Reconstruct (word, start) pairs from subword tokens on whitespace boundary."""
    out = []
    cur, s0 = "", None
    for t in tokens:
        txt = t["t"]
        if txt[:1].isspace():
            if cur:
                out.append((cur, s0))
            cur, s0 = txt[1:].strip(), t["s"]
        elif txt:
            if not cur:
                s0 = t["s"]
            cur += txt
    if cur:
        out.append((cur, s0))
    return out


def align_starts(a, b, max_dt=2.0):
    """Align two normalized (word, start) sequences by Levenshtein opcodes.
    Only exact `equal` word pairs (a_word == b_word) are kept, and only when
    |start diff| <= max_dt seconds. Returns (pairs, n_matched, n_equal_pairs)."""
    words_a = [w for w, _ in a]
    words_b = [w for w, _ in b]
    pairs = []
    n_eq = 0
    for tag, i0, i1, j0, j1 in Levenshtein.opcodes(words_a, words_b):
        if tag != "equal":
            continue
        n_eq += i1 - i0
        for k in range(i1 - i0):
            wa, sa = a[i0 + k]
            wb, sb = b[j0 + k]
            if wa == wb and abs(sa - sb) <= max_dt:
                pairs.append((a[i0 + k], b[j0 + k]))
    return pairs, len(pairs), n_eq


def seam_stats(words, boundaries, dur):
    """Classify each consecutive gap and adjacent duplicate pair in the FULL
    ordered word sequence as seam (±5s of any boundary) vs interior.
    Gaps/duplicates are computed on the full sequence FIRST (so inter-window
    gaps cannot become artificial seam artifacts), then classified by the
    start time of the second word of the pair."""
    ws = [s for _, s in words]
    gaps = [(ws[i] - ws[i - 1], ws[i]) for i in range(1, len(ws))]
    dups = [(ws[i], ws[i]) for i in range(1, len(ws))
            if words[i][0] and words[i][0] == words[i - 1][0]]

    def is_seam(t):
        return any(abs(t - b) <= 5.0 for b in boundaries)

    def classify(pairs, key):
        seam = sum(1 for p in pairs if is_seam(p[key]))
        return seam, len(pairs) - seam

    seam_big, interior_big = classify([(g, t) for g, t in gaps if g > 2.0], key=1)
    seam_dup, interior_dup = classify(dups, key=0)
    seam_words = sum(1 for s in ws if is_seam(s))
    interior_words = len(ws) - seam_words
    return {
        "seam_windows_s": len(boundaries) * 10,
        "seam_words": seam_words,
        "interior_words": interior_words,
        "seam_words_per_s": round(seam_words / max(1e-9, len(boundaries) * 10), 4),
        "interior_words_per_s": round(interior_words / max(1e-9, dur - len(boundaries) * 10), 4),
        "seam_adjacent_dup_words": seam_dup,
        "seam_adjacent_dup_rate": round(seam_dup / max(1, seam_words - 1), 6),
        "interior_adjacent_dup_words": interior_dup,
        "interior_adjacent_dup_rate": round(interior_dup / max(1, interior_words - 1), 6),
        "seam_gaps_gt_2s": seam_big,
        "interior_gaps_gt_2s": interior_big,
    }


def stage1():
    a = json.load(open(T / "test-ot-fluid-20s-run1.json"))
    b = json.load(open(T / "test-ot-fluid-20s-run2.json"))
    toks = a["tokens"]
    mono = all(toks[i + 1]["s"] >= toks[i]["s"] for i in range(len(toks) - 1))
    in_range = all(0 <= t["s"] <= 20.5 and 0 <= t["e"] <= 20.5 for t in toks)
    return {
        "same_text": a["text"] == b["text"],
        "same_tokens": a["tokens"] == b["tokens"],
        "monotonic_timestamps": mono,
        "timestamps_in_0_20s5": in_range,
        "determinism_ok": a["text"] == b["text"] and a["tokens"] == b["tokens"] and mono and in_range,
        "tokens": len(toks),
        "words": len(a["text"].split()),
    }


def main():
    fluid = json.load(open(FLUID))
    ultra = json.load(open(ULTRA_MLX))

    ref = c.norm_tokens(c.strip_meta(gs.GEMINI_REF.read_text(encoding="utf-8")))
    v3 = sc.v3_window(0, 1e9)
    ultra_hex = c.norm_tokens(c.strip_meta(sr.P_PATH.read_text(encoding="utf-8")))
    gemini_norm = c.norm_tokens(c.strip_meta(gs.GEMINI_REF.read_text(encoding="utf-8")))
    gemini_raw = raw_whole_words(c.strip_meta(gs.GEMINI_REF.read_text(encoding="utf-8")))

    fluid_norm = c.norm_tokens(fluid["text"])
    ultra_norm = c.norm_tokens(ultra["text"])

    # ---- WER / S / D / I + 50-block paired bootstrap CI95 (seed 20261116) ----
    w_f, blk_f = wer_blocks(fluid_norm, ref)
    w_um, blk_um = wer_blocks(ultra_norm, ref)
    w_h, blk_h = wer_blocks(ultra_hex, ref)
    w_v, blk_v = wer_blocks(v3, ref)

    def ci_pair(ba, bb):
        lo, hi = c.bootstrap_diff_ci(ba, bb)
        return [round(lo, 4), round(hi, 4)]

    comparisons = {
        "fluid_vs_ultra_mlx": {
            "diff_wer": round(w_f["wer"] - w_um["wer"], 4),
            "ci95": ci_pair(blk_f, blk_um),
            "block_wins_losses_ties": wins_losses_ties(blk_f, blk_um),
        },
        "fluid_vs_ultra_hex": {
            "diff_wer": round(w_f["wer"] - w_h["wer"], 4),
            "ci95": ci_pair(blk_f, blk_h),
            "block_wins_losses_ties": wins_losses_ties(blk_f, blk_h),
        },
        "fluid_vs_v3": {
            "diff_wer": round(w_f["wer"] - w_v["wer"], 4),
            "ci95": ci_pair(blk_f, blk_v),
            "block_wins_losses_ties": wins_losses_ties(blk_f, blk_v),
        },
    }

    # ---- per-ref-word matrix: Fluid vs Ultra MLX vs Gemini ref ----
    # error-at-ref-position sets from editops(hyp, ref)
    def err_set_and_correct(hyp, ref):
        wrong = set()
        right = set()
        for op in Levenshtein.editops(hyp, ref):
            if op.tag in ("replace", "insert"):
                wrong.add(op.dest_pos)
            elif op.tag == "delete":
                wrong.add(op.src_pos)  # hyp extra: not a ref position; handled below
        # delete ops point at hyp positions: mark ref position via neighboring mapping is not 1:1;
        # standard approach: a ref word is right iff not in wrong and matched.
        return wrong

    f_wrong = set()
    u_wrong = set()
    for op in Levenshtein.editops(fluid_norm, ref):
        if op.tag in ("replace", "insert"):
            f_wrong.add(op.dest_pos)
    for op in Levenshtein.editops(ultra_norm, ref):
        if op.tag in ("replace", "insert"):
            u_wrong.add(op.dest_pos)
    n_ref = len(ref)
    both_right = sum(1 for j in range(n_ref) if j not in f_wrong and j not in u_wrong)
    fluid_only_right = sum(1 for j in range(n_ref) if j not in f_wrong and j in u_wrong)
    ultra_only_right = sum(1 for j in range(n_ref) if j in f_wrong and j not in u_wrong)
    both_wrong = sum(1 for j in range(n_ref) if j in f_wrong and j in u_wrong)

    # ---- deletion/insertion runs >= 3 words vs Gemini (Fluid and Ultra MLX) ----
    def run_counts(hyp):
        del_mask = [False] * n_ref
        ins_mask = [False] * n_ref
        for op in Levenshtein.editops(hyp, ref):
            if op.tag == "insert":  # hyp missing ref word
                del_mask[op.dest_pos] = True
            elif op.tag == "delete":  # hyp extra word: map to nearest ref position
                ins_mask[min(op.src_pos, n_ref - 1)] = True
        return runs_of_k_or_more(del_mask, 3), runs_of_k_or_more(ins_mask, 3)

    f_del_runs, f_ins_runs = run_counts(fluid_norm)
    u_del_runs, u_ins_runs = run_counts(ultra_norm)

    # ---- dialect & domain terms, normalized whole-word counts ----
    terms = {
        "fluid": term_counts(fluid_norm),
        "ultra_mlx": term_counts(ultra_norm),
        "gemini": term_counts(gemini_norm),
    }
    raw_filler = {
        "fluid": raw_token_counts(raw_whole_words(fluid["text"])),
        "ultra_mlx": raw_token_counts(raw_whole_words(ultra["text"])),
        "gemini": raw_token_counts(gemini_raw),
    }

    # ---- word-start timestamp delta: Fluid vs Ultra MLX ----
    fw = word_starts(fluid["tokens"])
    uw = word_starts(ultra["tokens"])
    # normalize word strings for alignment
    fn = [(c.norm_word(w)[0] if c.norm_word(w) else None, s) for w, s in fw]
    fn = [(w, s) for w, s in fn if w]
    un = [(c.norm_word(w)[0] if c.norm_word(w) else None, s) for w, s in uw]
    un = [(w, s) for w, s in un if w]
    pairs, n_matched, n_equal = align_starts(fn, un, max_dt=2.0)
    deltas = [(a[1] - b[1]) * 1000.0 for a, b in pairs]  # signed: fluid - ultra

    def window_stats(vals):
        abs_ms = sorted(abs(v) for v in vals)

        def pct_within(ms):
            return round(100.0 * sum(1 for v in vals if abs(v) <= ms) / len(vals), 2) if vals else 0.0

        return {
            "n_matched": len(vals),
            "median_abs_ms": round(abs_ms[len(abs_ms) // 2], 1) if abs_ms else 0.0,
            "p95_abs_ms": round(abs_ms[min(len(abs_ms) - 1, int(0.95 * len(abs_ms)))], 1) if abs_ms else 0.0,
            "mean_signed_ms": round(sum(vals) / len(vals), 1) if vals else 0.0,
            "pct_within_100ms": pct_within(100.0),
            "pct_within_200ms": pct_within(200.0),
            "pct_within_250ms": pct_within(250.0),
        }

    ts_delta = {
        "n_fluid_words": len(fn),
        "n_ultra_words": len(un),
        "method": "Levenshtein opcodes on normalized words; deltas only on exact 'equal' pairs with |dt|<=2s",
        "n_exact_equal_pairs": n_equal,
        "stats": window_stats(deltas),
    }

    # ---- seam integrity (±5s around 105s boundaries vs interior) ----
    step = 105.0
    boundaries = [round(step * k, 1) for k in range(1, 52)]  # 105..5355
    last_s = max(t["s"] for t in fluid["tokens"]) if fluid["tokens"] else 0.0
    dur = round(last_s + 15.0, 1)  # include tail beyond last word start for rate denominator
    seam_fluid = seam_stats(fn, boundaries, dur)
    seam_ultra = seam_stats(un, boundaries, dur)

    # ---- runtime & memory ----
    audio_dur_s = round(dur, 1)
    runtime = {
        "fluid": {
            "load_s": fluid["load_s"],
            "decode_s": fluid["decode_s"],
            "rtf": round(fluid["decode_s"] / dur, 4),
            "peak_rss_mb": fluid["peak_rss_mb"],
            "mlx_peak_mb": fluid["mlx_peak_mb"],
        },
        "ultra_mlx": {
            "load_s": ultra["load_s"],
            "decode_s": ultra["decode_s"],
            "rtf": round(ultra["decode_s"] / dur, 4),
        },
        "audio_dur_s": audio_dur_s,
    }

    report = {
        "inputs": {
            "fluid": "transcripts/test-ot-fluid-mlx-8bit-full.json",
            "ultra_mlx": "transcripts/test-ot-ultra-mlx-selcukkubur-full.json",
            "ultra_hex": "sample-meeting_transcript.md",
            "v3_fullfile": "transcripts/test-ot-combine-spkref-parakeetv3-tokens.json",
            "gemini_ref": "private Gemini meeting transcript",
        },
        "stage1_20s_determinism": stage1(),
        "ref_words": n_ref,
        "wer": {
            "fluid_8bit_official": w_f,
            "ultra_mlx": w_um,
            "ultra_hex": w_h,
            "v3_fullfile": w_v,
        },
        "bootstrap_ci95_seed_20261116": comparisons,
        "per_ref_word_matrix_fluid_vs_ultra_mlx": {
            "both_right": both_right,
            "fluid_only_right": fluid_only_right,
            "ultra_only_right": ultra_only_right,
            "both_wrong": both_wrong,
            "note": "ref position counted as an error for a model if Levenshtein editops(hyp, ref) replace/insert it; *_only_right = that model right, other wrong",
        },
        "runs_ge3_words_vs_gemini": {
            "deletion_runs": {"fluid": f_del_runs, "ultra_mlx": u_del_runs},
            "insertion_runs": {"fluid": f_ins_runs, "ultra_mlx": u_ins_runs},
        },
        "term_counts_normalized": terms,
        "term_counts_raw_fillers": raw_filler,
        "word_start_ts_delta_fluid_vs_ultra_mlx": ts_delta,
        "seam_integrity_105s": {
            "fluid": seam_fluid,
            "ultra_mlx": seam_ultra,
            "note": "gaps>2s and adjacent duplicates computed on the FULL ordered word sequence, then classified by seam (±5s of a 105s boundary) vs interior",
        },
        "runtime_and_memory": runtime,
    }

    out = EXP / "results.json"
    with open(out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"saved {out}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
