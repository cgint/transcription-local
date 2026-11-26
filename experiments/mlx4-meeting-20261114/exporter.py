"""Repeatable combined-transcript exporter (v2).

Reads coverage-manifest.json, validates every leaf with strict
tolerance, namespaces <spk:N> tags per leaf, and writes a new
combined transcript. NEVER modifies source outputs.

Validation checks (fail-fast):
  1. All selected metadata files exist
  2. All leaves: observed_eos.eos_terminated=True
  3. All leaves: count_cross_check.agrees=True (model count == observed non-EOS)
  4. All leaves: no loop (loop_stats.loop_detected=False, rep_stop_requested=False)
  5. All leaves: body non-empty AND contains actual <spk:N> tags
  6. All leaves: metadata start_s/end_s present and match leaf range
     (strict tolerance: 1e-6 s; last leaf has explicit tail-clip exception)
  7. Leaves contiguous: no overlap, no gap on [0, 5497.2586875]
  8. All raw <spk:N> tags namespaced (0 raw remain)

Tolerance:
  - Default: 1e-6 s (sub-microsecond; effectively exact)
  - Last leaf (test-ot-mlx4-meeting-a86400000-b87956800):
    metadata end_s=5497.3 (requested) vs actual 5497.2586875.
    Exact permitted overstatement: 0.0413125 s (661 samples).
    This is the ONLY permitted range deviation.

Tail-clip arithmetic:
  Last slice requested: 97.3 s x 16000 = 1,556,800 samples
  Decoder produced:     1,556,139 samples = 97.2586875 s
  Diff:                 661 samples = 0.0413125 s
  (NOT 1,556,160 as previously misstated.)
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRANSCRIPTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(HERE))),
    "transcripts")

# Timeline bounds: actual M4A duration (87,956,139 samples @ 16 kHz).
TIMELINE_START_S = 0.0
TIMELINE_END_S = 5497.2586875

# Strict tolerance: sub-microsecond (effectively exact).
TOL_S = 1e-6

# Explicit tail-clip exception for the last leaf ONLY.
TAIL_CLIP_AUDIT = {
    "label": "test-ot-mlx4-meeting-a86400000-b87956800",
    "requested_end_s": 5497.3,
    "actual_end_s": 5497.2586875,
    "clip_s": 0.0413125,
    "clip_samples": 661,
    "requested_slice_samples": 1556800,  # 97.3 * 16000
    "actual_slice_samples": 1556139,
    "reason": "M4A decoder produced 1,556,139 samples for the last "
              "slice (97.2586875 s); requested 1,556,800 (97.3 s x 16 kHz). "
              "661 samples short. Decoder clipping, not a model issue.",
}


def extract_body(path):
    """Extract the transcript body (after the '---' separator line)."""
    with open(path) as f:
        text = f.read()
    parts = text.split("\n---\n", 1)
    return parts[1].strip() if len(parts) > 1 else text.strip()


def namespace_tags(body, leaf_label):
    """Replace <spk:N> with <spk:{leaf_label}:N>."""
    def repl(m):
        return f"<spk:{leaf_label}:{m.group(1)}>"
    return re.sub(r"<spk:(\d+)>", repl, body)


def count_words_no_tags(text):
    """Count whitespace-separated tokens excluding <spk:*> tags."""
    cleaned = re.sub(r"<spk:[^>]+>", " ", text)
    return len(cleaned.split())


def load_leaf_meta(meta_path):
    """Load a leaf's metadata JSON."""
    with open(meta_path) as f:
        return json.load(f)


def validate_leaf(leaf, idx):
    """Validate a single leaf with strict checks.

    Returns (errors, meta). meta is None if file missing.
    """
    errors = []
    label = leaf["label"]
    start_s = leaf["start_s"]
    end_s = leaf["end_s"]

    # 1. Metadata file exists
    meta_path = os.path.join(TRANSCRIPTS, f"{label}-meta.json")
    if not os.path.exists(meta_path):
        errors.append(f"leaf {idx} ({label}): metadata missing: {meta_path}")
        return errors, None
    meta = load_leaf_meta(meta_path)

    # 2. EOS: observed_eos.eos_terminated must be True
    oe = meta.get("observed_eos", {})
    if oe.get("eos_terminated") is not True:
        errors.append(
            f"leaf {idx} ({label}): observed_eos.eos_terminated="
            f"{oe.get('eos_terminated')}, expected True")

    # 3. Count cross-check: model count == observed non-EOS
    cc = meta.get("count_cross_check", {})
    if cc.get("agrees") is not True:
        model_count = cc.get("model_generation_tokens")
        obs_non_eos = cc.get("observed_n_non_eos")
        errors.append(
            f"leaf {idx} ({label}): count_cross_check.agrees=False "
            f"(model={model_count}, observed_non_eos={obs_non_eos})")

    # 4. No loop
    loop_stats = meta.get("loop_stats", {})
    if loop_stats.get("loop_detected"):
        errors.append(f"leaf {idx} ({label}): loop_detected=True")
    if meta.get("rep_stop_requested"):
        errors.append(f"leaf {idx} ({label}): rep_stop_requested=True")

    # 5. Body non-empty with actual speaker tags
    txt_path = os.path.join(TRANSCRIPTS, f"{label}.md")
    if not os.path.exists(txt_path):
        errors.append(f"leaf {idx} ({label}): transcript missing: {txt_path}")
    else:
        body = extract_body(txt_path)
        if not body.strip():
            errors.append(f"leaf {idx} ({label}): body is empty")
        else:
            raw_tags = re.findall(r"<spk:\d+>", body)
            if not raw_tags:
                errors.append(
                    f"leaf {idx} ({label}): no actual <spk:N> tags in body")

    # 6. Metadata start_s/end_s must be present and match
    m_start = meta.get("start_s")
    m_end = meta.get("end_s")
    if m_start is None:
        errors.append(f"leaf {idx} ({label}): metadata missing start_s")
    elif abs(m_start - start_s) > TOL_S:
        errors.append(
            f"leaf {idx} ({label}): metadata start_s={m_start} "
            f"!= leaf start_s={start_s} (diff={m_start - start_s:.9f})")
    if m_end is None:
        errors.append(f"leaf {idx} ({label}): metadata missing end_s")
    else:
        # Check for the explicit tail-clip exception
        if label == TAIL_CLIP_AUDIT["label"]:
            # Permitted: metadata end_s = requested (5497.3),
            # leaf end_s = actual (5497.2586875).
            expected_meta_end = TAIL_CLIP_AUDIT["requested_end_s"]
            if abs(m_end - expected_meta_end) > TOL_S:
                errors.append(
                    f"leaf {idx} ({label}): metadata end_s={m_end} "
                    f"!= requested {expected_meta_end} "
                    f"(tail-clip audit mismatch)")
            # Also verify leaf end_s matches actual
            if abs(end_s - TAIL_CLIP_AUDIT["actual_end_s"]) > TOL_S:
                errors.append(
                    f"leaf {idx} ({label}): leaf end_s={end_s} "
                    f"!= actual {TAIL_CLIP_AUDIT['actual_end_s']}")
        else:
            if abs(m_end - end_s) > TOL_S:
                errors.append(
                    f"leaf {idx} ({label}): metadata end_s={m_end} "
                    f"!= leaf end_s={end_s} (diff={m_end - end_s:.9f})")

    return errors, meta


def build_leaves(manifest):
    """Flatten the coverage manifest into a sorted list of leaves.

    Uses actual_end_s for the last leaf (5497.2586875, not 5497.3).
    Reads rp from manifest key 'rp' (not 'repetition_penalty').
    """
    leaves = []
    for entry in manifest:
        if entry["coverage"] == "grid":
            # Use actual_end_s if present, else end_s
            end_s = entry.get("actual_end_s", entry["end_s"])
            leaves.append({
                "label": entry["label"],
                "start_s": entry["start_s"],
                "end_s": end_s,
                "source": "grid",
                "decode": entry.get("decode", "M4A"),
                "repetition_penalty": None,
            })
        else:
            for sub in entry["subs"]:
                leaves.append({
                    "label": sub["label"],
                    "start_s": sub["start_s"],
                    "end_s": sub["end_s"],
                    "source": "recovery",
                    "parent_interval": entry["interval"],
                    "decode": entry.get("decode", "PCM"),
                    # Manifest key is 'rp', not 'repetition_penalty'
                    "repetition_penalty": sub.get("rp"),
                })
    leaves.sort(key=lambda x: x["start_s"])
    return leaves


def validate_contiguity(leaves):
    """Check leaves are contiguous: no overlap, no gap, cover timeline.

    Uses strict tolerance (1e-6 s). The last leaf's end_s should be
    the actual M4A duration (5497.2586875), not the requested 5497.3.
    """
    errors = []
    if abs(leaves[0]["start_s"] - TIMELINE_START_S) > TOL_S:
        errors.append(
            f"first leaf starts at {leaves[0]['start_s']:.9f}s, "
            f"expected {TIMELINE_START_S}")
    if abs(leaves[-1]["end_s"] - TIMELINE_END_S) > TOL_S:
        errors.append(
            f"last leaf ends at {leaves[-1]['end_s']:.9f}s, "
            f"expected {TIMELINE_END_S:.9f}s")
    for i in range(1, len(leaves)):
        prev_end = leaves[i - 1]["end_s"]
        curr_start = leaves[i]["start_s"]
        diff = curr_start - prev_end
        if diff < -TOL_S:
            errors.append(
                f"overlap: leaf {i-1} ends {prev_end:.9f}s, "
                f"leaf {i} starts {curr_start:.9f}s ({diff:.9f}s)")
        elif diff > TOL_S:
            errors.append(
                f"gap: leaf {i-1} ends {prev_end:.9f}s, "
                f"leaf {i} starts {curr_start:.9f}s ({diff:.9f}s)")
    return errors


def namespace_check(leaves, bodies):
    """Verify no raw <spk:N> tags remain after namespacing."""
    all_bodies = "\n".join(bodies)
    raw_tags = re.findall(r"<spk:(\d+)>", all_bodies)
    if raw_tags:
        return [("global", f"{len(raw_tags)} raw <spk:N> tags remain")]
    return []


def export(manifest_path, out_path, manifest_copy_path=None):
    """Run the full export. Returns (stats_dict, errors_list)."""
    with open(manifest_path) as f:
        manifest = json.load(f)

    leaves = build_leaves(manifest)
    errors = []

    # Validate each leaf
    bodies = []
    for idx, leaf in enumerate(leaves):
        errs, meta = validate_leaf(leaf, idx)
        errors.extend(errs)
        # Read the body even if there are errors (for namespace check)
        txt_path = os.path.join(TRANSCRIPTS, f"{leaf['label']}.md")
        if os.path.exists(txt_path):
            bodies.append(extract_body(txt_path))
        else:
            bodies.append("")

    # Contiguity (strict)
    errors.extend(validate_contiguity(leaves))

    if errors:
        return None, errors

    # Namespace all tags
    namespaced_bodies = []
    for leaf, body in zip(leaves, bodies):
        namespaced_bodies.append(namespace_tags(body, leaf["label"]))

    # Namespace check
    errors.extend(namespace_check(leaves, namespaced_bodies))
    if errors:
        return None, errors

    # Compute word counts (excluding tags)
    word_counts = [count_words_no_tags(b) for b in namespaced_bodies]
    total_words = sum(word_counts)

    # Build the output
    lines = []
    lines.append(
        "# Nemotron 3.5 Transcribe 30B-A4B (MLX 4-bit) — "
        "Combined 91-min Meeting Transcript (Validated)")
    lines.append("")
    lines.append(
        "- model: nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit "
        "rev c47153ca")
    lines.append(
        "- runtime: mlx-audio @ git 92decb7, MLX 0.32.4, "
        "Device(gpu, 0) Metal")
    lines.append(
        "- input: sample-meeting.m4a "
        "(SHA-256 e27c0c35b2df259785333d2b204465432f1326f6230195529fc0c098bd689f81)")
    lines.append(f"- leaves: {len(leaves)} "
                 f"({sum(1 for l in leaves if l['source'] == 'grid')} grid, "
                 f"{sum(1 for l in leaves if l['source'] == 'recovery')} recovery)")
    lines.append(f"- total words (excluding <spk:*> tags): {total_words}")
    lines.append(
        f"- timeline: {TIMELINE_START_S}–{TIMELINE_END_S:.7f} s "
        "(no gap, no overlap; actual M4A duration = 87,956,139 samples @ 16 kHz)")
    lines.append(
        f"- tail clip: last leaf metadata end_s={TAIL_CLIP_AUDIT['requested_end_s']}s "
        f"(requested, {TAIL_CLIP_AUDIT['requested_slice_samples']} samples) vs "
        f"{TAIL_CLIP_AUDIT['actual_end_s']:.7f}s "
        f"(actual, {TAIL_CLIP_AUDIT['actual_slice_samples']} samples); "
        f"{TAIL_CLIP_AUDIT['clip_samples']} samples / "
        f"{TAIL_CLIP_AUDIT['clip_s']:.7f}s decoder clipping")
    lines.append(
        "- decode: mixed (M4A for grid leaves, PCM for recovery leaves); "
        "NOT exact-PCM coverage")
    lines.append(
        "- speaker tags: namespaced per leaf "
        "(<spk:{leaf_label}:N>); NO cross-leaf identity matching; "
        "tags are chunk-local")
    lines.append(
        "- NOTE: 4575–4612.5 s segment transcribed with "
        "repetition_penalty=1.1")
    lines.append(
        "- NOTE: this is NOT a speech-completeness proof; it is a "
        "concatenation of validated per-leaf transcriptions")
    lines.append(
        "- validation: strict tolerance 1e-6 s; all 25 leaves EOS, "
        "count agrees, no loop, body non-empty with actual tags, "
        "metadata start/end match; 0 raw <spk:N> tags")
    lines.append("")
    lines.append("---")
    lines.append("")

    for i, (leaf, body, wc) in enumerate(
            zip(leaves, namespaced_bodies, word_counts)):
        rp = leaf.get("repetition_penalty")
        rp_str = f", rp={rp}" if rp else ""
        lines.append(
            f"## [{leaf['start_s']:.3f}–{leaf['end_s']:.7f} s] "
            f"({i+1}/{len(leaves)}, {leaf['source']}, "
            f"{leaf['decode']}{rp_str}, {wc} words)")
        lines.append("")
        lines.append(body)
        lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))

    # Copy the coverage manifest (stats-only) to transcripts/
    if manifest_copy_path:
        with open(manifest_copy_path, "w") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)

    stats = {
        "n_leaves": len(leaves),
        "n_grid": sum(1 for l in leaves if l["source"] == "grid"),
        "n_recovery": sum(1 for l in leaves if l["source"] == "recovery"),
        "total_words_no_tags": total_words,
        "timeline_start_s": TIMELINE_START_S,
        "timeline_end_s": TIMELINE_END_S,
        "tolerance_s": TOL_S,
        "out_path": out_path,
    }
    return stats, []


def main():
    manifest_path = os.path.join(HERE, "coverage-manifest.json")
    out_path = os.path.join(
        TRANSCRIPTS, "test-ot-mlx4-meeting-combined-validated-91m.md")
    manifest_copy = os.path.join(
        TRANSCRIPTS, "test-ot-mlx4-meeting-coverage-manifest.json")

    stats, errors = export(manifest_path, out_path, manifest_copy)
    if errors:
        print("VALIDATION FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
