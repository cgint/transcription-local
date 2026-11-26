"""Chunk-seam placement helpers (model-free).

The model output is UNTIMED (no word timestamps), so chunk seams can never
be aligned to a silence boundary with the transcript; this module therefore
never invents timing. It only does two honest things:

- measure how much signal energy surrounds a seam in the (timed) PCM and
  classify the seam as `silence_nearby` (a usable local minimum exists
  nearby), `mid-energy` (cut lands on active speech — word-boundary
  uncertainty at the join), or `unmeasurable` (metrics unavailable);
- recommend the nearest quieter cut point within a window so that
  *straightforward* seams can be nudged to a local minimum, keeping the
  tiling exact (a nudge moves a seam, never a span).

Everything here operates on PCM16 sample arrays; no audio is written.
"""


def rms(s16_samples, a, b):
    """Root-mean-square over samples [a, b) of a PCM16 sequence. 0 if empty."""
    n = b - a
    if n <= 0:
        return 0.0
    s = sum(x * x for x in s16_samples[a:b])
    return (s / n) ** 0.5


def window_rms(s16_samples, center, win_s, rate):
    """RMS over the symmetric window around `center` (samples), clipped to bounds."""
    half = int(win_s * rate) // 2
    a, b = center - half, center + half
    return rms(s16_samples, max(0, a), min(len(s16_samples), b))


def classify_seam(s16_samples, rate, seam_s,
                  win_s=5.0, quiet_below=50.0,
                  quiet_window_s=60.0, quiet_radius_s=5.0):
    """Classify a seam. Returns dict with measured facts (no invented timing).

    - energy_rms: measured RMS at the seam
    - quiet_point_s / quiet_rms: best local minimum within quiet_window_s
      (or None if no point qualifies / no audio)
    - classification: 'silence_nearby' | 'mid-energy' | 'unmeasurable'
    """
    if not s16_samples:
        return {"energy_rms": None, "quiet_point_s": None, "quiet_rms": None,
                "classification": "unmeasurable",
                "note": "no audio data available"}
    center = min(len(s16_samples), max(0, int(seam_s * rate)))
    energy = window_rms(s16_samples, center, win_s, rate)
    lo = max(0, int((seam_s - quiet_window_s) * rate))
    hi = min(len(s16_samples), int((seam_s + quiet_window_s) * rate))
    step = max(1, int(0.25 * rate))  # scan at 4 Hz
    best, best_v = None, None
    t = lo
    while t < hi:
        v = window_rms(s16_samples, t, win_s, rate)
        if best_v is None or v < best_v:
            best, best_v = t / rate, v
        t += step
    if energy < quiet_below:
        # the seam itself sits in a quiet zone — the cut is already near
        # silence (the local-minimum scan is secondary information)
        cls = "silence_nearby"
        note = (f"seam at {seam_s:.1f}s measured rms {energy:.1f} "
                f"< {quiet_below:.0f}; nearby minimum at {best}s "
                f"(rms {best_v})" if best_v is not None else
                f"seam at {seam_s:.1f}s measured rms {energy:.1f} "
                f"< {quiet_below:.0f}")
    elif best_v is not None and best_v < quiet_below \
            and abs(best - seam_s) <= quiet_radius_s:
        cls = "silence_nearby"
        note = (f"quiet point at {best:.1f}s (seam at {seam_s:.1f}s), "
                f"rms {best_v:.1f} < {quiet_below:.0f}")
    elif best_v is not None and energy >= best_v * 1.5:
        cls = "mid-energy"
        note = ("seam energy materially above the nearby minimum — cut "
                "likely lands mid-speech; treat the join as word-uncertain")
    else:
        cls = "silence_nearby" if best_v is not None and best_v < quiet_below \
            else "mid-energy"
        note = "see measured rms values"
    return {"energy_rms": round(energy, 2),
            "quiet_point_s": None if best is None else round(best, 3),
            "quiet_rms": None if best_v is None else round(best_v, 2),
            "classification": cls,
            "note": note}


def nudge_to_quiet(seam_s, quiet_point_s, max_nudge_s=10.0):
    """Return the seam time nudged to the quiet point if within max_nudge_s."""
    if quiet_point_s is None:
        return seam_s
    if abs(quiet_point_s - seam_s) > max_nudge_s:
        return seam_s
    return round(quiet_point_s, 3)
