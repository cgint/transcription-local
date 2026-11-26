"""Word-level live labels from streaming probs + agreement with offline (human-checked) labels. Stats only."""
import collections, json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "spkref"))
import combine as c, expc, run_b1 as r1, speaker_score as ss  # noqa: E402
T = r1.ROOT / "transcripts"


def words_with_times():
    surface = c.surface_tokens(r1.P_PATH.read_text(encoding="utf-8"))
    p_tok = [t for _, ts in surface for t in ts]
    v3 = ss.words_from_tokens(json.load(open(T / "test-ot-combine-spkref-parakeetv3-tokens.json"))["tokens"])
    times, _ = expc.transfer_times(v3, p_tok)
    return surface, p_tok, times


def live_word_labels(live, times):
    """Per word: majority live speaker over its frames (prob > 0.5) and the audio time it became known."""
    P = np.array(live["probs"]); E = np.array(live["emitted_at"]); fs = live["frame_s"]
    out = []
    for s, e in times:
        a, b = int(s / fs), max(int(s / fs) + 1, int(np.ceil(e / fs)))
        seg = P[a:b]
        if not len(seg):
            out.append((None, e)); continue
        best = seg.argmax(1)[seg.max(1) > 0.5]
        lab = collections.Counter(best.tolist()).most_common(1)[0][0] if len(best) else None
        out.append((lab, float(E[min(b, len(E)) - 1])))
    return out


if __name__ == "__main__":
    surface, p_tok, times = words_with_times()
    off, _ = expc.speakers(times, json.load(open(T / "test-ot-combine-expC-nemodiar.json"))["segments"])
    res = {}
    for preset in ("low", "ultra_low"):
        f = T / f"test-ot-combine-expC-live-{preset}.json"
        if not f.exists():
            continue
        live = json.load(open(f))
        wl = live_word_labels(live, times)
        labs = [l for l, _ in wl]
        known = [i for i, l in enumerate(labs) if l is not None]
        m = ss.best_mapping([(labs[i], off[i]) for i in known])
        agree = sum(1 for i in known if m.get(labs[i]) == off[i]) / len(p_tok)
        delay = np.array([t - times[i][1] for i, (_, t) in enumerate(wl)])
        # does the live mapping stay stable over the meeting? agreement per 10-min block
        blocks = collections.defaultdict(lambda: [0, 0])
        for i in known:
            blk = int(times[i][0] // 600); blocks[blk][1] += 1; blocks[blk][0] += m.get(labs[i]) == off[i]
        P = np.array(live["probs"])
        lat = np.array(live["emitted_at"]) - (np.arange(len(P)) + 1) * live["frame_s"]
        res[preset] = {"word_agreement_with_offline": round(agree, 4), "words_unlabelled_live": len(p_tok) - len(known),
                       "label_delay_after_word_end_s": {"median": round(float(np.median(delay)), 2), "p95": round(float(np.percentile(delay, 95)), 2)},
                       "frame_latency_s": {"median": round(float(np.median(lat)), 2), "p95": round(float(np.percentile(lat, 95)), 2)},
                       "compute_s": live["compute_s"], "rtf": round(live["compute_s"] / live["audio_s"], 3),
                       "mapping_live_to_offline": {str(k): v for k, v in m.items()},
                       "agreement_per_10min": [round(b[0] / b[1], 3) for _, b in sorted(blocks.items())]}
    (HERE / "results-live.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
