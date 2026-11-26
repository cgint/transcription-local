"""Private listening sheet for C-nemo (global labels, exact times from Parakeet v3)."""
import collections, json, pathlib, random, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "spkref"))
import combine as c, expc, run_b1 as r1, speaker_score as ss  # noqa: E402
T = r1.ROOT / "transcripts"
surface = c.surface_tokens(r1.P_PATH.read_text(encoding="utf-8"))
p_tok = [t for _, ts in surface for t in ts]
v3 = ss.words_from_tokens(json.load(open(T / "test-ot-combine-spkref-parakeetv3-tokens.json"))["tokens"])
times, _ = expc.transfer_times(v3, p_tok)
nemo, _ = expc.speakers(times, json.load(open(T / "test-ot-combine-expC-nemodiar.json"))["segments"])
sher, _ = expc.speakers(times, json.load(open(T / "test-ot-combine-spkref-sherpa-n3.json"))["segments"])
names = {s: f"S{n + 1}" for n, (s, _) in enumerate(collections.Counter(nemo).most_common())}
lab = [names[x] for x in nemo]
mm = lambda t: f"{int(t // 60):02d}:{int(t % 60):02d}"
runs, s = [], 0
for i in range(1, len(lab) + 1):
    if i == len(lab) or lab[i] != lab[s]: runs.append((s, i)); s = i
rnd = random.Random(20261116)
chg = [k for k in range(1, len(runs)) if runs[k][1] - runs[k][0] >= 8 and runs[k - 1][1] - runs[k - 1][0] >= 8]
clips = []
L = ["# Speaker spot-check C (private) — 2026-11-16", "",
     "Times are from word timestamps (±2 s). Labels S1–S3 are global for the whole meeting.", "",
     "## A — who is who (listen ~10 s each)", ""]
for spk in ["S1", "S2", "S3"]:
    r = max((x for x in runs if lab[x[0]] == spk), key=lambda x: x[1] - x[0])
    clips.append((f"{len(clips) + 1:02d}-who-is-{spk}", times[r[0]][0], min(times[r[1] - 1][1], times[r[0]][0] + 10)))
    L += [f"- **{spk}** at {mm(times[r[0]][0])} (clip {clips[-1][0]}): “{' '.join(p_tok[r[0]:r[0] + 10])}…” → name: ____"]
L += ["", "## B — speaker changes (8 random)", ""]
for n, k in enumerate(sorted(rnd.sample(chg, 8)), 1):
    (a0, a1), (b0, b1) = runs[k - 1], runs[k]
    t = times[b0][0]
    clips.append((f"{len(clips) + 1:02d}-change-{lab[a0]}-to-{lab[b0]}", max(0, t - 5), t + 5))
    L += [f"{n}. {mm(times[b0][0])} — {lab[a0]} → {lab[b0]} (clip {clips[-1][0]}, change at ~5 s)", f"   - before: …{' '.join(p_tok[max(a0, a1 - 10):a1])}",
          f"   - after: {' '.join(p_tok[b0:b0 + 10])}…", "   - correct? Y/N", ""]
# where sherpa disagrees with nemo (under global mapping) — longest stretches
m = ss.best_mapping(list(zip(sher, nemo)))
dis, s = [], None
for i in range(len(lab) + 1):
    bad = i < len(lab) and m.get(sher[i]) != nemo[i]
    if bad and s is None: s = i
    if not bad and s is not None: dis.append((s, i)); s = None
L += ["## C — the two diarizers disagree here (4 longest)", ""]
for n, (a, b) in enumerate(sorted(sorted(dis, key=lambda x: x[0] - x[1])[:4]), 9):
    clips.append((f"{len(clips) + 1:02d}-disagree-nemotron-says-{lab[a]}", times[a][0], min(times[b - 1][1], times[a][0] + 15)))
    L += [f"{n}. {mm(times[a][0])}–{mm(times[b - 1][1])} (clip {clips[-1][0]}): Nemotron says {lab[a]}; “{' '.join(p_tok[a:a + 10])}…”", "   - Nemotron right? Y/N", ""]
out = T / "test-ot-combine-spotcheck-c.md"
out.write_text("\n".join(L), encoding="utf-8")
import subprocess
CD = T / "test-ot-spotcheck-c-clips"; CD.mkdir(exist_ok=True)
for name, t0, t1 in clips:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t0:.2f}", "-t", f"{max(1.0, t1 - t0):.2f}",
                    "-i", str(T / "mlx4-slices/full-16k.wav"), "-c:a", "aac", "-b:a", "64k", str(CD / f"{name}.m4a")], check=True)
(CD / "clips.json").write_text(json.dumps({"clips": clips, "names": {str(k): v for k, v in names.items()}}))
print("clips", len(clips), "->", CD.relative_to(r1.ROOT))
print("written", out.relative_to(r1.ROOT), "items", 3 + 8 + 4)
