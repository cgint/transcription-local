# Voice priming (2026-11-18)

Feed short stored clips of known people (each with a name) into the streaming Nemotron-3-Diarization **before** the live audio.
Slots are assigned in arrival order, so clip k gets slot k and keeps that person. Rules, results and the recommendation for a
`--prime name=clip.wav` server option: `docs/live-lanes.md` → "Voice priming".

**Privacy:** voice clips are biometric data. Keep them local, only with the person's consent. Clips and outputs live in
`transcripts/test-ot-priming/` (gitignored via `test-ot-*`); never commit audio, transcripts, names or per-word outputs.

- `priming_core.py` — pure logic: `prime(diar, [(name, wav)], gap_s, trail_s)` → `PrimeResult(state, track, slot_to_name, offset_s, ...)`,
  `stream(...)`, clip selection from reference segments, scoring (fixed / best mapping, per speaker, per block), gate replay.
  Imports `live_core` from `../live-20261116`.
- `test_priming_core.py` — 21 tests with a stub diarizer (scripted probabilities): map derivation, collision, clip without active frames, offset, never `final=True`.
- `run_priming.py` — experiments; `report.py` — tables.

```sh
# from the repo root; env = the live prototype's pinned uv project (no pip, no global installs)
uv run --project experiments/live-20261116 --group dev python -m pytest experiments/priming-20261118 -q -p no:cacheprovider

cd experiments/priming-20261118
P="uv run --project ../live-20261116 python run_priming.py"
$P smoke                      # API shapes with noise only
$P clips                      # enrollment clips from the offline segments (needs the private meeting files under transcripts/)
$P a                          # (a) slot assignment: 6 orders x gaps (priming only)
$P t1 X1 S1,S2,S3 1           # (b)-(d): excerpt X1|X2|L, clip order or 'none' (baseline), gap s [, clip seconds]
$P t2 175114 0 user           # Test 2: saved session, start s, prime clip ('user' | 'none' | 'user170614')
$P report                     # tables
```

Needs the private inputs named in `run_priming.py` (meeting WAV, offline segments, Parakeet v3 tokens, `transcripts/live-sessions/`).
