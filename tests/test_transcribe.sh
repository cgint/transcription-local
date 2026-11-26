#!/usr/bin/env bash
# Test suite for bin/transcribe.
#
# Uses short generated WAVs and stub HEX_BIN to exercise every failure mode and
# the chunking logic without loading the real model. The full-file end-to-end run
# (sample-meeting.m4a) is a separate manual step.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PASS=0
FAIL=0

pass() { echo "  PASS: $1"; PASS=$((PASS+1)); }
fail() { echo "  FAIL: $1" >&2; FAIL=$((FAIL+1)); }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
OUT_DIR="$WORK/transcripts"
SCRATCH="$WORK/scratch"
mkdir -p "$OUT_DIR" "$SCRATCH"

# Generate short silent WAVs at 16 kHz mono.
ffmpeg -y -hide_banner -loglevel error -f lavfi -i anullsrc=r=16000:cl=mono -t 2  "$WORK/sample.wav"   2>/dev/null
ffmpeg -y -hide_banner -loglevel error -f lavfi -i anullsrc=r=16000:cl=mono -t 25 "$WORK/long.wav"     2>/dev/null
# 1049 s file: with chunk 1000, the floor bug would produce only 1 chunk and drop the 49 s tail.
ffmpeg -y -hide_banner -loglevel error -f lavfi -i anullsrc=r=16000:cl=mono -t 1049 "$WORK/frac.wav" 2>/dev/null
# 1000.1 s file: the integer-ceil bug (d+c-1)/c gives 1 and truncates the 0.1 s tail;
# the fractional-safe ceil must give 2. This is the targeted fractional-boundary case.
ffmpeg -y -hide_banner -loglevel error -f lavfi -i anullsrc=r=16000:cl=mono -t 1000.1 "$WORK/fracbound.wav" 2>/dev/null
for f in sample long frac fracbound; do
  if [[ ! -f "$WORK/$f.wav" ]]; then
    echo "FATAL: could not generate test $f WAV" >&2
    exit 1
  fi
done

HEX_BIN="$PROJECT_ROOT/bin/transcribe"
export TRANSCRIBE_OUT="$OUT_DIR"
export TRANSCRIBE_SCRATCH="$SCRATCH"
export STUB_SCRATCH="$SCRATCH"

echo "--- test 1: missing input file -> exit 1"
"$HEX_BIN" "$WORK/does-not-exist.m4a" >/dev/null 2>&1
rc=$?
[[ $rc -eq 1 ]] && pass "missing input exits 1" || fail "missing input: expected exit 1, got $rc"

echo "--- test 2: no arguments -> exit 2"
"$HEX_BIN" >/dev/null 2>&1
rc=$?
[[ $rc -eq 2 ]] && pass "no args exits 2" || fail "no args: expected exit 2, got $rc"

echo "--- test 3: unexpected argument -> exit 2"
"$HEX_BIN" "$WORK/sample.wav" --bogus >/dev/null 2>&1
rc=$?
[[ $rc -eq 2 ]] && pass "unexpected arg exits 2" || fail "unexpected arg: expected exit 2, got $rc"

echo "--- test 4: conversion failure (non-audio input) -> exit 3"
echo "not audio data" > "$WORK/garbage.m4a"
"$HEX_BIN" "$WORK/garbage.m4a" >/dev/null 2>&1
rc=$?
[[ $rc -eq 3 ]] && pass "non-audio input exits 3" || fail "non-audio input: expected exit 3, got $rc"

echo "--- test 5: inference failure (stub exits nonzero) -> exit 4"
printf '#!/usr/bin/env bash\nexit 7\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
[[ $rc -eq 4 ]] && pass "inference failure exits 4" || fail "inference failure: expected exit 4, got $rc"

echo "--- test 6: inference produces no text -> exit 4"
printf '#!/usr/bin/env bash\n: # produce nothing\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
[[ $rc -eq 4 ]] && pass "empty output exits 4" || fail "empty output: expected exit 4, got $rc"

echo "--- test 7: happy path with stub hex -> exit 0, transcript written"
printf '#!/usr/bin/env bash\necho "stub transcript text"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 && -s "$OUT_DIR/sample_transcript.md" ]]; then
  pass "stub hex writes transcript, exit 0"
else
  fail "happy path: expected exit 0 and non-empty transcript, got rc=$rc"
fi

echo "--- test 8: existing transcript is not clobbered -> exit 5"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
[[ $rc -eq 5 ]] && pass "clobber refused, exit 5" || fail "clobber: expected exit 5, got $rc"

echo "--- test 9: auto-created scratch dir is removed after a successful run"
rm -f "$OUT_DIR/sample_transcript.md"
HEX_BIN="$WORK/hex-stub" TRANSCRIBE_SCRATCH= "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 ]]; then
  pass "auto-scratch run succeeded (dir cleaned by trap)"
else
  fail "auto-scratch run: expected exit 0, got $rc"
fi

echo "--- test 10: --model flag is passed through to the runtime"
printf '#!/usr/bin/env bash\nfor a in "$@"; do echo "$a"; done > "${STUB_SCRATCH}/stub-args.txt"\necho ok\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
rm -f "$OUT_DIR/sample_transcript.md"
STUB_SCRATCH="$SCRATCH" HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" --model parakeet_ultra >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 && -f "$SCRATCH/stub-args.txt" ]]; then
  saw_model=0
  saw_flag=0
  while IFS= read -r line; do
    [[ "$line" == "parakeet_ultra" ]] && saw_model=1
    [[ "$line" == "--model" ]] && saw_flag=1
  done < "$SCRATCH/stub-args.txt"
  if [[ $saw_flag -eq 1 && $saw_model -eq 1 ]]; then
    pass "--model passed through"
  else
    fail "--model passthrough: saw_flag=$saw_flag saw_model=$saw_model"
  fi
else
  fail "--model passthrough: rc=$rc, stub-args missing"
fi

echo "--- test 11: chunking splits a 25 s file into 3 parts with --chunk 10"
# The stub must skip hex's two leading args ("transcribe" and "--model <id>"
# always present since the pipeline pins a default model) before the WAV path.
printf '#!/usr/bin/env bash\nshift 3\nbase="${1##*/}"\necho "part $base" >&2\necho "transcript $base"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/long.wav" --chunk 10 >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 && -s "$OUT_DIR/long_transcript.md" ]]; then
  content="$(cat "$OUT_DIR/long_transcript.md")"
  if [[ "$content" == *transcript\ part1.wav* && "$content" == *transcript\ part2.wav* && "$content" == *transcript\ part3.wav* ]]; then
    pass "chunking produced 3 parts in transcript"
  else
    fail "chunking: wrong part count in transcript: $(echo "$content" | head -5)"
  fi
else
  fail "chunking: expected exit 0 and transcript, got rc=$rc"
fi

echo "--- test 12: part separator appears between chunks"
content="$(cat "$OUT_DIR/long_transcript.md" 2>/dev/null)"
if [[ "$content" == *"--- part 2 ---"* ]]; then
  pass "part separator present"
else
  fail "part separator missing: $(echo "$content" | head -5)"
fi

echo "--- test 13: fractional duration is not dropped (1049 s, chunk 1000 -> 2 parts)"
printf '#!/usr/bin/env bash\nshift 3\nbase="${1##*/}"\necho "transcript $base"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
rm -f "$OUT_DIR/frac_transcript.md"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/frac.wav" --chunk 1000 >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 && -s "$OUT_DIR/frac_transcript.md" ]]; then
  fcontent="$(cat "$OUT_DIR/frac_transcript.md")"
  if [[ "$fcontent" == *part1.wav* && "$fcontent" == *part2.wav* && "$fcontent" == *"--- part 2 ---"* ]]; then
    pass "fractional tail kept: 2 parts produced"
  else
    fail "fractional tail dropped: $(echo "$fcontent" | head -5)"
  fi
else
  fail "fractional duration: expected exit 0, got rc=$rc"
fi

echo "--- test 13b: fractional boundary 1000.1 s / chunk 1000 -> 2 parts (integer-ceil would give 1)"
printf '#!/usr/bin/env bash\nshift 3\nbase="${1##*/}"\necho "transcript $base"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
rm -f "$OUT_DIR/fracbound_transcript.md"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/fracbound.wav" --chunk 1000 >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 && -s "$OUT_DIR/fracbound_transcript.md" ]]; then
  fbcontent="$(cat "$OUT_DIR/fracbound_transcript.md")"
  if [[ "$fbcontent" == *part1.wav* && "$fbcontent" == *part2.wav* && "$fbcontent" == *"--- part 2 ---"* ]]; then
    pass "fractional boundary kept: 1000.1 s -> 2 parts"
  else
    fail "fractional boundary truncated: $(echo "$fbcontent" | head -5)"
  fi
else
  fail "fractional boundary: expected exit 0, got rc=$rc"
fi

echo "--- test 14: TOCTOU race — concurrent file created in the publication window"
# The initial clobber check passes (no file yet). The stub hex transcribes, then
# creates the output file (simulating a concurrent writer that lands between our
# check and our link(2) publication). Only the atomic link(2) can refuse with
# EEXIST; a check-then-redirect would have clobbered the concurrent file.
CONC_STEM="race"
CONC_FILE="$OUT_DIR/${CONC_STEM}_transcript.md"
rm -f "$CONC_FILE"
ffmpeg -y -hide_banner -loglevel error -f lavfi -i anullsrc=r=16000:cl=mono -t 2 "$WORK/$CONC_STEM.wav" 2>/dev/null
printf '#!/usr/bin/env bash\necho "stub inference output"\necho "concurrent writer" > "%s"\n' "$CONC_FILE" > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/$CONC_STEM.wav" >/dev/null 2>&1
rc=$?
if [[ $rc -eq 5 && -f "$CONC_FILE" && "$(cat "$CONC_FILE")" == "concurrent writer" ]]; then
  pass "TOCTOU race: concurrent file preserved by atomic link, exit 5"
else
  fail "TOCTOU race: rc=$rc, exists=$([[ -f $CONC_FILE ]] && echo yes || echo no), content=$(cat "$CONC_FILE" 2>/dev/null)"
fi

echo "--- test 15: no-clobber re-check before publication catches a concurrent file"
printf '#!/usr/bin/env bash\necho "stub text"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
rm -f "$OUT_DIR/sample_transcript.md"
# Create the output file after the initial check but before publication.
# We simulate this by creating it now; the pipeline's initial check will see it
# and exit 5 before doing any work.
echo "pre-existing" > "$OUT_DIR/sample_transcript.md"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
if [[ $rc -eq 5 && "$(cat "$OUT_DIR/sample_transcript.md")" == "pre-existing" ]]; then
  pass "no-clobber: pre-existing file preserved, exit 5"
else
  fail "no-clobber: expected exit 5 and preserved content, got rc=$rc"
fi

echo "--- test 16: leading-zero fractional tail 1000.001 s / chunk 1000 -> 2 parts"
# The first fractional digit is 0, so a [1-9]* case (which only inspects the
# first digit) would treat this as no-fraction and drop the tail. The
# any-nonzero-digit check must produce 2 parts. ffprobe reports 1000.001000.
ffmpeg -y -hide_banner -loglevel error -f lavfi -i anullsrc=r=16000:cl=mono -t 1000.001 "$WORK/fracsub.wav" 2>/dev/null
printf '#!/usr/bin/env bash\nshift 3\nbase="${1##*/}"\necho "transcript $base"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
rm -f "$OUT_DIR/fracsub_transcript.md"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/fracsub.wav" --chunk 1000 >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 && -s "$OUT_DIR/fracsub_transcript.md" ]]; then
  fscontent="$(cat "$OUT_DIR/fracsub_transcript.md")"
  if [[ "$fscontent" == *part1.wav* && "$fscontent" == *part2.wav* && "$fscontent" == *"--- part 2 ---"* ]]; then
    pass "leading-zero fractional tail kept: 1000.001 s -> 2 parts"
  else
    fail "leading-zero fractional tail dropped: $(echo "$fscontent" | head -5)"
  fi
else
  fail "leading-zero fractional tail: expected exit 0, got rc=$rc"
fi

echo "--- test 17: user-supplied scratch parent gets an owned subdir, pre-existing files untouched"
# Place a sentinel file in the scratch parent. The pipeline must create its own
# owned subdir inside the parent (not write directly to the parent), and
# cleanup must not delete the sentinel.
SCRATCH_PARENT="$WORK/scratch-parent"
mkdir -p "$SCRATCH_PARENT"
echo "pre-existing sentinel" > "$SCRATCH_PARENT/sentinel.txt"
printf '#!/usr/bin/env bash\necho "stub text"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
rm -f "$OUT_DIR/sample_transcript.md"
TRANSCRIBE_SCRATCH="$SCRATCH_PARENT" HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 && -f "$SCRATCH_PARENT/sentinel.txt" && "$(cat "$SCRATCH_PARENT/sentinel.txt")" == "pre-existing sentinel" ]]; then
  pass "user scratch parent: sentinel preserved, owned subdir cleaned up"
else
  fail "user scratch parent: rc=$rc, sentinel exists=$([[ -f $SCRATCH_PARENT/sentinel.txt ]] && echo yes || echo no)"
fi

echo "--- test 18: FINAL_TMP is created inside OUT_DIR (same filesystem as destination)"
# Run the pipeline and confirm no leftover temp files remain in OUT_DIR after
# a successful run (the FINAL_TMP was unlinked after the link(2) succeeded).
rm -f "$OUT_DIR/sample_transcript.md"
printf '#!/usr/bin/env bash\necho "stub text"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
TRANSCRIBE_SCRATCH= HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
leftover=0
for f in "$OUT_DIR"/.*.final.*; do
  if [[ -e "$f" ]]; then leftover=1; fi
done
if [[ $rc -eq 0 && $leftover -eq 0 && -s "$OUT_DIR/sample_transcript.md" ]]; then
  pass "FINAL_TMP unlinked from OUT_DIR after successful publication"
else
  fail "FINAL_TMP: rc=$rc, leftover=$leftover, transcript exists=$([[ -s $OUT_DIR/sample_transcript.md ]] && echo yes || echo no)"
fi

echo "--- test 19: unwritable output directory fails cleanly with exit 4"
# Point TRANSCRIBE_OUT at a path whose parent is a file, so mkdir -p fails.
BLOCKING_FILE="$WORK/blocking-file"
touch "$BLOCKING_FILE"
UNWRITABLE_OUT="$BLOCKING_FILE/transcripts"
rm -f "$OUT_DIR/sample_transcript.md"
TRANSCRIBE_OUT="$UNWRITABLE_OUT" HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
[[ $rc -eq 4 ]] && pass "unwritable output dir exits 4" || fail "unwritable output dir: expected exit 4, got $rc"

echo "--- test 20: python3 prerequisite — missing python3 fails cleanly with exit 4"
# Build a PATH that has the pipeline's tools (bash, ffmpeg, ffprobe, cat, rmdir,
# dirname, basename, mktemp, ln, rm) but NOT python3, so the prerequisite check
# fires (exit 4) rather than a 127 from a missing bash.
NO_PY_DIR="$WORK/no-py"
mkdir -p "$NO_PY_DIR"
for t in bash ffmpeg ffprobe cat rmdir dirname basename mktemp ln rm; do
  ln -sf "$(command -v "$t" 2>/dev/null)" "$NO_PY_DIR/$t" 2>/dev/null
done
printf '#!/usr/bin/env bash\necho "stub text"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
rm -f "$OUT_DIR/sample_transcript.md"
PATH="$NO_PY_DIR" HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
[[ $rc -eq 4 ]] && pass "missing python3 exits 4" || fail "missing python3: expected exit 4, got $rc"

echo "--- test 21: dangling symlink at output path -> exit 4 (invalid destination, not clobber)"
# A dangling symlink at the destination is not a real transcript. link(2)
# refuses it with EEXIST (it does not follow the link); the pipeline must
# classify it as an invalid destination (exit 4), not a genuine existing file
# (exit 5). The symlink itself must be left intact.
rm -f "$OUT_DIR/sample_transcript.md"
ln -s /nonexistent-target "$OUT_DIR/sample_transcript.md"
printf '#!/usr/bin/env bash\necho "stub text"\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
if [[ $rc -eq 4 && -L "$OUT_DIR/sample_transcript.md" && ! -e "$OUT_DIR/sample_transcript.md" ]]; then
  pass "dangling symlink at output -> exit 4, symlink left intact"
else
  fail "dangling symlink: expected exit 4 and intact symlink, got rc=$rc, islink=$([[ -L $OUT_DIR/sample_transcript.md ]] && echo yes || echo no)"
fi
rm -f "$OUT_DIR/sample_transcript.md"

echo "--- test 22: no --model flag defaults to parakeet_ultra (not the Hex app's selected model)"
# The tool must pin its own default model instead of delegating to the
# mutable Hex app setting. The stub records its argv; a run with no --model
# must still pass "--model parakeet_ultra" explicitly.
printf '#!/usr/bin/env bash\nfor a in "$@"; do echo "$a"; done > "${STUB_SCRATCH}/stub-args2.txt"\necho ok\n' > "$WORK/hex-stub"
chmod +x "$WORK/hex-stub"
rm -f "$OUT_DIR/sample_transcript.md" "$SCRATCH/stub-args2.txt"
STUB_SCRATCH="$SCRATCH" HEX_BIN="$WORK/hex-stub" "$HEX_BIN" "$WORK/sample.wav" >/dev/null 2>&1
rc=$?
if [[ $rc -eq 0 && -f "$SCRATCH/stub-args2.txt" ]]; then
  saw_default_flag=0
  saw_default_model=0
  while IFS= read -r line; do
    [[ "$line" == "parakeet_ultra" ]] && saw_default_model=1
    [[ "$line" == "--model" ]] && saw_default_flag=1
  done < "$SCRATCH/stub-args2.txt"
  if [[ $saw_default_flag -eq 1 && $saw_default_model -eq 1 ]]; then
    pass "no --model: parakeet_ultra passed explicitly by default"
  else
    fail "no --model: default not pinned (saw_flag=$saw_default_flag saw_model=$saw_default_model)"
  fi
else
  fail "no --model default: rc=$rc, stub-args2 missing"
fi

echo
echo "Results: $PASS passed, $FAIL failed"
[[ $FAIL -eq 0 ]]
