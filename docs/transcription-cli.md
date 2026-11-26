# transcription-local — local file speech-to-text

A durable local alternative to the reference Gemini-based CLI
(`~/.local/bin/audio_transcription.py`). Transcribes an audio file on this Mac
using the Hex runtime with the Parakeet Ultra Q8 model (Metal backend). No
diarization, no summary — those are separate, later goals.

## Prerequisite: Hex lab flag

The `hex transcribe` command is gated behind the Labs › Transcribe files flag.
It was turned on with:

```
/Applications/Hex.app/Contents/MacOS/hex labs on transcribe-files
```

This persisted to `~/Library/Application Support/hex/settings.json`
(`labs.transcribe_files: true`). Do not revert it; the pipeline depends on it.

## How it works

`bin/transcribe <audio-file> [--model <id>] [--chunk <seconds>]`

1. Reads the input duration with `ffprobe`.
2. Computes the chunk count with a fractional-safe ceiling: the integer part
   is divided by the chunk length, and an extra final (partial) chunk is added
   if the integer remainder is nonzero **or** any fractional digit is nonzero
   (the fractional string is compared against `000000`, not just its first
   digit). This is not the integer ceiling `(d+c-1)/c`, which truncates a
   fractional remainder (1000.1 s / 1000 → 1), and it is not a `[1-9]*` case
   that only inspects the first fractional digit (1000.001 s / 1000 would
   wrongly give 1). The Hex runtime caps its WAV input at 64 MiB **and** at
   1048 s of audio; the default chunk of 1000 s keeps each 16 kHz mono WAV
   safely under both.
3. Creates an owned scratch subdirectory (always `mktemp -d`, either under
   the `TRANSCRIBE_SCRATCH` parent or in the system temp). All intermediate
   WAVs and stderr logs are written inside this owned dir, so `ffmpeg -y`
   never overwrites a pre-existing file and cleanup never deletes another
   process's work. Pre-existing files in a user-supplied scratch parent are
   untouched.
4. Converts each part to 16 kHz mono WAV with `ffmpeg`.
5. Runs `hex transcribe --model parakeet_ultra` on each WAV (Parakeet Ultra
   Q8, Metal). The pipeline pins `parakeet_ultra` explicitly rather than
   omitting `--model`, because `hex transcribe`'s own `--model` default is "the
   selected model" — a mutable Hex app-level setting — which would silently
   change the model in use if the app's selection changed. `--model <id>`
   overrides this default.
6. Assembles the transcript in a unique temp file created inside `OUT_DIR`
   (guaranteeing the same filesystem as the destination, which `link(2)`
   requires), then publishes it with `link(2)` (via a small `python3 -c`
   helper). `link(2)` is atomic: if the destination already exists (created
   by a concurrent writer in the TOCTOU window between the initial check and
   the link) it fails with `EEXIST` and the existing file is preserved. A
   **dangling symlink** at the destination is also refused by `link(2)` with
   `EEXIST` — `link(2)` does not follow the link — and is classified as an
   invalid destination (exit 4), not a genuine existing file (exit 5). The
   assembled temp file is unlinked afterwards (the hard link keeps the
   destination alive).

The publication helper requires **python3** (`os.link`). Its absence is
checked up front and fails cleanly with exit 4.
7. Concatenates the parts with `--- part N ---` separators (mirroring the
   reference tool's output convention) into the assembled temp file.

An existing transcript is never clobbered (exit 5). On a failed inference the
pipeline exits 4 without deleting any file — the output is only created at
publication time, after every part succeeds, so a failure leaves no partial
or deleted output behind.

## Cleanup

The pipeline always creates a unique owned scratch subdirectory via
`mktemp -d`. If `TRANSCRIBE_SCRATCH` is supplied it is used as the parent and
the owned dir is created inside it; otherwise the owned dir is a fresh
`mktemp -d` in the system temp. All intermediate WAVs, stderr logs, and txt
outputs are written inside the owned dir, so `ffmpeg -y` never overwrites a
pre-existing file and cleanup never deletes another process's work. On exit
the `cleanup` trap removes the owned dir's contents (`rm -f "$scratch"/*`)
and then `rmdir`s the dir itself — never `rm -rf`. Pre-existing files in a
user-supplied scratch parent are untouched.

The assembled transcript is written to a unique temp file created inside
`OUT_DIR` via `mktemp`, guaranteeing the same filesystem as the destination
(which `link(2)` requires). The temp file is unlinked after the `link(2)`
succeeds. If `OUT_DIR` is on a different filesystem from the system temp,
this avoids the `EXDEV` error that would occur with a cross-filesystem link.

`mkdir -p` failures (output dir or scratch parent), `mktemp` failures
(owned scratch dir or assembly temp file), and assembly redirect failures all
exit 4 with a distinct error message, rather than silently proceeding.

## Exit codes

| Code | Meaning |
|------|---------|
| 0    | Transcript written |
| 1    | Input file missing or unreadable |
| 2    | Usage error |
| 3    | Audio conversion to WAV failed, or duration could not be read |
| 4    | Inference failed (runtime error or empty output), or a scratch/output
           directory could not be created, or publication failed, or python3
           is missing, or the output path is a dangling symlink |
| 5    | Transcript already exists (refusing to overwrite) |

## Environment overrides

- `HEX_BIN` — path to the hex runtime (default `/Applications/Hex.app/Contents/MacOS/hex`)
- `TRANSCRIBE_OUT` — output directory (default `./transcripts`)
- `TRANSCRIBE_SCRATCH` — scratch dir for intermediate WAVs (default `mktemp -d`)
- `TRANSCRIBE_CHUNK` — chunk length in seconds (default 1000)

## Tests

`tests/test_transcribe.sh` — 23 tests covering every exit code, the clobber
guard, auto-scratch cleanup, `--model` passthrough, chunking (split count and
part separators), fractional-duration preservation (1049 s / 1000 s → 2 parts),
fractional-boundary preservation (1000.1 s / 1000 s → 2 parts, which the integer-
ceil `(d+c-1)/c` would wrongly give as 1), leading-zero fractional tail
(1000.001 s / 1000 s → 2 parts, which a `[1-9]*` first-digit-only check would
wrongly give as 1), TOCTOU race protection (concurrent file created in the
publication window is preserved by the atomic `link(2)`, exit 5), no-clobber
re-check, user-supplied scratch parent ownership (sentinel file preserved),
FINAL_TMP same-filesystem unlink, unwritable output dir clean failure
(exit 4), the python3 prerequisite (missing python3 → exit 4), dangling-
symlink classification (dangling symlink at the output path → exit 4, symlink
left intact), and default-model pinning (no `--model` flag still passes
`--model parakeet_ultra` explicitly, rather than delegating to the Hex app's
mutable selected-model setting). Uses a stub hex binary; no real model load.

Run: `tests/test_transcribe.sh`

## Verified end-to-end run

Input: `sample-meeting.m4a`
(5497 s ≈ 91 min 37 s, AAC 48 kHz stereo, 33 MB)

Command:
```
bin/transcribe sample-meeting.m4a --model parakeet_ultra
```

Result: 6 parts, 5 part separators, 13 398 words, 16 lines (one per part).
Wall-clock: 56.6 s. Input file unchanged (SHA-256 verified).
