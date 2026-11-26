# Provenance — MLX 4-bit meeting test (2026-11-14)

## Model checkpoint

- Repo: `nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit`
- HF revision (commit sha): `c47153ca2ce4024d43e216b81e6db4f67b886545`
  (verified 2026-11-14 via `https://huggingface.co/api/models/<repo>`;
  `private: false`, `gated: false`, `usedStorage: 19275716718` bytes ≈ 17.95 GiB)
- Download: public HF Hub, `snapshot_download` via mlx-audio's own
  `get_model_path`; NO NGC, NO auth token, NO credential bypass,
  NO license-acceptance click-through. The public Hub serves this repo
  openly (gated=false) even though the port's internal README notes the
  EA checkpoint's upstream licensing — see "License" below.
- Local cache: `~/.cache/huggingface/hub/models--nativ-community--Nemotron-3.5-Transcribe-30B-A4B-EA-4bit/`
- File hashes (sha256) of the downloaded snapshot are recorded in
  `manifest.json` alongside this file (written by the download step).

## Runtime

- `mlx-audio` pinned git revision: `92decb7577878ef8e9274c1a7e33084760be03aa`
  (card-mandated; installed from `git+https://github.com/Blaizzy/mlx-audio.git@92decb7…`)
  - Package version string: 0.6.2 (rev 92decb7 is later than the last
    tagged release; the card pins the git rev, not the version).
  - Source inspected at `mlx-audio-src/` (git clone at the exact rev).
    Verified byte-identical to the installed wheel for the files this
    test depends on: `stt/models/nemotron_transcribe/nemotron_transcribe.py`,
    `lm/generate.py`, `utils.py`.
- `mlx` (core): 0.32.4 (card-mandated)
- MLX device: Apple Metal, M4 Max (this host)

## Locked dependency set (this environment)

Full list: `package-lock.txt` (from `uv pip list`). Key pins:

| package | version |
|---|---|
| mlx | 0.32.4 |
| mlx-metal | 0.32.4 |
| mlx-audio | 0.6.2 @ git 92decb7… |
| transformers | 5.23.0 |
| tokenizers | 0.23.3 |
| huggingface-hub | 2.4.0 |
| safetensors | 0.8.0 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| miniaudio | 1.73 |
| pytest | 9.2.0 |

## Audio input

- Source: `transcripts/sample-meeting.m4a`
  (91-min private meeting recording, 33 MB)
- SHA-256: `e27c0c35b2df259785333d2b204465432f1326f6230195529fc0c098bd689f81`
  (identical to the BF16 baseline run's input — same recording)
- 20-s smoke clip: `transcripts/test-ot-meeting-20s.wav`
  (16 kHz mono PCM16, 640,078 bytes = 320,000 samples + 44-byte header;
   the same clip used for the BF16 and Parakeet baseline tests)

## License / provenance statement (read, not paraphrased away)

The HF public card (fetched 2026-11-14) does NOT include a `license:`
metadata field; it states:

  "Evaluation checkpoint for transcription, speech translation,
   speaker-attributed transcription, audio questions, spoken
   instructions, and rich transcription. Responses are text."

The mlx-audio port's internal README (at the pinned rev) states:

  "The early-access checkpoint has its own NVIDIA Software and Model
   Evaluation License
   (https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-and-model-evaluation-license/);
   obtain weights through your authorized NGC access."

The mlx-audio repository itself is MIT-licensed (Prince Canuma).

**Consequence for this test:** the checkpoint is an early-access
(EA) evaluation artifact, not a general-release model. It was
distributed publicly on HF without a license field, and this test
downloads it through the public Hub only. This is NOT the same
provenance as the public OpenMDW-released BF16 baseline
(`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` or equivalent
OpenMDW-licensed release used in `docs/quality-comparison.md`): the
EA 4-bit checkpoint is a quantized export of an evaluation build,
with affine 4-bit language weights (group size 64) and unquantized
speech/speaker encoders. Its outputs may differ from the BF16
OpenMDW model in ways beyond quantization noise (different training
snapshot, different quantization recipe). This test records that
difference honestly and does not claim quantization-only parity.

Known limitations (from the public card, "Limitations" section):

- Speaker tags use IDs 0–7, no timestamps, no identity.
- Speaker attribution can add words absent from the audio.
- Streaming emits text only after the full audio is encoded.
- Input is resampled to mono 16 kHz.
- Optional MTP heads omitted; no speech-audio output.
- The "4-bit" label describes the quantized language modules only;
  the perception encoders remain unquantized.
