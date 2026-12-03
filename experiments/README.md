# experiments/ — preserved experiment code

Source-only snapshots (code, tests, `pyproject.toml`, `uv.lock`, diagrams,
stats-only result JSON). **Never** commit audio, transcripts, model weights,
virtualenvs or logs here — private data lives in gitignored `transcripts/`.

| Folder | Experiment | Doc | Status |
|---|---|---|---|
| `combine-20261116/` | Parakeet words + 30B MLX speaker tags; ALIGN variants; speaker outcome | `docs/combine-experiment.md` | **runnable from here** |
| `mlx4-meeting-20261114/` | 30B MLX 4-bit full-meeting speaker run | `docs/mlx4-meeting-results.md`, `docs/mlx4-speaker-crosscheck.md` | archived snapshot |
| `meeting-speakers-20261111/` | 30B BF16 adaptive 5-min grid run | `docs/adaptive-run-results-2026-11-14.md` | archived snapshot |
| `bf16-test-20261111/` | 30B BF16 clip tests | `docs/local-speech-models.md` | archived snapshot |
| `rumble-20261118/` | Rumble-2-Flash (Reson8) vs Parakeet v3: runtimes, WER, CTC/aligner timestamps | `docs/local-speech-models.md` §1.7 | runnable (needs private audio) |
| `demo-20261118/` | Offline HTML/MP4 speaker demo builder (ASR + diarization pipeline extracted to [`cgint/diarscribe`](https://github.com/cgint/diarscribe) / `~/dev/diarscribe`) | `experiments/demo-20261118/README.md` | demo renderer only; pipeline moved |
| `coverage-audit/` | speaker coverage audit | `docs/speaker-coverage-audit.md` | archived snapshot |

Archived snapshots were copied from `project/scratch/<name>/` (gitignored
working dirs with venvs, logs and state) on 2026-11-16. Their internal
paths may still assume the scratch location; docs that cite
`project/scratch/<name>/…` refer to the same code now preserved here.

## combine-20261116 quick start

```sh
cd experiments/combine-20261116
uv run --no-project --with rapidfuzz==3.14.6 --with pytest python -m pytest -q -p no:cacheprovider . spkref indep-berta
uv run --no-project --with rapidfuzz==3.14.6 python run_b1.py   # needs private transcripts; GEMINI_REF overrides the reference path
```

Speaker-reference models for `spkref/sherpa_diar.py` (run from `spkref/`,
expects `models/`; gitignored):

```sh
mkdir -p models && cd models
curl -sSLO https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 && tar xjf sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
curl -sSL -o emb.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx
```
