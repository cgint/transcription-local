# VPS bench 2026-11-17 — core STT + speakers on CPU

Results and rules: `docs/docker-vps-gap-analysis.md` (section "Measurement run 2026-11-17").
No audio or transcripts here (private; deleted from the VPS after the run).

## Setup on the VPS (`/root/tl-bench`)

```sh
B=https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.0
F=nemo-speech-0.3.0-linux-x86_64-cpu.tar.gz            # sha256 255f12b7…6e
curl -sSLO $B/$F && curl -sSLO $B/$F.sha256 && sha256sum -c $F.sha256 && tar xzf $F -C rt
curl -sSL -o models/Nemotron-3-Diarization.q8_0.gguf \
  https://huggingface.co/nvidia/Nemotron-3-Diarization/resolve/main/Nemotron-3-Diarization.q8_0.gguf   # sha256 08456d9e…
docker build -t tl-bench:local .                       # Dockerfile here (debian slim + curl + time)
./run-bench.sh pull nemotron-3.5 && ./run-bench.sh pull parakeet-tdt
```

## Audio (on the Mac; copy to `/root/tl-bench/audio`, delete afterwards)

```sh
ffmpeg -ss 5100 -t 180 -i transcripts/mlx4-slices/full-16k.wav -ac 1 -ar 16000 meeting-5100-180s.wav
for i in $(seq 0 17); do ffmpeg -ss $((i*10)) -t 10 -i meeting-5100-180s.wav win10/w$(printf %03d $i).wav; done
```

## Runs (exact flags)

```sh
./run-bench.sh bench diarize /audio/two-person-dede.wav --model /models/Nemotron-3-Diarization.q8_0.gguf --preset v3-streaming --device cpu -c 1 -n 1 --warmup 0 --json
./run-bench.sh bench diarize /audio/meeting-5100-180s.wav --model /models/Nemotron-3-Diarization.q8_0.gguf --diar.chunk 64 --diar.right_context 8 --device cpu -c 1 -n 1 --warmup 0 --save /out/mtg-diar-c64 --json
./run-bench.sh bench asr /audio/win10 --model parakeet-tdt --mode offline --device cpu -c 1 -n 1 --warmup 1 --save /out/pk-win10 --json
./run-bench.sh bench asr /audio/meeting-5100-180s.wav --model nemotron-3.5 --mode stream -l de --device cpu -c 1 -n 1 --warmup 0 --save /out/nemotron35-stream-de --json
./run-bench.sh transcribe /audio/win10/w001.wav --model parakeet-tdt --format json   # word timestamps
# concurrent: start the asr win10 and diarize chunk-64 commands in parallel on the same CPUSET
```

## Scoring (on the Mac)

`uv run --no-project --with rapidfuzz==3.14.6 python score_vps.py <dir with out/>`
(run from `experiments/combine-20261116`; needs the private transcripts and `GEMINI_REF`).
