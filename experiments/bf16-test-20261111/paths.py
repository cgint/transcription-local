"""Fixed paths for the BF16 test. Private audio and transcripts stay under agent/scratch."""
import os
from pathlib import Path

import torch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "models" / "nemotron-3.5-transcribe-30b-a4b"
CLIP = REPO / "agent" / "scratch" / "final-test-FC1Vii" / "segment.wav"
PRIVATE_OUT = REPO / "agent" / "scratch" / "final-test-FC1Vii"
EVIDENCE = Path(__file__).resolve().parent / "evidence"


def transcript_path(run_id: str) -> Path:
    return PRIVATE_OUT / f"bf16_{run_id}.txt"


def initial_transcript_path() -> Path:
    """The preserved first successful run's transcript (do not overwrite)."""
    return PRIVATE_OUT / "bf16_mps.txt"


def to_bf16(model) -> int:
    """Cast float32 parameters in place to bfloat16; return the number cast."""
    n = 0
    for p in model.parameters():
        if p.dtype == torch.float32:
            p.data = p.data.to(torch.bfloat16)
            n += 1
    return n
