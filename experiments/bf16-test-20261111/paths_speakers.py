"""Paths for the speaker-attributed run.

Derives from paths.py (imports it, which re-asserts HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE
and provides MODEL_DIR, EVIDENCE, to_bf16). Adds only:
  - CLIP_SPK: the shared 20s clip the task names (byte-identical to the earlier segment.wav).
  - FINAL_TRANSCRIPT: the gitignored, user-facing private deliverable.
No existing path or file is changed; this is a new, unique module.
"""
from pathlib import Path

from paths import EVIDENCE, MODEL_DIR, REPO, to_bf16  # noqa: F401  (re-export; import sets offline env)

SPK_RUN_ID = "spk"
CLIP_SPK = REPO / "transcripts" / "test-ot-meeting-20s.wav"
FINAL_TRANSCRIPT = REPO / "transcripts" / "test-ot-meeting-20s-nemotron-30b-speakers.md"
