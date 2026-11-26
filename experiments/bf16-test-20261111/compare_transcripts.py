"""compare_transcripts.py — private word-level metrics between two transcript files.

Reads the initial (preserved) transcript and the current run's transcript, both
under agent/scratch (private). Computes word-level overlap (Jaccard) and the
symmetric difference sizes. Prints ONLY counts and the Jaccard ratio — never the
transcript content. Exit 0 always (this is a measurement, not a gate).
"""
import json
import os
import sys

from paths import EVIDENCE, initial_transcript_path, transcript_path

RUN_ID = os.environ.get("RUN_ID", "mps2")


def words(path):
    return set(path.read_text().split())


def main() -> int:
    init_path = initial_transcript_path()
    cur_path = transcript_path(RUN_ID)
    if not init_path.exists() or not cur_path.exists():
        print(json.dumps({"error": f"missing {init_path if not init_path.exists() else cur_path}"}))
        return 1
    a = words(init_path)
    b = words(cur_path)
    inter = a & b
    union = a | b
    metrics = {
        "run_id": RUN_ID,
        "initial_words": len(a),
        "current_words": len(b),
        "common_words": len(inter),
        "only_in_initial": len(a - b),
        "only_in_current": len(b - a),
        "jaccard": round(len(inter) / len(union), 4) if union else 0.0,
    }
    out = EVIDENCE / f"compare_{RUN_ID}.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
