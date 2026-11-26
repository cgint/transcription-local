"""run_infer_speakers.py — supervisor wrapper for the speaker-attributed run.

Derived from run_infer.py: launches infer_speakers.py as an owned child and runs the
fail-closed Supervisor (physical-RAM RSS ceiling + swap-delta limit) over it. Terminates
ONLY the owned child on breach or monitor failure. Unique run-unique outputs (RUN_ID=spk)
so no earlier run's evidence is clobbered.

Run:  cd project/scratch/bf16-test-20261111 && RUN_ID=spk uv run python run_infer_speakers.py
"""
import json
import os
import subprocess
import sys

from paths import EVIDENCE
from paths_speakers import SPK_RUN_ID
from supervisor import Supervisor

RUN_ID = os.environ.get("RUN_ID", SPK_RUN_ID)


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    EVIDENCE.joinpath(f"infer_run_{RUN_ID}.log").unlink(missing_ok=True)
    EVIDENCE.joinpath(f"infer_err_{RUN_ID}.log").unlink(missing_ok=True)
    EVIDENCE.joinpath(f"mem_{RUN_ID}.jsonl").unlink(missing_ok=True)

    py = sys.executable
    script = os.path.join(os.path.dirname(__file__), "infer_speakers.py")
    with EVIDENCE.joinpath(f"infer_run_{RUN_ID}.log").open("w") as out, EVIDENCE.joinpath(f"infer_err_{RUN_ID}.log").open("w") as err:
        child = subprocess.Popen([py, script], stdout=out, stderr=err, cwd=os.path.dirname(__file__))
        sup = Supervisor(child, free_frac=0.85, swap_limit_gb=20.0, interval=1.0).start()
        try:
            rc = child.wait()
        finally:
            sup.stop()
        peak_rss, max_swap_delta, reason, samples = sup.result()
    log = {"supervisor": True, "stage": "infer_speakers", "run_id": RUN_ID, "exit_code": rc,
           "watchdog": {"peak_child_rss_gb": round(peak_rss, 1), "max_swap_delta_gb": round(max_swap_delta, 2),
                        "reason": reason, "samples": samples}}
    (EVIDENCE / f"supervisor_{RUN_ID}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return 0 if rc == 0 else (3 if reason else rc)


if __name__ == "__main__":
    raise SystemExit(main())
