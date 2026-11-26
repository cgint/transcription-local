"""run_infer.py — supervisor wrapper: launches infer.py as an owned child, monitors
physical RAM + swap (fail-closed), and terminates only that child on breach.

Run from the project dir:  RUN_ID=<id> uv run python run_infer.py
The child's RUN_ID env is inherited, so all its outputs (infer_<RUN_ID>.json,
mem_<RUN_ID>.jsonl, bf16_<RUN_ID>.txt) are run-unique and never clobber earlier runs.
"""
import json
import os
import subprocess
import sys
import time

from paths import EVIDENCE
from supervisor import Supervisor

EVIDENCE.mkdir(parents=True, exist_ok=True)
RUN_ID = os.environ.get("RUN_ID", "mps")


def main() -> int:
    EVIDENCE.joinpath(f"infer_run_{RUN_ID}.log").unlink(missing_ok=True)
    EVIDENCE.joinpath(f"infer_err_{RUN_ID}.log").unlink(missing_ok=True)
    EVIDENCE.joinpath(f"mem_{RUN_ID}.jsonl").unlink(missing_ok=True)

    py = sys.executable
    script = os.path.join(os.path.dirname(__file__), "infer.py")
    with EVIDENCE.joinpath(f"infer_run_{RUN_ID}.log").open("w") as out, EVIDENCE.joinpath(f"infer_err_{RUN_ID}.log").open("w") as err:
        child = subprocess.Popen([py, script], stdout=out, stderr=err, cwd=os.path.dirname(__file__))
        sup = Supervisor(child, free_frac=0.85, swap_limit_gb=20.0, interval=1.0).start()
        try:
            rc = child.wait()
        finally:
            sup.stop()
        peak_rss, max_swap_delta, reason, samples = sup.result()
    log = {"supervisor": True, "run_id": RUN_ID, "exit_code": rc,
           "watchdog": {"peak_child_rss_gb": round(peak_rss, 1), "max_swap_delta_gb": round(max_swap_delta, 2),
                        "reason": reason, "samples": samples}}
    (EVIDENCE / f"supervisor_{RUN_ID}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return 0 if rc == 0 else (3 if reason else rc)


if __name__ == "__main__":
    raise SystemExit(main())
