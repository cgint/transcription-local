"""Listening list for the user: every applied (active) 9B proposal with meeting time, old -> new, and the reference effect.
Private output (contains meeting words): transcripts/test-ot-llm-q9b-review.md. Usage: uv run python review_list.py [label]"""
import json
import pathlib
import sys

T = pathlib.Path(__file__).resolve().parents[2] / "transcripts"
START = {"M": 5100, "D": 630, "E1": 1200, "E2": 1800, "E3": 2400, "E4": 3600, "E5": 4200, "E6": 4800}
label = sys.argv[1] if len(sys.argv) > 1 else "q9b"
lines = [f"# {label}: applied correction proposals (private) — listen at the time, judge: recognition fix / dialect or style change / break\n"]
for ctx in ("none", "terms-repo.txt"):
    rows = []
    for suf in ("", "-E"):
        f = T / f"test-ot-llm-{label}{suf}-{ctx}.json"
        if f.exists():
            for x, r in json.load(open(f))["excerpts"].items():
                for e in r["after_live"]["effects"]:
                    t = START[x] + e["t0"]
                    rows.append((t, f"{int(t // 60)}:{int(t % 60):02d}", x, e["delta"], e["old"], e["new"], "disputed" if e["disputed"] else ""))
    lines.append(f"\n## context: {ctx}\n\n| meeting time | slice | effect vs Gemini | old | new | |\n|---|---|---|---|---|---|")
    lines += [f"| {m} | {x} | {'fix' if d > 0 else 'break' if d < 0 else '0 (not visible in reference)'} | {o} | {n} | {dp} |" for _, m, x, d, o, n, dp in sorted(rows)]
(T / f"test-ot-llm-{label}-review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", f"test-ot-llm-{label}-review.md", sum(1 for l in lines if l.startswith("| ") and not l.startswith("| meeting")))
