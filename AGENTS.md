# AGENTS.md — transcription-local

Last updated: 2026-11-11 (bootstrap via bootstrap-pairing-memory skill).

## Repo purpose

Research and planning memory for **local speech transcription**, with focus on
Hex Parakeet Ultra and the NVIDIA diarization model. Goal: collect persistent
knowledge about running these models locally (requirements, accuracy,
limitations, integration notes).

**Goals, in order (clarified by user 2026-11-11):**
1. A local speech-to-text alternative to `~/.local/bin/audio_transcription.py` — primary goal.
2. Speaker diarization — a separate, later goal; not part of goal 1's scope.

Keep diarization and the CLI alternative distinct in planning; do not assume
one subsumes the other (neither implies a summary capability). Both remain
research/planning only until the user explicitly approves implementation.

## Startup routine (read first)

1. `PROJECT_OVERVIEW.md` — current state, blockers, next actions.
2. `docs/local-speech-models.md` — research notes on the models.
3. `agent/` — agent-internal memory and logbooks.

## Durable pairing memory

Durable pairing memory is repository-owned, filesystem-persisted knowledge:
intent, decisions, terminology, constraints, open loops. Remembering is
complete only after the appropriate filesystem artifact is updated; chat
history or an intention to write later does not count. If persistence is
blocked, report **not persisted**.

### Stewardship (standing contract)

Agents take ongoing responsibility to proactively organize, maintain, connect,
correct, and prune durable pairing memory while collaborating — without waiting
for repeated user requests. Routine memory maintenance does not require
separate permission, and still respects read-only mode, privacy, sensitive
information, and approval boundaries for product/runtime changes.

Memory is future-oriented curation, not a record of what felt important this
session. Judge candidates by expected future usefulness:

- **FUTURE** — who could use this later, in what situation?
- **CONSEQUENCE** — what decision, action, mistake, or costly rediscovery
  could it affect?
- **ESSENCE** — the smallest stable statement that preserves that value?
- **HOME** — the narrowest canonical artifact that owns it?

Persist verified information that passes this test when it could materially
help future sessions, prevent rediscovery, preserve a decision, document a
limitation, or correct stale understanding. If no concrete future use can be
named, leave it transient. If operationally relevant but uncertain, keep it
provisional in a task/status artifact, not in durable instructions.

User statements that something matters for future work — or requests like
"remember this" / "take note" — are immediate persistence triggers. They
override the agent's decision whether to persist, but not the duties to pick
the smallest useful abstraction, use the correct canonical home, and respect
privacy/safety boundaries.

Run a **memory checkpoint** before completing meaningful work: identify durable
findings, persist them in their canonical home, update pointers, and correct or
prune stale memory. Trivial chat and lookups that produced no durable
information require no filesystem update.

### Memory boundary

- `agent/` — agent-internal organization (memory files, logbooks, agent-facing
  notes). Intended to be tracked and committed once the repository is
  initialized with git.
- `agent/scratch/` — **gitignored, transient** working material (raw scan
  output, unpromoted handoffs, scratch logs). Never committed. Durable
  findings must be promoted from `agent/scratch/` to their canonical home
  before the scratch file is discarded.
- Durable pairing memory lives in repository-owned files (this file,
  `PROJECT_OVERVIEW.md`, `docs/`), never only in `agent/`.
- `agent/` and scratch directories are internal; do not expect the user to
  inspect them. Keep anything interesting or important to both user and agent,
  including shared findings, evidence and deliverables, outside `agent/` in an
  appropriate project directory, preserving privacy and gitignore protections.
- No secrets or credentials anywhere in memory files.

## Shared compute (user-provided)

ASUS DGX Spark machines are reachable as `ssh <dgx-host-1>` and `ssh <dgx-host-2>`; an
RTX 6000 host is reachable as `ssh <rtx-host>`. They run other workloads: do not
access them or disrupt workloads without an agreed scope.

## Autonomous experimentation (user-set 2026-11-14)

For the speaker-diarization goal, the user gives standing approval to try
non-destructive, in-scope experiments and revise tactics autonomously to make
progress. Preserve privacy and resource safeguards; escalate destructive work,
materially increased risk, external shared-machine use, or decisions outside
the goal. Do not ask approval for routine experiments or course corrections.

## Communication preference (user-set 2026-11-16)

Chat answers: short, concise, structured.

For human audio checks: give short clips in an inline player with the
predicted speaker timeline under each clip (`experiments/combine-20261116/expC/review_player.py`),
not timestamps to look up. Questions must fit real speech (turns ping-pong).

## Python environment preference (user-set 2026-11-11)

Use isolated uv-managed environments for all Python tooling in this project.
Do not use `pip install` or modify global Python environments.

## Boundaries for this project (as of 2026-11-11)

- Research and planning only; no product code, config, or installation
  without separate approval.
- Commits (user-set 2026-11-16): agents commit on their own whenever
  appropriate — checkpoint commits welcome so history allows going back.
  Path-scoped, never private audio/transcripts/names/models/logs.
- Git repository present (verified 2026-11-11). Keep private audio, transcripts,
  models, and transient scratch material out of commits.
