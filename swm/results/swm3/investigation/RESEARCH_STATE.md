# State of the v2 track (read after MASTER_DIRECTIVE, TECHNICAL_ADDENDUM and EXECUTION_PRIORITIES; the last one sets the order of work)

Updated 2026-12-27 06:05 UTC. Branch `claude/agentrs-rsi-v2`. Run from `swm/` with `PYTHONPATH=src /root/venv/bin/python`.

**Order of work (owner, 2026-12-27):** P0 nested learning loop, P1 learns from the results of its own changes, P2 transfer to unfamiliar targets, P3 frozen-ancestor experiment, then invention, reasoning, memory, scale. Reduce task size before giving up recursion, controls or independent evaluation.

| Level | Object | Code | Learns from |
|---|---|---|---|
| 1 TargetLearner | small networks on real tables and invented functions | `nested.Targets` | its training rows |
| 2 Researcher | runs trials on copies, constructs a stateful learning algorithm for a fresh network | `nested.Researcher`, `research` | independent loss of the fresh network, through the trials (second derivatives) |
| 3 Improver | the same network, editing a researcher or an improver | `nested.modify`, `Pupil(deep=...)` | research performance of the edited researcher (first order through its practice) |
| ModelGenerator | recurrent transformer writing specialists' weights and rule | `investigator.py`, `nested.Maker` | independent loss of the specialists |
| IndependentEvaluator | unseen targets, digest of its own code | `nested.IndependentEvaluator`, `exam.py` | nothing |

**Experiments:** `experiments/swm3/investigation/{researcher,recursion,twins,buy,measure}.py`, names in `jobs.py`, run by `run.py JOB...` (checks the supervisor's reviews before every job). Claims are decided only by `python -m swm2.investigation.evidence` from raw records.

**Known so far:** choice of a learning rule per task is worth little on small well-scaled networks (ledger V1). End-to-end learning of a delayed experiment falls into the myopic trap because the evidence cannot be read yet (ledger V2); staged training is running.
