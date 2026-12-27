# State of the v2 track

Updated 2026-12-27 11:15 UTC. Research runs under the owner's goal of 07:00 UTC: local CPU only, $0, until every workstream has a clear conclusion. Where numbers below and `CLAIMS.md` differ, `CLAIMS.md` counts: it is written by `evidence.py` from the records.

**Two workers** (`coordination/WORK_SPLIT.md`):

| Worker | Branch | Files | Work |
|---|---|---|---|
| CPU (this one) | `claude/great-ptolemy-vzat1v` (documented fallback) | `swm/src/swm2/investigation`, `swm/experiments/swm3/investigation`, `coordination/CPU_STATUS.json` | inventor, credit for delayed experiments, judge and memory of computations, ladder of generations, prior rejection, self-editing procedures, transfer, conventional learners, audit |
| A40 | `claude/agentrs-rsi-v2` | `*/fleet/`, `coordination/AGENTRS_STATUS.json` | recursion on real training, capacity, wider investigators |

This worker starts no `recursion.*` job. It writes to the shared branch only `coordination/PROPOSALS.md` and `CPU_STATUS.json`.

**Read next:** `EXECUTION_PRIORITIES.md` (order of work), `FAILURE_LEDGER.md` (V8 to V20), `HYPOTHESES.md`, the `PREREG_*.md`.

## Where each question stands

| Question | Evidence so far | Next |
|---|---|---|
| Learned inventor of programs (WS4, 6) | **decided, registered:** reads its failures, loses to greedy screening by 0.70 (V17) | closed here |
| Delayed value of an experiment without gambling (WS5) | rule 7 (hindsight for practice only, critic decides): seed 0 equals the privileged planner and refuses the gamble | 30 registered `twins.*7.*` runs, paused in `queue_registered.txt` (worker 4, export f756614f02d4); then real delayed purchases (`trees.*`, `buy.*`, development queue) and the published opponent (`published.icpe.*`) |
| Own discoveries as building blocks (WS7) | development worlds: yes, also nested; the 12 worlds share 14 mechanisms (V19) | registered: `remembering.1001-1012`, `queue_memory.txt`, worker 5, export 11d926da3d88 |
| Generations: later discoveries need earlier ones (WS9) | development worlds 0 and 1: recursive finds levels 1 to 4, the frozen ancestor only level 1 | registered: `climbing.1001-1008`, `queue_ladder.txt`, worker 6, export 61de164fd997 |
| Rejecting a wrong memory (WS4) | a permutation test or a higher threshold removes the harm; learned trust adds nothing (V16) | registered: `doubting.1001-1008`, same queue after the ladder |
| Improver that edits its own search settings (WS9) | one lineage: descendant far better than I0; false outcomes chose the same first edit as true ones, inheriting the last procedure was as good; true outcomes predict unseen edits better (0.61 against 0.44) | registered: `procedures.1001-1008`, `queue_procedures.txt`, worker 7, export 99f196889bff |
| Transfer between domains (WS8) | one seed: practice elsewhere helps before short practice on tables (+0.12); no arm beats a tuned threshold | registered: `crossing.run.1-6`, `queue_transfer.txt`, worker 3, export cb71198db6f1 |
| A growing memory that stays searchable (WS7, 10) | network that practises on the learner's own memory names the best pair at a fraction of the evaluations; useless at 16 stored computations, where the full search is as fast (V20) | `scouting.alone.0` (log `log_alone0.txt`), then register with rivals at equal time |
| Judge trained on experience (WS4, 6) | first version beat tuned leave-one-out on seed 0, but the opponent was too weak (V15) | `building.second.*` |
| Order of tasks without a curriculum (WS5) | development running | `choosing.headroom.0`, `.1` |
| Conventional learners against generated specialists (WS2, 3) | investigator worse than a tuned forest at 128 rows | `tune.*`, `cmp.*` (development queue) |
| Recursion on real training, capacity (WS9, 10) | A40 worker: guarded researchers beat the searched fixed rule by about 0.011; without observing they are within 0.0032; R000009 asks for repairs before the lineages | their registered confirmation |

**When a registered family is complete:** `python -m swm2.investigation.evidence`, then `handoff/claims.py`, `publish.py`, `results.py` (writes TRANSFER_RESULTS and RSI_RESULTS), `efficiency.py`, `registry.py`; then the independent results verifier, then REPORT.md. The table tools refuse incomplete registered families; never read scores in the logs of registered runs.

## Resume

```
cd swm; export PYTHONPATH=src OMP_NUM_THREADS=1
python -m swm2.investigation.supervision            # unread reviews stop every job
python -m swm2.investigation.evidence               # the only place that decides claims
cat results/swm3/investigation/runs/queue*.txt       # jobs waiting: queue.txt development, queue_*.txt registered (frozen code only)
python experiments/swm3/investigation/crew.py show   # also add, first, drop JOB...; AGENTRS_QUEUE=name for another queue. Never write a queue file by hand
nohup python -u experiments/swm3/investigation/crew.py 1 &      # a development worker (at most 4 busy processes in all)
experiments/swm3/investigation/freeze.sh DIR NUMBER QUEUEFILE   # a worker on an exported commit: use this for every registered run
# to continue a family on its old export after a restart:
D=results/swm3/investigation/artifacts/frozen/<sha12>/swm; (cd $D; AGENTRS_ROOT=/home/user/agentrs AGENTRS_ART=/home/user/agentrs/swm/results/swm3/investigation/artifacts AGENTRS_QUEUE=<queue file> PYTHONPATH=$PWD/src nohup python -u experiments/swm3/investigation/crew.py <worker> &)
python experiments/swm3/handoff/registry.py; python experiments/swm3/handoff/claims.py
```
Checkpoints are in `artifacts/` (not in git). Scores of registered runs are not read in logs before the claim code has read the records.
