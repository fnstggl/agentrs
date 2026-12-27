# State of the v2 track

Updated 2026-12-27 09:33 UTC. Research runs under the owner's goal of 07:00 UTC: local CPU only, $0, until every workstream has a clear conclusion. Where numbers below and `CLAIMS.md` differ, `CLAIMS.md` counts: it is written by `evidence.py` from the records.

**Two workers** (`coordination/WORK_SPLIT.md`):

| Worker | Branch | Files | Work |
|---|---|---|---|
| CPU (this one) | `claude/great-ptolemy-vzat1v` (documented fallback) | `swm/src/swm2/investigation`, `swm/experiments/swm3/investigation`, `coordination/CPU_STATUS.json` | inventor, credit for delayed experiments, judge and memory of computations, ladder of generations, prior rejection, self-editing procedures, transfer, conventional learners, audit |
| A40 | `claude/agentrs-rsi-v2` | `*/fleet/`, `coordination/AGENTRS_STATUS.json` | recursion on real training, capacity, wider investigators |

This worker starts no `recursion.*` job. It writes to the shared branch only `coordination/PROPOSALS.md` and `CPU_STATUS.json`.

**Read next:** `EXECUTION_PRIORITIES.md` (order of work), `FAILURE_LEDGER.md` (V8 to V17), `HYPOTHESES.md`, the `PREREG_*.md`.

## Where each question stands

| Question | Evidence so far | Next |
|---|---|---|
| Learned inventor of programs (WS4, 6) | **decided, registered:** reads its failures, loses to greedy screening by 0.70 (V17) | closed here |
| Delayed value of an experiment without gambling (WS5) | rule 7 (hindsight for practice only, critic decides): seed 0 equals the privileged planner and refuses the gamble | 30 registered `twins.*7.*` runs on frozen code, then real delayed purchases (`trees.*`, `buy.*`) |
| Own discoveries as building blocks (WS7) | development worlds: yes, also nested | registered: `remembering.1001-1012` on frozen code |
| Generations: later discoveries need earlier ones (WS9) | development worlds 0 and 1: recursive finds levels 1 to 4, the frozen ancestor only level 1 | `PREREG_LADDER.md`, `climbing.1001-1008` |
| Improver that edits its own search settings (WS9) | code and tests ready | `procedures.0`, `.1`, then preregister |
| Rejecting a wrong memory (WS4) | trial: a permutation test removes the harm of a wrong memory at 2% more time; a trust learned from rehearsals adds little | `doubting.0`, `.1`, then `PREREG_DOUBT.md` |
| Judge trained on experience (WS4, 6) | first version beat tuned leave-one-out on seed 0, but the opponent was too weak (V15) | `building.strong.*`, `building.second.*` |
| Transfer between domains (WS8) | trained judge has small competence on real tables; without memory there is nothing to gain there for a fixed rule | `crossing.run.0`, then preregister |
| Published opponent for WS5 | ICPE's own class runs on the delayed-value problems (`published.py`) | `published.icpe.*` |
| Investigator writing specialists (WS2, 3), recursion on real training, capacity (WS9, 10) | A40 worker: guarded researchers beat the searched fixed rule; the lead comes from observing | their registered confirmation |
| Scout for nested computations (WS5) | training-limited (V13) | banks 2 and 3 |

## Resume

```
cd swm; export PYTHONPATH=src OMP_NUM_THREADS=1
python -m swm2.investigation.supervision            # unread reviews stop every job
python -m swm2.investigation.evidence               # the only place that decides claims
cat results/swm3/investigation/runs/queue*.txt       # jobs waiting: queue.txt development, queue_*.txt registered (frozen code only)
python experiments/swm3/investigation/crew.py show   # also add, first, drop JOB...; AGENTRS_QUEUE=name for another queue. Never write a queue file by hand
nohup python -u experiments/swm3/investigation/crew.py 1 &      # a development worker (at most 4 busy processes in all)
experiments/swm3/investigation/freeze.sh DIR NUMBER QUEUEFILE   # a worker on an exported commit: use this for every registered run
python experiments/swm3/handoff/registry.py; python experiments/swm3/handoff/claims.py
```
Checkpoints are in `artifacts/` (not in git). Scores of registered runs are not read in logs before the claim code has read the records.
