# State of the v2 track

Updated 2026-12-27 14:03 UTC. Research runs under the owner's goal of 07:00 UTC: local CPU only, $0, until every workstream has a clear conclusion. Where numbers below and `CLAIMS.md` differ, `CLAIMS.md` counts: it is written by `evidence.py` from the records.

**Two workers** (`coordination/WORK_SPLIT.md`):

| Worker | Branch | Files | Work |
|---|---|---|---|
| CPU (this one) | `claude/great-ptolemy-vzat1v` (documented fallback) | `swm/src/swm2/investigation`, `swm/experiments/swm3/investigation`, `coordination/CPU_STATUS.json` | inventor, credit for delayed experiments, judge and memory of computations, ladder of generations, prior rejection, self-editing procedures, transfer, conventional learners, audit |
| A40 | `claude/agentrs-rsi-v2` | `*/fleet/`, `coordination/AGENTRS_STATUS.json` | recursion on real training, capacity, wider investigators |

This worker starts no `recursion.*` job. It writes to the shared branch only `coordination/PROPOSALS.md` and `CPU_STATUS.json`.

**Read next:** `EXECUTION_PRIORITIES.md` (order of work), `FAILURE_LEDGER.md` (V8 to V25), `HYPOTHESES.md`, the `PREREG_*.md`.

## Where each question stands

| Question | Evidence so far | Next |
|---|---|---|
| Learned inventor of programs (WS4, 6) | **decided, registered:** reads its failures, loses to greedy screening by 0.70 (V17) | closed here |
| Delayed value of an experiment without gambling (WS5) | rule 7 (hindsight for practice only, critic decides): on twin problems seed 0 equals the privileged planner and refuses the gamble; on **real purchases** it is the only rule that tries before it buys, 0.006 behind the best of 68 fixed plans (V24) | registered: `twins.*7.*`, `queue_registered.txt`, worker 4, export f756614f02d4 (running). `PREREG_BUY.md`: waits for `buy.long.0` (decides 200 or 600 rounds) and `trees.*.fresh`; then freeze and queue `buy.confirm.{full,myopic,shuffled}.1-6` |
| Own discoveries as building blocks (WS7) | **decided, registered** (12 worlds): needed, accumulate, 2.86 better than memories without them; as good as exhaustive pair search with 14 times fewer candidates, not better; no lead at 24 rows because looking ahead picks chance hits (V25) | a search that decides from its own data whether to look ahead; fresh worlds needed |
| **Operations made by the learner itself (WS4, 6, 7, 9)** | hidden functions outside the given language are found, pooled over tasks, revised and built upon: from an unsorted pool all 12 functions of three levels in four days; ancestor, flat memory, conventional regression, foreign operations: nothing beyond level 1 (development, H15) | `forming.pool.0`, `forming.adequacy.0` (log_forming1.txt); independent reading of `PREREG_FORMS.md`; then freeze with worlds 1001-1006 (`forming.pool`, `forming.flat`) |
| Generations: later discoveries need earlier ones (WS9) | development worlds 0 and 1: recursive finds levels 1 to 4, the frozen ancestor only level 1 | registered: `climbing.1001-1008`, `queue_ladder.txt`, worker 6, export 61de164fd997 |
| Rejecting a wrong memory (WS4) | a permutation test or a higher threshold removes the harm; learned trust adds nothing (V16) | registered: `doubting.1001-1008`, same queue after the ladder |
| Improver that edits its own search settings (WS9) | one lineage: descendant far better than I0; false outcomes chose the same first edit as true ones, inheriting the last procedure was as good; true outcomes predict unseen edits better (0.61 against 0.44) | registered: `procedures.1001-1008`, `queue_procedures.txt`, worker 7, export 99f196889bff |
| Transfer between domains (WS8) | one seed: practice elsewhere helps before short practice on tables (+0.12); no arm beats a tuned threshold | registered: `crossing.run.1-6`, `queue_transfer.txt`, worker 3, export cb71198db6f1 |
| A growing memory that stays searchable (WS7, 10) | **closed, negative for learning:** a network that practises on its own memory loses to plain tabulation without practice at 16, 48 and 96 stored computations (V20) | `scout.tabled` stays as a tool |
| Judge trained on experience (WS4, 6) | first version beat tuned leave-one-out on seed 0, but the opponent was too weak (V15) | `building.second.*` |
| Order of tasks without a curriculum (WS5) | one world: learned order no better than chance; "try again when the tools have changed" is the best simple rule (V23) | closed for the learned order; `choosing.headroom.1` as a second world |
| Few labels on real tables (WS4) | three repairs of the choice (self-set tasks, averaging, more rows for the choice) bring nothing; independent rows show 0.08 to 0.20 of room (V22) | more or better chosen labels (`buy`) |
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
