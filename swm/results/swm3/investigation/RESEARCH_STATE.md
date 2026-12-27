# State of the v2 track

Updated 2026-12-27 18:15 UTC. Research runs under the owner's goal of 07:00 UTC: local CPU only, $0, until every workstream has a clear conclusion. Where numbers below and `CLAIMS.md` differ, `CLAIMS.md` counts: it is written by `evidence.py` from the records.

**Two workers** (`coordination/WORK_SPLIT.md`):

| Worker | Branch | Files | Work |
|---|---|---|---|
| CPU (this one) | `claude/great-ptolemy-vzat1v` (documented fallback) | `swm/src/swm2/investigation`, `swm/experiments/swm3/investigation`, `coordination/CPU_STATUS.json` | inventor, credit for delayed experiments, judge and memory of computations, ladder of generations, prior rejection, self-editing procedures, transfer, conventional learners, audit |
| A40 | `claude/agentrs-rsi-v2` | `*/fleet/`, `coordination/AGENTRS_STATUS.json` | recursion on real training, capacity, wider investigators |

This worker starts no `recursion.*` job. It writes to the shared branch only `coordination/PROPOSALS.md` and `CPU_STATUS.json`.

**Read next:** `EXECUTION_PRIORITIES.md` (order of work), `FAILURE_LEDGER.md` (V8 to V28), `VERIFICATION.md` (V1 to V6), `REPORT.md` (draft), `HYPOTHESES.md`, the `PREREG_*.md`.

## Where each question stands

| Question | Evidence so far | Next |
|---|---|---|
| Learned inventor of programs (WS4, 6) | **decided, registered:** reads its failures, loses to greedy screening by 0.70 (V17) | closed here |
| Delayed value of an experiment without gambling (WS5) | rule 7 (hindsight for practice only, critic decides): on twin problems seed 0 equals the privileged planner and refuses the gamble; on **real purchases** it is the only rule that tries before it buys, 0.006 behind the best of 68 fixed plans (V24) | registered and running: `twins.*7.*`, `queue_registered.txt`, worker 4, export f756614f02d4; `buy.confirm.{full,myopic,shuffled}.1-6`, `queue_buy.txt`, worker 8, export 35fd2fc13267. When complete: `buy.replay.*` ties results to stored policies (R000016/F48) |
| Own discoveries as building blocks (WS7) | **decided, registered** (12 worlds): needed, accumulate, 2.86 better than memories without them; as good as exhaustive pair search with 14 times fewer candidates, not better; no lead at 24 rows because looking ahead picks chance hits (V25) | a search that decides from its own data whether to look ahead; fresh worlds needed |
| **Operations made by the learner itself (WS4, 6, 7, 9)** | hidden functions outside the given language are found, pooled over tasks, merged, revised and built upon: from an unsorted pool all 12 functions of three levels in three days, no false one; ancestor, foreign operations, flat memory, conventional regression: nothing beyond level 1 or 2 (development, H15, `PREREG_FORMS.md`) | after `forming.poolflat.0` (log_forming2.txt): freeze entry, tests, export, worker 10 with `queue_forms.txt`: `forming.pool.1001-1006`, `forming.poolflat.1001-1006`, then `forming.replay.*`, `forming.replayflat.*` |
| Generations: later discoveries need earlier ones (WS9) | **decided, registered** (8 lineages): descendant finds level 4, ancestor does not (+0.94); goes on after the first generation (+0.98); learners with its last tools +2.60. That rivals fail is close to certain by construction (V6) | the claim "every generation is better from the same experience" waits for the replay with true counts: `climbing.matched.1001-1008` (log_matched.txt, V26) |
| Rejecting a wrong memory (WS4) | a permutation test or a higher threshold removes the harm; learned trust adds nothing (V16) | registered and running: `doubting.1001-1008`, `queue_ladder.txt`, worker 6, export 61de164fd997 |
| Improver that edits its own search settings (WS6, 9) | **decided, registered** (8 lineages, V27): descendant beats ancestor (+0.91), nearly all of it by repairing one poor default; inheriting the last procedure at least as good as knowing the outcomes; learning from own outcomes open (+0.27 [-0.03, 0.58]) | registered and running: `procedures.outcomes.2001-2024`, `queue_edits.txt`, worker 9, export a492cc3345d0; then `procedures.recount.outcomes.*` for a sample |
| Transfer between domains (WS8) | **decided, registered** (6 seeds, same 16 tables, V28): helps before short practice (+0.13), 60% of it with false lessons too; hurts at 128 rows; judge no better than a permutation test | `crossing.transplants.*` (development queue): policy, predictor and value moved separately |
| A growing memory that stays searchable (WS7, 10) | **closed, negative for learning:** a network that practises on its own memory loses to plain tabulation without practice at 16, 48 and 96 stored computations (V20) | `scout.tabled` stays as a tool |
| Judge trained on experience (WS4, 6) | first version beat tuned leave-one-out on seed 0, but the opponent was too weak (V15) | `building.second.*` (development queue) |
| Does recurrent depth ever pay? (WS2, 10) | on the investigator problem no core uses it after equal training. Positive control (following links): recurrent core right up to 5 links with 8 passes, flat core only 1 link (seed 0) | `depth.*` other cores and rates, then 3 seeds of the best rate each; `spec.main.*`, `think.main.*` |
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
