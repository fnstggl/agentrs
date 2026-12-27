# State of the v2 track

Updated 2026-12-27 23:55 UTC. Research runs under the owner's goal of 07:00 UTC: local CPU only, $0, until every workstream has a clear conclusion. Where numbers below and `CLAIMS.md` differ, `CLAIMS.md` counts: it is written by `evidence.py` from the records.

**Two workers** (`coordination/WORK_SPLIT.md`):

| Worker | Branch | Files | Work |
|---|---|---|---|
| CPU (this one) | `claude/great-ptolemy-vzat1v` (documented fallback) | `swm/src/swm2/investigation`, `swm/experiments/swm3/investigation`, `coordination/CPU_STATUS.json` | inventor, credit for delayed experiments, judge and memory of computations, ladder of generations, prior rejection, self-editing procedures, transfer, conventional learners, audit |
| A40 | `claude/agentrs-rsi-v2` | `*/fleet/`, `coordination/AGENTRS_STATUS.json` | recursion on real training, capacity, wider investigators |

This worker starts no `recursion.*` job. It writes to the shared branch only `coordination/PROPOSALS.md` and `CPU_STATUS.json`.

**Read next:** `EXECUTION_PRIORITIES.md` (order of work), `FAILURE_LEDGER.md` (V8 to V36), `VERIFICATION.md` (V1 to V8), `REPORT.md` (draft), `HYPOTHESES.md`, the `PREREG_*.md`.

## Where each question stands

| Question | Evidence so far | Next |
|---|---|---|
| Learned inventor of programs (WS4, 6) | **decided, registered:** reads its failures, loses to greedy screening by 0.70 (V17) | closed here |
| Delayed value of an experiment without gambling (WS5) | rule 7 failed on six fresh seeds (V30, registered). **Cause found** (V36): the deciding head could not tie an action to a sign; the data showed the difference. With products of action and situation two of two failed seeds find the plan (development) | registered and running: `twins.{bound7,full7,summed7,nocluebound7,myopicbound7,shuffledbound7}.11-18`, `queue_bound.txt`, worker 14, `PREREG_BOUND.md` |
| Real purchases of information (WS1, 5) | **decided, registered** (V35): tries before buying from complete returns (6 of 6 seeds), beats the two registered plans without trials (+0.015), +0.008 over one-step credit (below the margin: inconclusive), 0.011 behind the best of 68 fixed plans | development: the repaired network and values relative to the other actions, `buy.{bound,relative,both}.{0,7}` against `buy.full.{0,7}`, `queue_dev2.txt`, worker 11 |
| **Investigations of real network training (WS1, 5, 8, 9)** | 256 update rules trained on every target. Experience with made-up dense networks transfers to networks on real tables and to convolutional ones, not to recurrent ones; choosing its own experiments is what makes thin experience useful (V33, development) | registered and running: `tryouts.*`, `queue_trials.txt`, worker 13, export 75e874b92832, `PREREG_TRIALS.md` |
| Own discoveries as building blocks (WS7) | **decided, registered** (12 worlds): needed, accumulate, 2.86 better than memories without them; as good as exhaustive pair search with 14 times fewer candidates, not better; no lead at 24 rows because looking ahead picks chance hits (V25) | a search that decides from its own data whether to look ahead; fresh worlds needed |
| **Learning HOW to learn: expectations about unknown functions (WS3, 4, 9)** | the main limitation named by the architecture challenger (V29): experience only added parts. Now the learner estimates from its own tasks what functions of a domain are like, although none returns: development +0.84 over its ancestor, +0.24 over the best usual kernel picked per task; reading its own thin experience again gives +0.18, then +0.05, then nothing | registered and running: `priors.*.1001-1012`, `priors.thin.*`, `queue_expect.txt`, worker 10, export 5f652853f54c, `PREREG_EXPECT.md` |
| **Do these expectations lead to discoveries the ancestor cannot make? (WS4, 6, 7, 9)** | development, seed 0: clearly in `stripes` (5 of 12 functions against 0), a little in `waves` and `plaids`, not in `rings`; a usual kernel chosen on the same experience is as good (V34) | `PREREG_GROW.md` written, not started: freeze, then `growing.{waves,rings,plaids,stripes}.1001-1006` when a worker is free (about 40 minutes each) |
| **Operations made by the learner itself (WS4, 6, 7, 9)** | hidden functions outside the given language are found, pooled, merged, revised and built upon: all 12 functions of three levels from an unsorted pool; proven on tasks they were not made from, answers must beat scrambled searches (V31) | registered and running: `queue_forms.txt`, worker 12, export 8c26cf4fc5d7, `PREREG_FORMS.md` |
| Generations: later discoveries need earlier ones (WS9) | **decided, registered** (8 lineages): descendant finds level 4, ancestor does not (+0.94); goes on after the first generation (+0.98); learners with its last tools +2.60; every generation makes better tools from the same experience with at least equal computation (+0.78 [0.65, 0.92]). That rivals fail is close to certain by construction (V6) | closed |
| Rejecting a wrong memory (WS4) | **decided, registered** (8 worlds, V16): a wrong memory costs 0.15, a permutation test removes that; trust learned from own rehearsals adds nothing (-0.02) | closed |
| Improver that edits its own search settings (WS6, 9) | **decided, registered** (8 lineages, V27): descendant beats ancestor (+0.91), nearly all of it by repairing one poor default; inheriting the last procedure at least as good as knowing the outcomes; learning from own outcomes open (+0.27 [-0.03, 0.58]) | registered and running: `procedures.outcomes.2001-2024`, `queue_edits.txt`, worker 9, export a492cc3345d0; then `procedures.recount.outcomes.*` for a sample; `procedures.switch.*`: the ancestor with only that default repaired |
| Transfer between domains (WS8) | **decided, registered** (6 seeds, same 16 tables, V28): helps before short practice (+0.13), 60% of it with false lessons too; hurts at 128 rows; judge no better than a permutation test | `crossing.transplants.*`; `crossing.careful.1-3`: how much is only the repair of a badly chosen default threshold |
| A growing memory that stays searchable (WS7, 10) | **closed, negative for learning:** a network that practises on its own memory loses to plain tabulation without practice at 16, 48 and 96 stored computations (V20) | `scout.tabled` stays as a tool |
| Judge trained on experience (WS4, 6) | first version beat tuned leave-one-out on seed 0, but the opponent was too weak (V15) | `building.second.*` (development queue) |
| Does recurrent depth ever pay? (WS2, 10) | on the investigator problem no core uses it after equal training. Positive control (following links, seed 0): gated core right up to 5 links with 8 passes, flat and untied cores 1 link, hierarchical core 2 links in the shape of upstream and chance with 8 segments (V32) | `depth.*`: longer training, 3 seeds; `spec.main.*`, `think.main.*` |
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
