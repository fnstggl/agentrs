# State of the v2 track

Updated 2026-12-28 05:44 UTC. Research runs under the owner's goal of 07:00 UTC: local CPU only, $0, until every workstream has a clear conclusion. Where numbers below and `CLAIMS.md` differ, `CLAIMS.md` counts: it is written by `evidence.py` from the records.

**Two workers** (`coordination/WORK_SPLIT.md`):

| Worker | Branch | Files | Work |
|---|---|---|---|
| CPU (this one) | `claude/great-ptolemy-vzat1v` (documented fallback) | `swm/src/swm2/investigation`, `swm/experiments/swm3/investigation`, `coordination/CPU_STATUS.json` | inventor, credit for delayed experiments, judge and memory of computations, ladder of generations, prior rejection, self-editing procedures, transfer, conventional learners, audit |
| A40 | `claude/agentrs-rsi-v2` | `*/fleet/`, `coordination/AGENTRS_STATUS.json` | recursion on real training, capacity, wider investigators |

This worker starts no `recursion.*` job. It writes to the shared branch only `coordination/PROPOSALS.md` and `CPU_STATUS.json`.

**Read next:** `EXECUTION_PRIORITIES.md` (order of work), `FAILURE_LEDGER.md` (V8 to V43), `VERIFICATION.md` (V1 to V10), `REPORT.md` (draft), `HYPOTHESES.md`, the `PREREG_*.md`.

## Where each question stands

| Question | Evidence so far | Next |
|---|---|---|
| Learned inventor of programs (WS4, 6) | **decided, registered:** reads its failures, loses to greedy screening by 0.70 (V17) | closed here |
| Delayed value of an experiment without gambling (WS5) | rule 7 failed on six fresh seeds (V30, registered). **Cause found** (V36): the deciding head could not tie an action to a sign. With products of action and situation all three failed seeds find the plan, one of them only after four times the training (development) | registered and running: `twins.*.11-18`, `queue_bound.txt`, worker 14, export 7887796c9d0c, `PREREG_BOUND.md` |
| Real purchases of information (WS1, 5) | **decided, registered** (V35): tries before buying (6 of 6 seeds), beats the two registered plans without trials (+0.015), 0.011 behind the best of 68 fixed plans. Neither products nor relative values close that gap (development) | closed |
| **Investigations of real network training (WS1, 5, 8, 9)** | **decided, registered** (V39, 12 youths, 88 targets): experience with made-up dense networks makes investigations of unfamiliar networks cheaper (0.152), **because of convolutional ones** (without them 0.030, below the margin); choosing its own experiments (0.086) and true outcomes (0.263) matter; as good as a person's plan; adapting on the target adds nothing | read independently (V9); closed |
| **Does this research improve itself from generation to generation? (WS9, P3)** | **decided, registered: no** (V42, 12 fresh youths): one generation helps (0.047 over random choice), later ones do not (0.005 over the frozen ancestor, -0.003 over one with as many trainings). In a closed set of rules evidence counts, not who chose it | closed; recursion needs findings that make others possible (ladder, discoveries) |
| Own discoveries as building blocks (WS7) | **decided, registered** (12 worlds): needed, accumulate, 2.86 better than memories without them; as good as exhaustive pair search with 14 times fewer candidates, not better; no lead at 24 rows because looking ahead picks chance hits (V25) | a search that decides from its own data whether to look ahead; fresh worlds needed |
| **Learning HOW to learn: expectations about unknown functions (WS3, 4, 9)** | **decided, registered** (V41, 12 seeds, 12 of 13 claims): the learner estimates from its own tasks what functions of a domain are like, although none returns: 0.84 over its ancestor, 0.21 over the best of 31 usual kernels picked per task (none with a direction; with such ones no lead over the best chosen kernel, V9 of VERIFICATION); a corrected learner reads the same experience better (0.13, 0.07, then 0.02, 0.01: it converges). Experience of four other domains: not shown to help | third level (`families.py`, development): keep what every old domain taught, find the mixture that fits a new one |
| **A third level: does a life in many domains make a new KIND of domain cheaper to learn? (WS4, 8, 9)** | development, one life: keeping what each of 48 old domains taught and finding the mixture that fits makes two tasks worth sixteen; a person's list of 99 kernels, mixed the same way, is better; a second pass over the same life brings little (V43) | registered and running: `queue_families.txt`, worker 19, export 73e354b63b43, `PREREG_FAMILIES.md` |
| **Does the learner find its own representation? (WS4, 6, 7, 9)** | **Corrected by V47: where the first guess is wrong, the moves found are mostly the inherited ones (77 degrees from the truth, 26 from the shifts), so this is not yet discovery.** Development (V44), in a world where the guess is right: it finds the moves of the inputs that change none of its expectations (two shifts, within 1.1 degrees) and derives its parts from them; two tasks in an unseen kind of domain then beat a person's 99 kernels in plaids (-2.59 against -2.32), come close in stripes, not in rings | a world with another geometry (`moving.*`), several seeds, then registration; does a second pass now improve the parts themselves (`moving.again.*`)? |
| **Do these expectations lead to discoveries the ancestor cannot make? (WS4, 6, 7, 9)** | development, four domains: functions found 0.38 against 0.25, a usual kernel chosen on the same experience 0.46 (V34) | registered and running: `growing.*.1001-1006`, `queue_grow.txt`, worker 15, `PREREG_GROW.md` |
| **Operations made by the learner itself (WS4, 6, 7, 9)** | hidden functions outside the given language are found, pooled, merged, revised and built upon: all 12 functions of three levels from an unsorted pool; proven on tasks they were not made from, answers must beat scrambled searches (V31) | registered and running: `queue_forms.txt`, worker 12, export 8c26cf4fc5d7, `PREREG_FORMS.md` |
| Generations: later discoveries need earlier ones (WS9) | **decided, registered** (8 lineages): descendant finds level 4, ancestor does not (+0.94); goes on after the first generation (+0.98); learners with its last tools +2.60; every generation makes better tools from the same experience with at least equal computation (+0.78 [0.65, 0.92]). That rivals fail is close to certain by construction (V6) | closed |
| Rejecting a wrong memory (WS4) | **decided, registered** (8 worlds, V16): a wrong memory costs 0.15, a permutation test removes that; trust learned from own rehearsals adds nothing (-0.02) | closed |
| Improver that edits its own search settings (WS6, 9) | **decided, registered** twice (V27: 8 lineages; V38: 24 fresh ones): every generation improves (at least 0.23), accumulated edits beat edits of the ancestor (0.17), **learning from the outcomes of own edits adds nothing measurable** (0.035 [-0.085, 0.154]); most of the gain is one repaired default (the ancestor with only that repaired reaches 76% of the gain, control after the fact); four lineages recounted exactly | read independently (V9); closed |
| Transfer between domains (WS8) | **decided, registered** (6 seeds, same 16 tables, V28): helps before short practice (+0.13), 60% of it with false lessons too; hurts at 128 rows; judge no better than a permutation test | `crossing.transplants.*`; `crossing.careful.1-3`: how much is only the repair of a badly chosen default threshold |
| A growing memory that stays searchable (WS7, 10) | **closed, negative for learning:** a network that practises on its own memory loses to plain tabulation without practice at 16, 48 and 96 stored computations (V20) | `scout.tabled` stays as a tool |
| Judge trained on experience (WS4, 6) | first version beat tuned leave-one-out on seed 0, but the opponent was too weak (V15) | `building.second.*` (development queue) |
| Does recurrent depth ever pay? (WS2, 10) | on the investigator problem no core uses it after equal training. Positive control (following links): the gated core is right up to 5 links with 8 passes in two of three seeds, flat and untied cores 1 link, the hierarchical core 2 links in the shape of upstream (V32) | `depth.*` seeds 1, 2 and long flat (development queue) |
| Order of tasks without a curriculum (WS5) | one world: learned order no better than chance; "try again when the tools have changed" is the best simple rule (V23) | closed for the learned order; `choosing.headroom.1` as a second world |
| Few labels on real tables (WS4) | three repairs of the choice (self-set tasks, averaging, more rows for the choice) bring nothing; independent rows show 0.08 to 0.20 of room (V22) | more or better chosen labels (`buy`) |
| Written specialists against conventional learners (WS2, 3) | **decided, registered** (V45): equal to the strongest conventional learner at 8 rows, 0.032 behind at 32; reading the evidence is worth 0.032; 182 times less computation per problem, training paid back after about 3700 | closed; capacity is with the A40 worker |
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
