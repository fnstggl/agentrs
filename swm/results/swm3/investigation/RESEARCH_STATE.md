# State of the v2 track

Updated 2026-12-27 08:01 UTC. **Research is running again** (owner's goal of 07:00 UTC): local CPU only, $0, until every workstream has a clear conclusion.

**Two workers** (`coordination/WORK_SPLIT.md`):

| Worker | Branch | Files | Work |
|---|---|---|---|
| CPU (this one) | `claude/great-ptolemy-vzat1v` (documented fallback: new files of this worker on the shared branch would change the source digest of the other's records) | `swm/src/swm2/investigation`, `swm/experiments/swm3/investigation`, `coordination/CPU_STATUS.json` | registered inventor test, credit for delayed experiments, judge of computations, memory of computations, scout, conventional learners, audit |
| A40 | `claude/agentrs-rsi-v2` | `*/fleet/`, `coordination/AGENTRS_STATUS.json` | batched nested engine, headroom, first editor, lineages I0 to I3, wider investigators |

This worker starts no `recursion.*` job. It writes to the shared branch only `coordination/PROPOSALS.md` and `CPU_STATUS.json`.

**Read next:** `EXECUTION_PRIORITIES.md` (order of work), `FAILURE_LEDGER.md` (V8 to V13), the `PREREG_*.md`, `coordination/PROPOSALS.md`.

## Where each question stands

| Question | Evidence so far | Next |
|---|---|---|
| Does the learned inventor beat other searches? (WS4, 6) | seed 0: beats random programs; greedy screening by the learner's own validation beats **it** (V11). Seeds 1 to 4 running, registered, not read | finish `inventor.{random,full,targetonly,nofailure,shuffled,screen}.{1-4}`, then `evidence` |
| Can delayed value of an experiment be learned without gambling? (WS5) | old rule finds the plan and gambles without the sign; three repairs stop the gambling and lose the plan; cause found: the squared-error critic never learned the values (V10) | `twins.full5.0`, `twins.noclue5.0` with a critic over a distribution of returns |
| Does experience give a better judge of new computations than tuned leave-one-out? (WS4, 6) | seed 0: yes, by about 0.2 on unseen structures | registered in `PREREG_BUILDER.md`: `building.{conventional,all,wrong,summary}`, seeds 1 to 6, on frozen code |
| Are computations the learner discovered reused in new combinations? (WS7) | world 0 and 1: yes, also one inside the other when two are tried at once | registered in `PREREG_MEMORY.md`: `remembering.{1001..1012}` on frozen code |
| Can a network see that an inner computation will pay off later? (WS5) | first scout training-limited (V13) | bank of practice problems, two architectures, three learning rates |
| Do descendants of a self-editing improver beat the frozen ancestor? (WS9) | no headroom for a fixed editor on these targets (V12); no competent first editor yet | A40 worker |
| Investigator writing specialists (WS2, 3) | beats blind; ordinary training from a learned rule is as good or better in most cells (`GPU_HANDOFF.md`, 4); extra passes change the state and not the result | wrong-label control, conventional learners at equal cost |
| Transfer between domains (WS8) | nothing yet | judge trained on synthetic, mixed, shuffled or no sources, examined on real tables |

## Resume

```
cd swm; export PYTHONPATH=src OMP_NUM_THREADS=1
python -m swm2.investigation.supervision            # unread reviews stop every job
python -m swm2.investigation.evidence               # the only place that decides claims
cat results/swm3/investigation/runs/queue.txt        # jobs waiting; one name per line, first is next
nohup python -u experiments/swm3/investigation/crew.py 1 &      # a worker on that queue (at most 4 busy processes in all)
experiments/swm3/investigation/freeze.sh DIR NUMBER QUEUEFILE   # a worker on an exported commit: use this for every registered run
python experiments/swm3/handoff/registry.py          # registry and costs from the records
```
Checkpoints are in `artifacts/` (not in git). `coordination/AGENTRS_STATUS.json` in this checkout is a local mirror for older processes: never commit it, restore it with `git checkout --` when `inventor.*.{1,2,3}` have finished.
