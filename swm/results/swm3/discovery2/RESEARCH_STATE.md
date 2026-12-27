# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration. All numbers below are **development evidence** until a draw is recorded in `DRAW.json`.

_Last update: 2026-12-27 05:00 UTC, iteration 5. Measured so far: 8.4 CPU hours in `COMPUTE_LEDGER.jsonl` (first cycle and jobs lost in the restart of 03:58 not included)._

## Where things stand

| Question | State |
|---|---|
| Strongest learner | network alone: `kernel.py` (practised pair functions plus functions made from the evidence itself, their number and smoothness chosen by the probability of the evidence). Integrated: `grown.After` (programs first, flexible functions only for what they leave over) |
| Strongest remaining baseline | `E4.basis` (fixed eight functions per pair); without learned features `E4.hand` (hand-written pair terms, trained weighing), `E4.gp_raw` (the same kernel learner before any practice) |
| Most important demonstrated capability | nothing confirmed yet. Development: (1) kernel against basis over 1-12 experiments: +0.11 [0.04, 0.19] log units on new laws of the 40 practised kinds, only +0.03 [-0.10, 0.18] on the 11 unfamiliar development kinds; there +0.40 [0.00, 1.03] at 48 experiments; (2) an idea made from one unfamiliar world lowers the error in the next world of the kind by 0.70 [0.09, 1.41], a random one by 0.1, one from another kind by 0.0 |
| Most important unresolved limitation | below about four experiments all learners are held by missing evidence, above twelve by representation; practice moves the start of the curve more than its slope |
| Evidence about its cause | `E4.limits.*`: nearly perfect sensors change nothing (0.02-0.04), four times the evidence gives +0.18 with fixed and +0.49 with growing functions; `E3.surprise_later` against `E3.surprise_grown`: capacity chosen before the explanation takes half of the value of an abstraction |
| Most informative next experiment | choosing the first experiments (E2 on physical worlds, round 1), because that is where all learners are limited by evidence; then the frozen confirmation |

## Resume

```
. <env>                                                                  # one thread per process, PYTHONPATH=src
python experiments/swm3/discovery2/run.py list | sort | cut -c1-4 | uniq -c   # how much is open
python experiments/swm3/discovery2/run.py go "A0.*,E*,G.*" 4             # at most four processes on the machine; finished jobs are skipped, failed and interrupted ones start again
python experiments/swm3/discovery2/run.py go "R.*" 4                     # rehearsal of the confirmation on development worlds
python -m swm2.discovery2.freeze freeze                                  # needs committed code and all checkpoints
python -m swm2.discovery2.freeze draw                                    # once; writes DRAW.json and the sealed contract
python experiments/swm3/discovery2/run.py go "C[0-9].*" 4                # confirmation
python -m swm2.discovery2.audit --full
```

After a restart of the machine nothing else is needed: a job counts as done only if its sealed record and every artifact it wrote are there, so the same `go` command picks up all open work.

Checkpoints and packs: `results/swm3/discovery2/artifacts/` (not in git, rebuilt by the same commands). Records: `runs/*.json`. Cost: `COMPUTE_LEDGER.jsonl`.

## Done

Review of the first cycle with regression tests (`PREVIOUS_EXPERIMENT_AUDIT.md`); supervisor `audit.py` with 31 broken implementations, all caught, no healthy learner accused; common learner interface; rules and margins for the 18 conclusions (`claims.py`), written before any confirmation world existed; confirmation plan and freeze (`freeze.py`, `confirm.py`); trace generator (`trace.py`).

## Not finished

The development queue; analysis per experiment (`views.py` has all tables); rehearsal, freeze, confirmation, figures, report, archive, clean-checkout test.
