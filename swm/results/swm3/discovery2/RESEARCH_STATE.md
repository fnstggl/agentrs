# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration. All numbers below are **development evidence** until a draw is recorded in `DRAW.json`.

_Last update: 2026-12-27 09:10 UTC, iteration 7. Measured so far: 26.5 CPU hours in `COMPUTE_LEDGER.jsonl` (first cycle and jobs lost in the restart of 03:58 not included)._

## Where things stand

| Question | State |
|---|---|
| Strongest learner | network alone: `kernel.py` (practised pair functions plus functions made from the evidence itself, their number and smoothness chosen by the probability of the evidence). Integrated: `grown.After` (programs first, flexible functions only for what they leave over) |
| Strongest remaining baseline | `E4.basis` (fixed eight functions per pair); without learned features `E4.hand` (hand-written pair terms, trained weighing), `E4.gp_raw` (the same kernel learner before any practice) |
| Most important demonstrated capability | nothing confirmed yet. Development: (1) kernel against basis over 1-12 experiments: +0.11 [0.04, 0.19] log units on new laws of the 40 practised kinds, only +0.03 [-0.10, 0.18] on the 11 unfamiliar development kinds; there +0.40 [0.00, 1.03] at 48 experiments; (2) an idea made from one unfamiliar world lowers the error in the next world of the kind by 0.70 [0.09, 1.41], a random one by 0.1, one from another kind by 0.0; (3) an improver that practised on 360 damaged learners repairs more than the untrained one with the same 40 measurements, +0.34 [0.05, 0.70], also learners it never practised on (+0.71, +0.86); exchanged results: exactly nothing (`E9.exam.learn.*`, one seed); (4) started with programs that ignore its learned expectations, one of three lines found by itself to choose by expectation plus doubt, +0.40 +- 0.14 in the independent test (`E9.make.raw_self1.s0`) |
| Most important unresolved limitation | below about four experiments all learners are held by missing evidence, above twelve by representation; practice moves the start of the curve more than its slope |
| Evidence about its cause | `E4.limits.*`: nearly perfect sensors change nothing (0.02-0.04), four times the evidence gives +0.18 with fixed and +0.49 with growing functions; `E3.surprise_later` against `E3.surprise_grown`: capacity chosen before the explanation takes half of the value of an abstraction |
| What limits the improver | not its programs (edits by hand of the practised improver: 0.00 +- 0.01) but experience with problems where something can be won, and the noise of one measurement (0.6 per problem against effects of 0.3 to 0.4), which hides a good self-edit from two of three lines |
| What limits found training rules | what the search is paid for: with one step size for all it found bigger steps, with every rule's own best step size all searches found normalised or sign rules; at the moment level with tuned AdamW on practice problems (-0.39 against -0.34 log cost) |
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

Review of the first cycle with regression tests (`PREVIOUS_EXPERIMENT_AUDIT.md`); supervisor `audit.py` with 31 broken implementations, all caught, no healthy learner accused; common learner interface; rules and margins for the 18 conclusions (`claims.py`), written before any confirmation world existed; confirmation plan and freeze (`freeze.py`, `confirm.py`); trace generator (`trace.py`); reproduction from a clean checkout (`experiments/swm3/discovery2/clean_checkout.py`), tried once and passed; practice on damaged learners with a learned worth of changes (`repair.py`), diagnosis of self-editing (`terrain.py`), calibration of doubt (`doubt.py`).

## Not finished

The development queue; analysis per experiment (`views.py` has all tables); rehearsal, freeze, confirmation, figures, report, archive, clean-checkout test.
