# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration. All numbers below are **development evidence** until a draw is recorded in `DRAW.json`.

_Last update: 2026-12-27 03:05 UTC, iteration 4._

## Where things stand

| Question | State |
|---|---|
| Strongest learner | `nets.Basis` (3,317 trained numbers, closed-form belief) with programs invented for what it cannot explain (`hybrid.py`, `learner.Agent`) |
| Strongest remaining baseline | the network alone, strictly without programs (`E3.exam.quiet`); hand-written pair terms with trained evidence weighing (`E4.hand`, running) |
| Most important demonstrated capability | none confirmed. Development: a delay mechanism is invented from one world after four runs and cuts the error of the next world (error -0.2 to -4.4 in the pilot) |
| Most important unresolved limitation | inventions matter only where pair functions fail; most dev kinds are already covered by the network |
| Evidence about its cause | reliability weighing (`revised`) hides exactly the surprise that growth needs (longecho pilot: nothing invented); to be tested in `E1.growth.*` |
| Most informative next experiment | the running queue (E1-E10), then the frozen confirmation |

## Resume

```
. <env>                                                                  # one thread per process, PYTHONPATH=src
python experiments/swm3/discovery2/run.py list | sort | cut -c1-4 | uniq -c   # how much is open
python experiments/swm3/discovery2/run.py go "A0.*,E*,G.*" 4             # four processes; finished jobs are skipped, failed ones repeated
python experiments/swm3/discovery2/run.py go "R.*" 4                     # rehearsal of the confirmation on development worlds
python -m swm2.discovery2.freeze freeze                                  # needs committed code and all checkpoints
python -m swm2.discovery2.freeze draw                                    # once; writes DRAW.json and the sealed contract
python experiments/swm3/discovery2/run.py go "C[0-9].*" 4                # confirmation
python -m swm2.discovery2.audit --full
```

Checkpoints and packs: `results/swm3/discovery2/artifacts/` (not in git, rebuilt by the same commands). Records: `runs/*.json`. Cost: `COMPUTE_LEDGER.jsonl`.

## Done

Review of the first cycle with regression tests (`PREVIOUS_EXPERIMENT_AUDIT.md`); supervisor `audit.py` with 31 broken implementations, all caught, no healthy learner accused; common learner interface; rules and margins for the 18 conclusions (`claims.py`), written before any confirmation world existed; confirmation plan and freeze (`freeze.py`, `confirm.py`); trace generator (`trace.py`).

## Not finished

The development queue; analysis per experiment (`views.py` has all tables); rehearsal, freeze, confirmation, figures, report, archive, clean-checkout test.
