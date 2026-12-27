# Research state, cycle 2

Read `RESEARCH_DIRECTIVE.md` (the owner's words, binding) first, then this file. Update after every substantial iteration. All numbers below are **development evidence** until a freeze is recorded in `FREEZE.json`.

_Last update: 2026-12-27 01:56 UTC, iteration 2._

## Where things stand

| Question | State |
|---|---|
| Strongest learner | `hybrid`: a small network of learned pair functions with a closed-form belief (`nets.Basis`, 3,317 parameters) as prior, plus invented programs for what the network cannot explain (`hybrid.py`) |
| Strongest remaining baseline | `nets.Basis` alone; the program learner without the network is clearly weaker (dev, 8 runs: -2.08 against -2.60) |
| Most important demonstrated capability | none confirmed yet. Pilot: one surprising world (`longecho`) led to a memory program that made the next world of that kind learnable from two runs (3 of 3 pairs) |
| Most important unresolved limitation | inventions matter only where pair functions fail; `switchyard` is not found within about 1,300 candidates |
| Evidence about its cause | the true idea itself helps `switchyard` only modestly, so weak credit, not only search, is a candidate explanation |
| Most informative next experiment | `E3.surprise.*` (repeated one-surprise experiment), then E2 (value network by counterfactual branching) |

## Resume

```
. <env>            # one thread per process, PYTHONPATH=src
python experiments/swm3/discovery2/run.py list                      # state of every job
python experiments/swm3/discovery2/run.py go "G.*,E4.*,E3.*,E5.*" 2 # two processes; finished jobs are skipped
```

Checkpoints and packs: `results/swm3/discovery2/artifacts/` (not in git, rebuilt by the same commands). Records: `runs/*.json`. Cost: `COMPUTE_LEDGER.jsonl`.

## Not started or incomplete

E2 jobs (the physical mind must use the hybrid learner), E6/E7 jobs (`ml.py` works, transfer not run), E8/E9 jobs (`improve.py` works, not run), E10, `PREVIOUS_EXPERIMENT_AUDIT.md`, audit command, broken implementations, freeze, confirmation, report.
