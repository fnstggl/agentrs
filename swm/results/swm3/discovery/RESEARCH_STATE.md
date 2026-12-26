# Research state

Update after every substantial iteration. Read `RESEARCH_DIRECTIVE.md` first. Final numbers: `CONFIRMED.md` (rebuilt from raw records). Causes of failures: `FAILURE_LEDGER.md`. Order of events: `RESEARCH_LOG.md`.

_Last update: 2026-12-26 16:50 UTC, iteration 6, after the freeze of 11:38 UTC (`FREEZE.json`) and the second freeze of 15:19 UTC (`FREEZE2.json`, doubt)._

## Strongest learner

`main.calm.s0..2` (kind `whole`): activations and a form of laws, both learned across 2,200 practice worlds, a closed-form belief inside a world, and learned revision of old evidence. Three trainings. The stages of its training are Claude's engineering.

| On final worlds, mean log error over 1 to 10 runs, positive = better | Difference | 95% interval over laws |
|---|---|---|
| against the best engineered learner, practised laws | +1.04 | 0.75 to 1.40 |
| laws and combinations never practised | +0.59 | 0.40 to 0.78 |
| three other simulators (only three, so weak evidence) | +0.31 | 0.01 to 0.49 |
| Crucible worlds | **-0.56** | -0.69 to -0.42 |
| the learned form of laws, at equal training | +0.35 | 0.28 to 0.42 |
| doubt about the own experience: Crucible worlds / practised laws | +0.22 / -0.015 | 0.15 to 0.33 / -0.04 to 0.00 |

It reaches the error the engineered learner has after ten runs after two runs (practised laws) or four (new laws).

## What binds now (established by controlled replacement)

1. **F17 Experience of the wrong kind.** The learner trusts its experience fully. In Crucible worlds, whose laws are not made of the parts it practised, that is worse than an engineered learner. Doubt repairs about 40% of the loss. What is missing is a way to *replace* a wrong form of laws from the few runs of one world.
2. **F10 Growth inside a world does not work.** Ten runs do not hold enough evidence for new functions: -0.04 on final worlds. New functions can be learned from **32 worlds** of a new kind (+0.42, all ten laws in the same direction, familiar worlds unchanged). So the unit of representation learning is a group of related worlds, not one world.
3. **More worlds of the same eleven laws have stopped helping.** On new laws 2,200 practice worlds are not demonstrably better than 64. The variety of laws, not the number of worlds, is the next thing to raise.
4. **F0, choice of experiments.** Learned choice is slightly worse than the best fixed rule (-0.02). A privileged one-step planner gains only 0.054 of J over random choice, so these worlds leave little room.
5. **F18 Real network training.** Physics experience does not help and is slightly harmful from 88 practice worlds on.
6. **F16 Self-improvement needs prior practice of the improver.** A blank improver gains nothing. One that first tried every change on two other learners finds the learned form of laws and gains +0.18 (0.12 to 0.24) at equal compute. It chooses from 24 changes written by Claude; it invents none.

## Next experiment (most valuable first)

1. **Variety of laws at fixed compute.** Same number of worlds and steps, but 3, 6, 11 and 20 different laws. Prediction: the error on new laws falls with the number of laws and not with the number of worlds.
2. **Replace instead of doubt.** Let the unlabelled stream (`library.stream`) start new members from the *untrained* form when doubt says that the experience is worthless, and test on Crucible-like development worlds.
3. **Improver with an open space of changes**: programs composed of typed parts instead of a list of 24.

## Running or open

See the last section of `REPORT.md` for what was not measured, with resume commands. `python -m swm2.discovery.audit` lists missing requirements.

## Resume

`$P` is a Python 3.13 with numpy, scipy, scikit-learn, torch (CPU), numba, statsmodels, matplotlib and pytest. Run from `swm/` with `PYTHONPATH=src`, one thread per process.

```bash
PYTHONPATH=src $P -m pytest -q tests/swm2/discovery
```

```bash
PYTHONPATH=src $P experiments/swm3/discovery/run.py list "*"
```

```bash
PYTHONPATH=src $P experiments/swm3/discovery/run.py go "N.train.G.*" 3
```

```bash
PYTHONPATH=src $P -m swm2.discovery.audit --fast
```

```bash
PYTHONPATH=src $P -m swm2.discovery.tables
```

Do not edit the modules listed in `FREEZE.json` without a line in `PROTOCOL.md`. Final worlds are spent: a changed learner needs a new freeze with a new salt. Checkpoints live in `artifacts/` (ignored by git, so they vanish with the container; every one can be regenerated from its seed).
