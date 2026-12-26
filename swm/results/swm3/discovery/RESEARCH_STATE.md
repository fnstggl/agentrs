# Research state

Update after every substantial iteration. Read `RESEARCH_DIRECTIVE.md` first. Numbers here are from development data (`dev` worlds of the training families) unless stated.
No trained learner has been run on held-out, combination, independent, Crucible or ML-confirmation families (one untrained plumbing check on `wake` is disclosed in `PROTOCOL.md`).

_Last update: 2026-12-26 09:00 UTC, iteration 5._

## Where we are

Matched evidence = 220 fresh development worlds, the same 10 stored runs for everyone, mean log share of unexplained query variance over the learning curve (lower is better). Long error = error of whole predicted futures after 10 runs (0 perfect, 1 = nothing acts).

| Learner | Matched evidence | Long error | Note |
|---|---|---|---|
| Engineered, trained strengths (the bar) | -1.68 | | |
| `W.fast.s0`, `W.rwm.s0`: learned fast weights, recurrent world model, from scratch | -1.59, -1.74 | 0.43, 0.42 | |
| `W.solve.s0`: closed-form belief on learned activations | -1.98 | 0.376 | |
| `J.solve.s0`: 1,500 more steps | -2.04 | 0.371 | control for the next line |
| `J.law.s0`: activations and a learned form of laws together | -2.40 | 0.334 | |
| `D.coarse.s0`, `D.fine.s0`: 1,500 more steps; `fine` reads evidence along the path | -2.50, -2.56 | 0.325, 0.330 | |
| `main.law.s0`, `.s1`: 5,000 more steps | -2.67, -2.66 | 0.324, 0.321 | |
| `main.calm.s0`: with learned revision of old evidence | -2.69 | 0.276 | `regime` 1.19 to 0.59 |
| `LB.coarse.s0`: **library** of 12 specialists, kinds found by the learner, from `D.coarse.s0` | -2.65 | 0.309 | -0.153 against its start; equal-compute control running |
| `LB.main.s0..2`: library on `main.law`, with revision | running | | will be the declared learner |

## What binds (established by controlled replacement, details in `FAILURE_LEDGER.md`)

1. **F15 Practice is diluted.** One step of practice helps one kind of world and hardly any other (gradients of the laws are nearly unrelated). Specialists that share a start and are chosen by the evidence of the world remove part of it.
2. **F14 The belief treated every effect as its own number.** Solved in part by the learned form of laws (largest single gain).
3. **F13 Entities nobody measures** (a fifth of the worlds). Positing one works: on practice worlds with a hidden body the long error falls by 36% (log 0.45), nothing is posited in worlds without one.
4. **F9 Old evidence after a law has changed**: learned revision.
5. **F16 The improver** finds nothing because it starts without experience and tries too few of the possible changes. An improver with practice is being trained.
6. **F0 Choice of experiments** is worth about 0.054 of J (privileged one-step planner against random), the learned chooser ties with the best fixed rule.
7. **F10 Growth inside a world** helps only in `gyro`.

What the evidence allows: an observer who knows the form of the law reaches a long error of 0.024 from the same runs.

Ruled out for the long error: noise, number of runs (40 instead of 10 change little), weight of futures in the loss, precision floor of the loss, constants that bend the activations, optimiser, batch size.

## Next experiment

1. Library on the three long trainings (`$S/lib.sh`: `LB.main.s*.kinds`, `N.train.LB.main.s*.a*`, `.again`, `.b*`, `N.train.LB.main.s*`) and its equal-compute control `N.train.LB.more`.
2. New member for an unfamiliar kind of world (does experience with a new law make its later worlds cheaper, without forgetting?).
3. `T.sweep.*`, `T.apprentice`, `X.self_improvement.small.*`, `X.improver.small.*`.
4. Adequacy grids `N.train.G.fast.*`, `N.train.G.law.*`, `N.train.G.rwm.lr*`, then `X.experience.*`.
5. Ladder levels 0-3 of the declared learner, rehearsal `FD.*`, freeze, `F.*`, training laboratory, `L.4` to `L.10`, audit, report.

## Resume

`$P` is a Python 3.13 with numpy, scipy, scikit-learn, torch (CPU), numba, statsmodels, matplotlib and pytest. Run from `swm/` with `PYTHONPATH=src`, one thread per process.

```bash
PYTHONPATH=src $P -m pytest -q tests/swm2/discovery
```

```bash
PYTHONPATH=src $P experiments/swm3/discovery/run.py list "*"
```

```bash
PYTHONPATH=src $P experiments/swm3/discovery/run.py go "N.train.W.*" 3
```

```bash
PYTHONPATH=src $P -m swm2.discovery.audit --fast
```

Training episodes come from `swm2.discovery.episodes.episode`, training from `swm2.discovery.neural.train`. Checkpoints live in `artifacts/` (ignored by git, so they vanish with the container; every one can be regenerated from its seed).
