# Research state

Update after every substantial iteration. Read `RESEARCH_DIRECTIVE.md` first. Numbers here are from development data (`dev` worlds of the training families) unless stated.
No trained learner has been run on held-out, combination, independent, Crucible or ML-confirmation families (one untrained plumbing check on `wake` is disclosed in `PROTOCOL.md`).

_Last update: 2026-12-26, iteration 4 (trainings still running, see "Next experiment")._

## Where we are

Matched evidence = 220 fresh development worlds, the same 10 stored runs for everyone, mean log share of unexplained query variance over the learning curve (lower is better). Long error = error of whole predicted futures after 10 runs (0 perfect, 1 = nothing acts). Whole episodes = own choice of experiments, score J (0 = perfect). One seed unless stated.

| Learner | Matched evidence | Long error | Note |
|---|---|---|---|
| Engineered, trained strengths, 2,400 steps (the bar) | -1.68 | | J -0.41 (66 worlds) |
| `W.solve.s0`, `.s1`: closed-form belief on learned activations, from scratch | -1.98, -1.96 | 0.376, 0.376 | J -0.37 |
| `main.solve.s0`: 5,000 more steps | -2.10 | 0.369 | one step still improves, long futures do not |
| `W.touch.s0`: hidden state multiplies the present | -2.09 | 0.377 | |
| `W.refine.s0`: learned correction of the closed form | -2.07 | 0.370 | |
| `W.calm.s0`: `revise`, competing histories | -2.04 | 0.322 | `regime` 1.14 to 0.60, no cost elsewhere |
| `S.law.s0`: `law`, few hidden numbers behind all effects, frozen activations | -2.23 | 0.361 | equal-step control `S.solve` -2.00 |
| **`J.law.s0`**: activations and form together, 1,500 steps | **-2.40** | **0.334** | better in all 11 laws; control `J.solve` running |
| `W.rwm.s0`: recurrent world model, from scratch | -1.74 | 0.418 | |
| `W.fast.s0`: learned fast weights, from scratch | -1.59 | 0.432 | |

## What binds (established by controlled replacement, details in `FAILURE_LEDGER.md`)

1. **F14 The belief treats every effect as its own number.** About a hundred coefficients per world where the laws have 10 to 20 constants. The learned form (`law`) is the largest single gain so far (-0.229, -0.295 to -0.155, against equal training of the old update).
2. **F12 Evidence is read at the start of a step.** Binding in the level laws once untested effects are filled in. `fine` reads along the measured path and predicts with midpoint steps; training runs (`D.fine` against `D.coarse`).
3. **F9 Old evidence after a law has changed.** `revise` works; combined with `law` as `whole`.
4. **F13 Entities that are not measured** (a fifth of the worlds): long error 0.46 against 0.26. No mechanism yet.
5. **F0 Choice of experiments** is worth about 0.054 of J (privileged one-step planner against random). A chooser trained on the planner's branches ties with the best fixed rule (+0.006, -0.013 to +0.023).
6. **F10 Growth inside a world** helps only in `gyro`.

What the evidence allows: an observer who knows the form of the law reaches a long error of 0.024 from the same runs, and about 0.46 without any run (`oracle.py`).

Ruled out for the long error: noise, number of runs, weight of futures in the loss, precision floor of the loss, constants that bend the activations.

## Next experiment

1. `N.train.D.fine.s0` against `N.train.D.coarse.s0`; `J.solve.s0`; seeds 1 and 2 of `J.law`, `S.law`.
2. `main.law` (5,000 steps, described in varied units and frames), then `main.whole`.
3. A mechanism for unseen entities (F13).
4. Adequacy grids, ladder levels 0-3, evidence dependence for the final learners; experience curves.
5. `X.self_improvement.*`, `X.improver.*` with the new operators.
6. Freeze (`confirm.py`), then fresh and reserved families, once. Then the training laboratory (`mllab.py`).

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
