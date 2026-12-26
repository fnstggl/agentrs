# Research state

Update after every substantial iteration. Read `RESEARCH_DIRECTIVE.md` first. Numbers here are from development data (`dev` worlds of the training families) unless stated.
No trained learner has been run on held-out, combination, independent, Crucible or ML-confirmation families (one untrained plumbing check on `wake` is disclosed in `PROTOCOL.md`).

_Last update: 2026-12-26, iteration 3 (trainings still running, see "Next experiment")._

## Where we are

Matched evidence = 220 fresh development worlds, the same 10 stored runs for everyone, mean log share of unexplained query variance over the learning curve (lower is better). Long error = error of whole predicted futures after 10 runs (0 perfect, 1 = nothing acts). Whole episodes = own choice of experiments, score J (0 = perfect).

| Learner | Matched evidence | Long error | Whole episodes J |
|---|---|---|---|
| Engineered, trained strengths, 2,400 steps (the bar) | -1.68 | not on these worlds | -0.41 (66 worlds) |
| `W.solve.s0`: closed-form belief on learned activations with a spread of exponents, from scratch, 2,500 steps | -1.98 | 0.376 | **-0.37** (66 worlds) |
| `W.recall.s0`: the same, learned weighing of remembered runs | -2.02 | 0.359 | running |
| `W.refine.s0`: the same, learned correction of the closed form | **-2.07** | 0.370 | |
| `W.rwm.s0`: recurrent world model, from scratch, same recipe | -1.74 | 0.418 | |
| `W.fast.s0`: learned fast weights, from scratch, same recipe | -1.59 | 0.432 | |
| pilot `solve` (old recipe, 4,200 steps) | -2.10 | 0.43 (88 other worlds) | -0.49 (33 worlds) |

- In whole episodes the neural learner is ahead of the engineered one by 0.039 with an interval of -0.009 to 0.086 over laws: a tie that leans its way, on development data, one seed.
- The two staged learned updates (`recall`, `refine`) each improve on the closed form they start from. The two learners whose whole update is learned from scratch (`rwm`, `fast`) are clearly behind at equal steps. Whether that is the idea or the training is what the adequacy grid `N.train.G.*` and the staged runs `N.train.S.*` have to show.

## What binds (established by controlled replacement, details in `FAILURE_LEDGER.md`)

1. **F8 Precision of the learned activations.** Even perfect one-step choice of experiments leaves 86% of the error area, and more runs stop helping after about six. The spread of exponents lowers the long error by 8%. Still training-limited: 5,000 more steps are running (`N.train.main.solve.s0`).
2. **F9 Old evidence after a law has changed.** `recall` helps in `regime` and `cut`, long error in `regime` still about 1.
3. **F0 Choice of experiments.** Worth about 0.054 of J (privileged one-step planner against random choice); disagreement gets 0.008 of it, mainly because it has nothing to say about the first two runs. A chooser trained on the planner's branches is in preparation (`chooser.py`).
4. **F10 Missing mechanisms.** Growth inside a world, crossed test over four never-practised laws: +0.16, interval -0.02 to 0.48 over laws. All of it comes from `gyro` (+0.64). In `valve` and `release` there was little to gain, in `trail` there was and it was not found.

## Next experiment

1. `N.train.main.solve.s0`, then `main.recall`: does twice the training close the gap in long error?
2. `N.train.SP.*`: is `valve` weak because of the architecture or because laws share capacity?
3. `V.branches.*`, `V.fit`, `V.dev.*`, `X.selector.dev`: learned chooser against fixed rules and planner.
4. Adequacy grid `N.train.G.*`, staged updaters `N.train.S.*`; ladder levels 0-3 with `G.solve.nomem` as memoryless twin.
5. `X.self_improvement.*`, `X.improver.*`: three generations, three strategies, two seeds, equal compute.
6. Freeze (`confirm.py`), then fresh and reserved families, once.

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
