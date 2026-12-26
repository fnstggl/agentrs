# Research state

Update after every substantial iteration. Read `RESEARCH_DIRECTIVE.md` first. Numbers here are from development data (`dev` worlds of the training families) unless stated.
No trained learner has been run on held-out, combination, independent, Crucible or ML-confirmation families (one untrained plumbing check on `wake` is disclosed in `PROTOCOL.md`).

_Last update: 2026-12-26, iteration 2._

## Where we are

Matched evidence = 220 fresh development worlds, the same 10 stored runs for everyone, mean log share of unexplained query variance over the learning curve. Whole episodes = own choice of experiments, score J (0 = perfect, -1 = no knowledge).

| Learner | Matched evidence | Whole episodes J (33 worlds) |
|---|---|---|
| Engineered, trained strengths, 2,400 steps (the bar) | -1.68 | **-0.41** |
| `solve` closed-form belief on learned activations | -2.10 | -0.49 |
| the same, 600 more steps with whole predicted futures in the loss | -2.10 | -0.45 |
| `sie` learned message passing | -1.95 | |
| `fast` learned fast weights | -1.90 | -0.72 (22 worlds) |
| `rwm` recurrent world model | -1.85 | |

- All neural learners beat the engineered one at one-step prediction from the same evidence and **none beats it in whole episodes**. The engineered learner owns a hand-written library that contains the exact distance laws of the training families.
- The two styles are complementary: the closed form is best in motion worlds, the recurrent model in most level worlds (`valve`, `store`, `cut`, `release`).
- One seed each, development data, so nothing here is a claim.

## What binds (established by controlled replacement, details in `FAILURE_LEDGER.md`)

1. **F8 Precision of the learned activations in distance laws.** Not evidence, not uncertainty. Activations with a spread of exponents learn `power` about ten times faster. Full training running (`N.train.W.*`).
2. **F9 Old evidence after a law has changed.** Learned weighing of remembered runs (`recall`) closes about half of the gap to a privileged learner that knows when the law changed.
3. **F5 One-step training.** Whole futures in the loss: long error -21% for fast weights, -6% for the closed form.
4. **F10 Missing mechanisms.** New activations grown inside a world, adopted only if they predict a run they were not grown from, with a start learned across worlds: large gain in `gyro`, none in `valve`, `trail`, `release`.

## Next experiment

1. Read `N.train.W.solve.s0` against `N.train.W.old.s0`; then `W.recall`, `W.refine`, `W.rwm`, `W.fast`, two seeds.
2. Whole episodes with random, fixed, disagreement and privileged choice of experiments (`P.*`): is choice worth learning in these worlds?
3. Adequacy grid, ladder levels 0-3, novelty by type, evidence dependence on the best learners.
4. Self-improvement loop (`rsi.py`) from the best learner, three rounds, equal compute.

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
