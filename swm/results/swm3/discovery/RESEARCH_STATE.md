# Research state

Update after every substantial iteration. Read `RESEARCH_DIRECTIVE.md` first. Numbers here are from development data (`dev` worlds of the training families) unless stated.
No trained learner has been run on held-out, combination, independent, Crucible or ML-confirmation families (one untrained plumbing check on `wake` is disclosed in `PROTOCOL.md`).

_Last update: 2026-12-25, iteration 1._

## Where we are

- **Strongest learner so far:** the *engineered* learner (typed term library, trained per-term prior strengths `updaters.py` kind `net`, probe choice by hypothesis disagreement per price). It is a strong baseline in the sense of the directive, not the contribution.
- **Matched-evidence bar** (220 fresh worlds, 10 stored runs, mean log share of unexplained query variance over the learning curve, lower is better): ridge -1.129, empirical Bayes -1.293, trained strengths **-1.503**.
- **Neural learners** (`neural.py`): `solve` (reference), `sie` (structured inference), `fast` (learned fast weights), `rwm` (recurrent world model). First long training runs in progress. Nothing about them is interpretable yet.
- **Level 0 (fit a small set):** 8 worlds, about 260 steps: solve -1.45, sie -1.57, fast -1.51, rwm -1.23, all from about 0. All four learn, but `trail`, `regime` and `valve` stay above 0.4 unexplained. Level 0 is therefore **not yet passed**.

## Current bottleneck (hypothesis, not established)

The learned activations may not represent slow hidden state (`trail`, `regime`) after so few steps. Competing explanations are in `FAILURE_LEDGER.md` F1.

## Next experiment

1. Finish the four first training runs, read learning curves, classify each as converged or training-limited.
2. Settle F1 by controlled replacement (more steps, larger memory, privileged features).
3. Learning curves over 16...16,384 worlds, widths 16/64/128, several learning rates.
4. Competence ladder and diagnostics A-F on the trained learners.

## Resume

`$P` is a Python 3.13 with numpy, scipy, scikit-learn, torch (CPU), numba, statsmodels, matplotlib and pytest. Run from `swm/` with `PYTHONPATH=src`, one thread per process.

```bash
PYTHONPATH=src $P -m pytest -q tests/swm2/discovery
```

Training episodes come from `swm2.discovery.episodes.episode`, training from `swm2.discovery.neural.train`. Checkpoints live in `artifacts/` (ignored by git, so they vanish with the container; every one can be regenerated from its seed).
