# Failure ledger

One entry per failure that matters: observed failure, competing explanations, distinguishing experiment, result, likely cause, remaining uncertainty, modification, outcome.
An entry is closed only when a distinguishing experiment has run.

## F0. The learned probe selector does not beat disagreement per price (closed as "no gain shown", cause open)
- **Observed:** 77 fresh training-family worlds, engineered learner with trained strengths. J: disagreement/price -0.460, learned selector -0.464 (difference -0.003 +- 0.006). Random -0.499, fixed -0.494.
- **Explanations:** (a) the updater leaves little for a better choice to gain; (b) the value target is too noisy (rank quality only 0.20-0.29 on held states); (c) the selector sees too little of the belief state; (d) undertrained.
- **Known defect:** horizon-3 targets divided by the first probe's price only, which rewarded cheap probes. Fixed in `meta.py`; the horizon-3 branches must be regenerated before any conclusion about longer horizons.
- **Distinguishing experiment (open):** privileged one-step and three-step planners as an upper bound on what any selector could gain with this updater.

## F1. Neural learners leave hidden-state families unexplained on a tiny training set (open)
- **Observed:** 8 worlds, about 260 steps. Unexplained share after all runs, by learner solve / sie / fast / rwm: `trail` 0.75 / 0.80 / 1.06 / 0.93, `regime` 0.50 / 0.67 / 0.79 / 0.68, `valve` 0.40 / 0.44 / 0.36 / 0.46. The other five families: 0.02-0.34.
- **Explanations:** (a) too few steps; (b) the per-relation memory cannot represent the hidden variable; (c) the memory can, but its gradient is too weak because it is a small part of the loss; (d) for `regime`, evidence from before the change contaminates the belief; (e) these worlds have few usable queries, so the metric is dominated by noise.
- **Distinguishing experiments:** longer runs on the same 8 worlds (a); larger memory and slower gates (b); a hand-made hidden-state feature given to the learner (b against c); evidence from after the change only (d); the score of the true law on the same queries (e).
