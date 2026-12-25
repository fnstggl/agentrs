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

## F2. The chooser trained on delayed credit still reads first (closed: undertrained selector)
- **Observed:** SCAN/READ, seed 0, belief trained for 1,500 steps, selector with 20 branch batches and 600 steps per round: 75.8% (best fixed sequence 75%, optimum 100%). It never scanned first although its credit reached the last experiment.
- **Explanations:** (a) the belief cannot combine SCAN with the following READ; (b) the selector does not learn which READ follows which SCAN; (c) delayed credit is computed wrongly.
- **Controlled replacement:** SCAN forced first, then the perfect READ: belief 100% right, so (a) is out. The selector's own second choice was right in 50-100% of cases depending on training. Its value for SCAN rose 0.16, 0.30, 0.50 with more training, against a constant 0.25 for READ (the exact values are 0.50 and 0.25), so (c) is out.
- **Cause:** (b), too little branch data and too few steps. SCAN only looks valuable once the second choice is already good, so an undertrained second step hides the value of the first.
- **Change:** 60 branch batches and 2,000 steps per round. **Outcome:** SCAN first, 100%. Immediate credit and random continuation stay at 75% as predicted by the exact table.
- **Remaining:** one seed so far; three seeds and two continuous versions are running.

## F3. The recurrent updater reacts to every surprise in the same way (closed: undertrained)
- **Observed:** diagnostic E after 400 steps: the belief moved by 0.49 / 0.43 / 0.43 of an identical surprise after histories with persistent jumps / false readings / delayed effects.
- **Explanations:** (a) undertrained; (b) the state cannot hold which kind of world it is in.
- **Experiment:** the same network for 2,500 steps: 1.01 / 0.06 / 0.00. Error 0.068 / 0.060 / 0.240 against 0.131 / 0.125 / 0.386 for the best shared forgetting rate.
- **Cause:** (a). The network learns to read the kind of world from the past and changes its update accordingly, which no single forgetting rate can do.

## F4. Delayed credit fails again when preparation is one option among many (open until three seeds are in)
- **Observed:** continuous version `finder` (a scan or a probe anywhere on a line): 75% like immediate credit, no scan first, in the recipe that solves SCAN/READ. Trained from scratch it found the scan once (97%) and lost it again.
- **First hypothesis (wrong):** the chooser's practice is in the wrong order or unbalanced. In a test where the *belief* had also been trained on balanced experiments, all four orders and balances reached 99%, so this did not isolate the cause.
- **Controlled replacement (seed 0):** belief trained on all options alike or on all experiment types alike, crossed with the chooser recipe. With perfect choices both beliefs are 100% right. Unbalanced belief: old recipe 75.6%, more branches 73.4%, last decision first with balanced types 98.8%. Balanced belief: 99.2% with every recipe.
- **Likely cause:** scanning is 1 of 17 options, so what comes after a scan is hardly practised, by the belief or by the chooser. The measured value of the scan is the value of an incompetent continuation. Either balance removes the limit.
- **Principle to carry over:** practise experiment types equally often, and train late decisions before early ones.
- **Remaining:** seeds 1 and 2, and the three-stage version `chain`.
