# Failure ledger

One entry per failure that matters: observed failure, competing explanations, distinguishing experiment, result, likely cause, remaining uncertainty, modification, outcome.
An entry is closed only when a distinguishing experiment has run.

## F0. The learned probe selector does not beat disagreement per price (cause found: a one-step chooser can gain about 0.05; a learned chooser is being trained)
- **Observed:** 77 fresh training-family worlds, engineered learner with trained strengths. J: disagreement/price -0.460, learned selector -0.464 (difference -0.003 +- 0.006). Random -0.499, fixed -0.494.
- **Explanations:** (a) the updater leaves little for a better choice to gain; (b) the value target is too noisy (rank quality only 0.20-0.29 on held states); (c) the selector sees too little of the belief state; (d) undertrained.
- **Known defect:** horizon-3 targets divided by the first probe's price only, which rewarded cheap probes. Fixed in `meta.py`; the horizon-3 branches must be regenerated before any conclusion about longer horizons.
- **Distinguishing experiment (`P.W.solve.s0.*`, 66 development worlds, neural learner):** a privileged planner that tries 12 candidates in the true world before every step and judges them on questions of its own. J: planner -0.327, disagreement -0.373, fixed -0.379, random -0.381. Planner minus random +0.054 (0.043 to 0.067), disagreement minus random +0.008 (-0.000 to 0.015). Most of the planner's advantage is in the first two units of budget (error 0.38 against 0.48 after one, 0.28 against 0.39 after two); it shrinks to about 0.03 at the end.
- **Cause:** both. Choice is worth something and disagreement gets about 15% of it. But with perfect one-step choice 86% of the remaining error area (0.327 of 0.381) is still there, so choice alone cannot make this a much better learner. Two-step foresight is untested, so this is a bound for one-step choosers only.
- **Correction (2026-12-26):** an earlier version of this entry said better learning from the same runs was worth "about 0.1-0.2" of J. No experiment measured that; the sentence is withdrawn.
- **Next:** a chooser trained on the planner's branches in training worlds (`chooser.py`), which also sees the first step, where disagreement has nothing to say.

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
- **Update:** the old recipe also fails on the three-stage version `chain` on all three seeds (delayed credit 56-62%, immediate credit 56-62%, random choice 55-56%).
- **Remaining:** the scaffold test (`C.scaffold.*`) on three seeds of `finder` and `chain`.

## F5. Learners that beat the baseline at one-step prediction lose badly in whole episodes (closed for the cause; remedy continues in F8)
- **Observed (2026-12-25, 22 development worlds):** the fast-weight learner beats the engineered learner on matched evidence (-1.90 against -1.68, one-step share of unexplained variance) but its episode score J is -0.72 against -0.40. Its long-prediction error stays near 0.8 however many probes it makes, while the engineered learner goes from 1.0 to 0.30.
- **Why it matters:** all neural training so far optimised a quantity that is not the one the learner is judged by. The matched-evidence table alone would have been a misleading success.
- **Explanations:** (a) training never let the learner live with its own predictions, so small errors and hidden states run away; (b) the judge starts from states outside the learner's experience; (c) the beliefs themselves are too poor; (d) the simulator step (hidden state on predicted inputs) is wrong.
- **Evidence so far:** on queries drawn exactly like the training runs the whole-future error of the fast learner is also 0.56-0.67 (median), so (b) is not the main cause. (d) is excluded by the test that a teacher-forced and an unrolled first step agree. The closed-form learner has half that error (0.31), so (c) contributes.
- **Distinguishing experiment (`N.train.H.*`, seed 0, 220 development worlds):** 600 more steps from the same checkpoint with the error of whole predicted futures in the loss, against the same 600 steps without it. Log ratio of the long error: fast weights -0.23 (-0.29 to -0.17), closed form -0.06 (-0.08 to -0.04). One-step scores hardly change (fast -1.89 against -1.94, closed form -2.10 against -2.11).
- **Cause:** (a) is real and large for the fast-weight learner, small for the closed-form one. What is left is concentrated in laws that depend on distance (`power`, `screened`, `regime`); see F8.
- **Kept:** whole futures are part of the training loss from now on, and every record stores the long error next to the one-step score.

## F6. The comparison with the engineered learner paired different worlds (closed: evaluation defect, found before any claim used it)
- **Observed:** neural curves were stored sorted by world size, the engineered ones in storage order; the paired difference in the audit mixed worlds.
- **Change:** `neural.curves` returns stored order, records carry `order`, the audit refuses to pair records whose family lists differ. Test `test_curves_keep_the_stored_order`. The four pilot records were re-evaluated from their checkpoints.

## F7. A belief depended on the size of other worlds in the same batch (closed: implementation defect)
- **Observed:** the shared system of the closed-form belief was averaged over the padded entity count, so the effective strength of its prior changed by up to N_max/N with the batch. Predictions moved by up to 0.7% of the variance.
- **Change:** average over the world's own entities; the same in `tied`. Runs `*_a` were trained with the defect (their final scores were recomputed without it and are unchanged to two decimals).

## F8. Laws that depend on distance are learned imprecisely, whatever the evidence (cause found, remedy works in part)
- **Observed:** `power` worlds, random experiments: the long error of the closed-form learner is 0.40 / 0.44 / 0.41 after 6 / 14 / 40 runs, the engineered learner reaches 0.19 / 0.15 / 0.14.
- **Explanations:** (a) too little evidence; (b) no averaging over what is uncertain (the engineered learner mixes several hypotheses); (c) the learned activations cannot express the law precisely enough; (d) the loss does not see the error that matters.
- **Controlled replacement:** 40 runs instead of 10 do not help, so (a) is out. Averaging over 12 resampled beliefs gives 0.39 at 40 runs, and the engineered learner without its mixture is as good as with it, so (b) is out. The same architecture trained on this law alone still has 0.33 against 0.20 in episodes, so it is not a conflict between laws.
- **Where the error sits:** forces close to another body carry nearly all the variance. In `power` and `screened` 20-40% of the force at distances 0.5-2 is unexplained, and bodies spend about 60% of their time there. A loss that weighs errors relative to the local force changes this only a little (0.38 against 0.40).
- **Representation:** activations that may be products of powers of the sizes involved. Added at zero effect to a trained network they gave nothing (`N.train.M.logs`, -0.002). Started from scratch with a spread of exponents they gave, on `power` alone at 500 steps, -2.68 against -1.99 and a long error of 0.35 against 0.50. The specialist trained about ten times longer had -2.99 and 0.40.
- **Cause:** (c), and more exactly the starting point: exponents near -2 are out of reach of a few hundred small steps from zero. The null result of `M.logs` was an optimisation failure, not evidence against the idea.
- **Full training from scratch (2,500 steps, all laws, seed 0):** with the spread -1.98 and long error 0.376 after 10 runs, without it -1.93 and 0.416; log ratio of the long error -0.084 (-0.125 to -0.046). `power` 0.34 against 0.43. In whole episodes (33 worlds) J -0.388 against -0.405 for the engineered learner, the first tie; interval -0.041 to +0.068.
- **Remaining:** second seed; training was still improving; `contact` got worse (0.32 against 0.21 for the engineered learner at the end of the episodes).

## F9. The learner does not let go of evidence that a changed law has made false (cause found, mechanism works in part)
- **Observed:** `regime` worlds, score after 10 runs -1.49 against -2.78 with 10 runs from after the change only. Noise-free instruments change nothing (-1.50), so the instruments are not the limit.
- **Correction:** that bound was unfair: it gave the learner 10 runs under the new law, the learner itself has about 3.5 of them by then. The fair privileged bound keeps the same 10 runs and drops those from before the change: `regime` -1.73 to -2.62, `cut` -1.64 to -1.74 (20 development worlds each).
- **Mechanism tried:** `recall`: the learner remembers what each run said and learns to weigh remembered runs by how well they agree with the present belief and with the newest runs.
- **First result (800 steps in the ordinary mixture):** -0.05 on both laws, weight of old runs 0.76 against 0.90.
- **Explanations:** (a) the weighing network started where its output is saturated; (b) disagreement between runs does not reveal the change; (c) too little practice with changing laws.
- **Controlled tests:** a five times larger rate alone changes little (0.73 against 0.86), so (a) is not enough. A logistic readout of exactly the inputs of the weighing network finds the old runs in fresh worlds with AUC 0.98 (`regime`) and 0.87 (`cut`) even without their age, so (b) is out. Practice on two changing and two stable laws, 300 steps: `regime` -2.21, `cut` -1.87 after 10 runs, weights 0.49 against 0.88. So (c).
- **Reading:** the learned weighing closes about half of the gap to the privileged bound in `regime` and is better than dropping all old evidence in `cut`, where the old runs still say something about the links that were not cut.
- **Did not matter:** telling the network in training which runs were made under the old law (`hint`): same result (-2.22, -1.88).
- **Remaining:** one seed; whether trust in stable worlds (0.7-0.8 instead of 1) costs anything.

## F10. Growing features inside a world hurts when evidence is scarce (open)
- **Observed (learner that never practised `gyro`, `trail`, `valve`, `release`; 12 worlds each, mean log share of unexplained variance):** following the error on left-out own runs helps after 10 runs in `gyro` (-1.47 against -1.14 frozen) and `valve` (-1.17 against -0.99), and hurts after 3 runs in `gyro`, `release` and `trail`. It beats growth on fitting error and on an unrelated world's runs in all four laws after 10 runs, so the gain comes from this world's evidence.
- **Explanations:** (a) three runs give a left-out error that is too noisy to follow; (b) all features move, also those that were right; (c) the step size is not matched to the evidence.
- **Second version (`grow2`):** only new activations grow, the old ones stay, and the newest run, not used for growing, decides whether they are adopted. `gyro` (4 worlds): -1.71 against -0.99 after 10 runs, -0.76 when grown on an unrelated world. But `valve` (-0.90 against -0.97) and `release` (-1.54 against -2.00) still get worse, so (b) was only part of the cause and one run is a weak judge.
- **Third version (learned start):** where new activations start, and how strongly they are held back, is learned over 400 episodes of growing in `gyro` and `valve` worlds. Fresh worlds, after 4 / 6 / 10 runs: `gyro` -1.83 / -2.04 / -2.35 against -1.12 / -1.19 / -1.31 frozen (8 worlds); `valve` no gain. On the two laws outside that practice growth no longer hurts (`trail` -2.21 against -2.22, `release` -1.95 against -1.95) and does not help.
- **Crossed test:** the start learned on `trail` and `release` was then used in `gyro`, which neither it nor the learner had ever seen: -1.53 / -1.81 / -1.95 against -1.12 / -1.19 / -1.31 frozen, while growing on an unrelated world's runs gives -1.16 / -1.17 / -1.39 (8 worlds). Here the gain comes from the runs of the world itself.
- **Larger test (`F2.grow.*`, 20 development worlds per law, gain in log error over frozen after 10 runs):** `gyro` +0.79 (0.48 to 1.13) with the start from `gyro`+`valve`, +0.64 (0.40 to 0.89) with the start from `trail`+`release`, +0.58 (0.32 to 0.86) from a random start. Against growing on an unrelated world's runs: +0.42, +0.59, +0.60, all intervals above 0. `valve`, `release`, `trail`: between -0.04 and +0.06 with a learned start, so nothing gained; from a random start `valve` is harmed (-0.19, -0.40 to -0.06).
- **Reading:** one missing mechanism without hidden state (`gyro`) can be built from 4-10 runs. The learned start mainly removes the harm in the other laws; it is not what makes `gyro` work. The other three laws gain nothing. This is one law of one kind, so "learns new representations" is not shown in general.
- **Was there anything to gain? (practised learner minus never-practised learner, after 10 runs, same worlds):** `gyro` 1.24 to 1.45, `trail` 0.48 to 0.76, `valve` 0.20 to 0.39, `release` 0.16 to 0.38. The never-practised learner also had less training (1,600 steps against 2,500 to 4,200), and in `power`, which both practised, that alone gives 0.26 to 0.63. So for `valve` and `release` the test could hardly have shown a gain, and "hidden state is the obstacle" (an earlier note here) does not follow. `trail` had room and growth did not use it. Growth gets roughly half of what practice gives in `gyro`.
- **Distinguishing experiment (next):** a specialist trained only on `valve`. If it also stays near -1.4, the activations cannot express the law (architecture); if it goes far below, it is the sharing of capacity between laws or too little training.
- **Limit:** with the start learned on `gyro` itself, growing on an unrelated world's runs also helps in `gyro` (-1.75 against -1.31). Part of the gain is knowledge about `gyro` stored in the start, only the rest is learned inside the world.

## F11. Laws whose hidden state switches an interaction on and off are learned badly even with practice (open)
- **Observed:** `valve` is the worst practised law without a change of law: score -1.04 (`W.solve.s0`), long error 0.30.
- **Is it shared capacity or too little training?** A specialist that practises only `valve` for 800 steps reaches -1.39 (long error 0.26) and then stops improving; its score on its own training worlds is the same (log error after 10 runs -1.44 against -1.49 on fresh worlds). So neither sharing nor overfitting explains most of it. This reading was written down (in F10) before the run.
- **Explanations:** (a) the hidden state enters the prediction only as an extra summand, while a valve multiplies the present difference by the state; (b) eight hidden values are too few for thresholds that differ from world to world; (c) the state is observed too coarsely (one measurement per step, the valve switches in between).
- **Distinguishing experiments (running, same steps, `N.train.SP.*`):** `touch` = present activations are multiplied by a learned function of the hidden state (a); `mem16` = twice the hidden values (b). If neither helps, (c) is next.
