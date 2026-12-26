# Results: does experience teach SWM to choose better experiments? (pilot, complete)

Protocol: `PROTOCOL.md` (frozen 2026-12-25 before any held-out case; selections and two crash fixes recorded as dated amendments before the results they
affect were read). CPU only, $0 (API ledger unchanged at $90.77). **Status:** complete: E2a (training-family selection, exploratory set, confirmation set,
durable learning), E4 on LCBench's recorded runs, and the one-day E0 screen.

## Summary

**Primary measure:** the cost of acquiring an unfamiliar capability (a new circuit output, a new dataset, a new theorem) as a function of previous
experience, separated into four sources of improvement. Negative results are reported with the same weight as positive ones.

| source | what was tested | held-out result | verdict |
|---|---|---|---|
| **K: existing knowledge (starting point)** | E4: schedule training runs on a new dataset using results from k earlier datasets; E2a: keep a circuit's learned rule for its next outputs | E4: portfolio with successive halving beats halving alone by 1.19 [0.42, 2.02] regret points, and a policy at k = 20 beats k = 1 by 5.96 [2.75, 9.62]. E2a: a kept rule gives a starting balanced error of 0.448 instead of 0.5, but learning from new labels is no faster (−0.001 [−0.003, +0.001]); before any label every arm is at 0.5 | **real, and it is the knowledge, not a learned algorithm**: at matched knowledge the learned E4 policy equals the fixed method |
| **S: experiment selection** | E2a: fixed rules (disagreement, probe) and a chooser trained by branching on 26 families, all replayed through the same learner | Fixed disagreement − random: **−0.010 [−0.014, −0.005]** (confirmation), −0.012 (exploratory); **1.18x fewer queries** [1.08, 1.30]. Learned − fixed: **+0.013 [+0.006, +0.023]** (worse); learned with all experience − untrained: +0.016 [+0.007, +0.027] | **fixed active selection helps every learner but greedy DNF; learning to select made new tasks more expensive at every amount of experience. The learned chooser does not advance.** |
| **X: extraction from identical evidence** | E2a: learned weights over five inference methods, versus equal weights and the best single method, on identical query sequences | Learned weights − equal: −0.001 to −0.002; learned weights − best single method (fringe), random sequences: +0.004 [+0.002, +0.008]. Choosing the method on training families (fringe over tree) carries over: −0.007 [−0.012, −0.003] | **negligible as a learned rule**; the transferable part is which fixed learner to use |
| **R: representation discovery** | E2a: fringe, which invents conjunction features inside each task, against tree on identical sequences; a network learning its own features from scratch | Fringe − tree: **−0.007 [−0.012, −0.003]** (better in 38 of 58 families), −0.015 exploratory; predicted 0. Network − fringe: +0.043 [+0.029, +0.060], but active queries help the network more (−0.021 [−0.027, −0.015]) | **the only mechanism besides fixed selection that helped on both held-out sets**; it is within-task, not learned from experience |
| compounding contrast (diagnostic) | E0: a fixed prover with recent neighbours, earlier lemmas, both, or the lemmas the proof actually cites (perfect-memory control) | Positive control 91%, neighbours 10%, interaction −0.02 [−0.13, +0.01] at 10^5 nodes | no compounding; the bottleneck is choosing what to retrieve; setup shelved, research direction continues |

**Decision (registered rule, confirmation set):** the learned chooser must beat the strongest fixed chooser and improve with experience. It improves over
k = 1 (−0.017 [−0.025, −0.009]) but is worse than the fixed chooser (+0.013 [+0.006, +0.023]) and than its own untrained default. **It does not advance.**
**3x milestone:** not reached by any mechanism; the best measured ratio is 1.18x (fixed selection over random queries).

**Recommendation for the next run** (needs a new preregistration and a fresh confirmation set, since these 65 families are now used):

1. **Advance: experience-guided representation discovery with fixed active selection.** Invented features (R1) and fixed disagreement (S1) are the two
   effects that replicated, they combine (fringe with an active fixed chooser is within 0.002 of the best system on both sets; the gains are less than
   additive), and neither yet uses experience. The test that
   matters is whether experience can make *feature invention* cheaper: carry the kinds of features that paid off on earlier circuits into the proposal order
   on new ones, and pick queries that separate candidate features, with the same k = 0 / 1 / 4 / 8 / 16 / all curve and the untrained default as the bar.
2. **Do not rerun the learned chooser as specified.** Its training target is weak (in-sample correlation 0.09 with the measured gain), experience pushed it
   toward one-input changes that carry little information, and more of the same experience only brings it back toward the default. A redesign would need a
   better training signal, not more families.
3. **E4 needs fresh training runs** to turn its knowledge effect into a validated compute saving; that is the one place where spending would be
   informative. The learned scheduling policy itself merits no further run at matched knowledge.
4. **Shelve the learned update rule (X1) and the E0 setup.**

## E2a exploratory set (31 families, cycle 12's test circuits; exploratory evidence)

505 outputs (425 with both classes present at least 8 times among the scoring vectors; 80 sparse outputs reported separately), family-averaged area under
the balanced-error curve over budgets 8 to 2048 (lower is better), 95% intervals from 10,000 bootstrap resamples of families (`e2_exploratory.json`).
Every entry below covers the same 425 outputs; every contrast is paired.

**Experiment selection, reference learner (fringe) fixed:**

| chooser | area | queries to balanced error <= 0.05, relative |
|---|---|---|
| random | 0.198 [0.167, 0.232] | 1.26x the strongest fixed [1.10, 1.45] |
| diverse (c = 32) | 0.195 [0.164, 0.229] | |
| **disagreement (strongest fixed, chosen on training families)** | **0.186 [0.155, 0.220]** | 1 |
| disagreement + one-input changes | 0.188 [0.158, 0.222] | |
| probe (relevant-input search) | 0.187 [0.159, 0.219] | |
| learned chooser, untrained default (k = 0) | 0.187 [0.157, 0.221] | |
| learned chooser, all 26 training families | 0.190 [0.161, 0.223] | 1.11x the strongest fixed (ratio 0.90 [0.80, 1.02]) |

| id | contrast | result | prediction |
|---|---|---|---|
| S1 | disagreement − random | **−0.012 [−0.018, −0.007]**; better in 24 of 30 families | better, −0.02 or more: right sign, smaller |
| S1b | disagreement+ − random | **−0.010 [−0.015, −0.005]** | |
| S2 | probe − random | **−0.010 [−0.016, −0.005]** | about −0.02: right sign, smaller |
| S3 | diverse − random | −0.003 [−0.006, 0.000] | about 0: confirmed |
| **S4** | **learned chooser (k = all) − strongest fixed** | **+0.005 [−0.004, +0.012]**; better in 11 of 30 families | no claim: **no gain** |
| S4b | untrained default − strongest fixed | +0.002 [−0.002, +0.005] | |
| **S5** | **learned k = all − k = 1 (mean of 3 orders)** | **−0.023 [−0.032, −0.015]** | flat: **wrong, but see k = 0** |
| S5 | learned k = all − k = 4 / 8 / 16 | −0.041 [−0.052, −0.029] / −0.026 [−0.034, −0.018] / −0.006 [−0.009, −0.003] | |
| **S5** | **learned k = all − k = 0 (untrained)** | **+0.003 [−0.004, +0.009]** | |
| S5 | order spread (area per family order) at k = 1, 4, 8, 16 | 0.227 / 0.219 / 0.194; 0.237 / 0.212 / 0.244; 0.206 / 0.203 / 0.240; 0.191 / 0.198 / 0.200 | |

**The learned chooser improves with experience only by undoing the damage of too little experience.** Trained on 1 to 8 families it is clearly worse than
its untrained default (disagreement over the same candidates); with all 26 it returns to the default's level and no further. Under replay through a common
learner the result does not change sign: with tree replayed on both, learned minus disagreement is +0.008 [+0.002, +0.014]. The trained scorer moves
choices toward one-input changes of asked vectors (71% of its queries against 38% for disagreement+), which carried less information on unseen families.
Seeds: area per chooser seed 0.186 / 0.186 / 0.187 (disagreement) and 0.190 / 0.191 / 0.190 (learned); S4 per extra seed +0.005 [−0.002, +0.012] and
+0.003 [−0.004, +0.011].

**Selection effect by learner (disagreement − random, identical inference code):** tree −0.016 [−0.022, −0.010], junta −0.015 [−0.026, −0.006],
vote −0.021 [−0.030, −0.014], fringe −0.012 [−0.018, −0.007], network −0.021 [−0.028, −0.014], equal-weight combination −0.015 [−0.022, −0.009];
DNF **+0.038 [+0.020, +0.057]** (worse). Probe − random: tree −0.009 [−0.013, −0.004], junta −0.026 [−0.040, −0.015]. Chosen queries help every learner
here except the greedy DNF learner.

**Extraction from identical evidence and representation:**

| id | contrast | result | prediction |
|---|---|---|---|
| X1 | learned update rule (k = all) − equal weights, random sequences | −0.001 [−0.003, +0.001] | about −0.01: **no gain** |
| X1 | same, disagreement sequences | −0.002 [−0.004, 0.000] | |
| X1 | update rule at k = 1 / 4 / 8 / 16, random sequences | 0.000 / −0.002 / −0.003 / **−0.004 [−0.006, −0.001]** | |
| | learned update rule − fringe alone, random / disagreement sequences | +0.005 [+0.002, +0.009] / +0.001 [−0.004, +0.006] | |
| X2 | best fixed inference (fringe) − tree, random sequences | **−0.015 [−0.030, −0.004]** | gain: confirmed |
| X3 | (junta − tree) on probe minus on random sequences | **−0.018 [−0.032, −0.006]** | below 0: confirmed |
| R1 | fringe (invents conjunction features) − tree, random / disagreement / learned sequences | **−0.015 [−0.030, −0.004]** / −0.011 [−0.025, 0.000] / **−0.014 [−0.031, −0.003]** | about 0: **wrong; invented features help** |
| R2 | learned chooser with fringe − strongest fixed with tree | −0.006 [−0.025, +0.009] | |
| R2 | learned − strongest fixed, both with fringe | +0.005 [−0.004, +0.012] | |
| N1 | network − fringe, random / disagreement sequences | **+0.053 [+0.036, +0.072]** / **+0.044 [+0.030, +0.060]** | network worse: confirmed |
| N1 | network with disagreement − network with random queries | **−0.021 [−0.028, −0.014]** | active helps it less: **wrong; it helps it more** |
| Z | balanced error before any label | 0.5 for every variant | confirmed |

The learned update rule (weights over five inference methods fitted on training families) improves slightly on equal weights at k = 16 but never beats the
single best fixed learner. What does carry over is the choice of inference method itself (fringe, selected on training families, beats tree on unseen ones) and
the features fringe constructs inside each task.

**Acquisition curves** (family-averaged balanced error by number of queries, 425 outputs):

| queries | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|
| random, fringe | 0.411 | 0.370 | 0.280 | 0.203 | 0.150 | 0.112 | 0.096 | 0.084 | 0.073 |
| disagreement, fringe | 0.412 | 0.351 | 0.266 | 0.179 | 0.129 | 0.101 | 0.084 | 0.081 | 0.069 |
| probe, fringe | 0.412 | 0.348 | 0.270 | 0.194 | 0.128 | 0.100 | 0.085 | 0.076 | 0.073 |
| learned untrained, fringe | 0.411 | 0.367 | 0.261 | 0.184 | 0.127 | 0.102 | 0.086 | 0.077 | 0.072 |
| learned k = 26, fringe | 0.412 | 0.362 | 0.264 | 0.179 | 0.137 | 0.105 | 0.094 | 0.083 | 0.078 |
| random, tree | 0.410 | 0.366 | 0.303 | 0.222 | 0.166 | 0.130 | 0.116 | 0.103 | 0.095 |
| random, network | 0.441 | 0.411 | 0.363 | 0.291 | 0.233 | 0.182 | 0.146 | 0.108 | 0.083 |
| disagreement, network | 0.441 | 0.400 | 0.342 | 0.257 | 0.191 | 0.146 | 0.115 | 0.097 | 0.081 |

Outputs reaching balanced error <= 0.05 by 2048 queries: random 69.4%, disagreement 74.1%, learned 68.0%. At 2048 queries: raw accuracy 0.953 / 0.956 /
0.951, exactly right on every scoring vector 55.3% / 57.9% / 53.2%, worst-class recall 0.894 / 0.903 / 0.874. **Sparse outputs** (80): random 0.279
[0.194, 0.362], disagreement 0.291 [0.200, 0.378], probe 0.279, learned 0.295; active choosing does not help when one class is rare.

**Cost and break-even** (strongest fixed against learned chooser): mean queries to balanced error <= 0.05 (censored at 4,096) 1,184 against 1,367, so
the learned chooser costs 183 more labels per new task, plus 296,292 labels, 106,868 branches and 914 CPU seconds of training on the 26 training families;
chooser CPU 0.58 against 0.99 s per task. There is no break-even workload. Cumulative labels after 1,000 new tasks: 1.18 M against 1.66 M.

## E2a confirmation set (65 families cycle 12 never used)

1,001 outputs from MCNC, LGSynth, IWLS93 and EPFL circuits in 65 families. 808 outputs in 58 families have both classes at least 8 times among the scoring
vectors; the 193 sparse outputs are reported separately (`e2_confirmation.json`; per family: `e2_per_family.md`). Every entry covers the same 808 outputs
and every contrast is paired. These circuits are larger and harder than the exploratory ones (areas about 0.30 against 0.19). Three 4-input circuits
(18 outputs, 7 non-sparse, each the only circuit of its family) have no queryable vector; as registered they count with identical results for every arm
(protocol note of 2026-12-26). Without them the network contrasts grow by 0.002 to 0.003, every other contrast moves by at most 0.001, and no interval changes its position
relative to 0 (unregistered sensitivity check, in the JSON).

**Decision rule (registered): the learned chooser does not advance.** It must beat the strongest fixed chooser (interval below 0) **and** improve with
experience (k = all better than k = 1). It improves over k = 1, but it is **worse** than the strongest fixed chooser: S4 = **+0.013 [+0.006, +0.023]**.

| chooser (reference learner fringe) | area | queries to balanced error <= 0.05, relative |
|---|---|---|
| random | 0.306 [0.270, 0.341] | 1.18x the strongest fixed [1.08, 1.30] |
| diverse (c = 32) | 0.305 [0.269, 0.342] | |
| **disagreement (strongest fixed)** | **0.296 [0.260, 0.332]** | 1 |
| disagreement + one-input changes | 0.295 [0.260, 0.331] | |
| probe | 0.296 [0.261, 0.332] | |
| learned chooser, untrained default (k = 0) | 0.294 [0.258, 0.330] | |
| learned chooser, all 26 training families | 0.309 [0.273, 0.345] | 1.20x the strongest fixed (ratio 0.84 [0.72, 0.96]) |

| id | contrast | confirmation | exploratory (for comparison) | prediction |
|---|---|---|---|---|
| S1 | disagreement − random | **−0.010 [−0.014, −0.005]**; better in 36, worse in 19 of 58 families | −0.012 [−0.018, −0.007] | better, −0.02 or more: right sign, half the size |
| S1b | disagreement+ − random | **−0.011 [−0.016, −0.005]** | −0.010 | |
| S2 | probe − random | **−0.009 [−0.014, −0.005]**; better in 40 of 58 families | −0.010 | about −0.02: right sign, smaller |
| S3 | diverse − random | 0.000 [−0.003, +0.002] | −0.003 | about 0: confirmed |
| **S4** | **learned chooser (k = all) − strongest fixed** | **+0.013 [+0.006, +0.023]**; better in 19, worse in 36 of 58 families | +0.005 [−0.004, +0.012] | no claim: **worse** |
| S4b | untrained default − strongest fixed | −0.002 [−0.007, +0.002] | +0.002 | |
| **S5** | **learned k = all − k = 1 (mean of 3 orders)** | **−0.017 [−0.025, −0.009]** | −0.023 | flat: wrong, see k = 0 |
| S5 | learned k = all − k = 4 / 8 / 16 | −0.034 [−0.046, −0.021] / −0.020 [−0.029, −0.010] / −0.005 [−0.010, −0.001] | −0.041 / −0.026 / −0.006 | |
| **S5** | **learned k = all − k = 0 (untrained)** | **+0.016 [+0.007, +0.027]**; better in 20, worse in 35 of 58 families | +0.003 [−0.004, +0.009] | |
| S5 | order spread (area per family order) at k = 1, 4, 8, 16 | 0.338 / 0.339 / 0.302; 0.358 / 0.315 / 0.355; 0.322 / 0.311 / 0.354; 0.313 / 0.310 / 0.320 | | |

**Cost of a new task as a function of experience (the primary question).** Mean area of the learned chooser over the three family orders: 0.294 with no
experience, 0.326 after 1 training family, 0.343 after 4, 0.329 after 8, 0.314 after 16 and 0.309 after all 26. Experience first makes the chooser worse
than its untrained default and then partly repairs the damage; at no amount of experience is a new task cheaper than with no experience. The exploratory
set showed the same shape, with the full chooser back level with the default; on the confirmation set it stays clearly behind. Between 16 and 26 families it
still improves (−0.005 [−0.010, −0.001]), but at that rate it would need several dozen more training families just to reach its own default (rough
extrapolation, no claim). The learned chooser's loss is not an artefact of the predictor: replayed through tree on both, learned minus disagreement is
**+0.016 [+0.009, +0.026]**. It is not chooser noise either: area per chooser seed 0.296 / 0.293 / 0.294 (disagreement) and 0.309 / 0.307 / 0.309
(learned), and S4 for each extra seed is +0.014 [+0.007, +0.022] and +0.015 [+0.006, +0.027]. As on the exploratory set, training moves the chooser
toward one-input changes of vectors already asked (72% of its queries, against 34% for disagreement+ and 35% for the untrained default), and those carry
less information on unseen circuits. The scorer was fitted to a weak signal (in-sample correlation 0.09 with the measured gain of a query).

**Selection effect by learner (disagreement − random, same inference code):** tree −0.013 [−0.018, −0.009], junta −0.013 [−0.019, −0.008],
vote −0.023 [−0.029, −0.017], fringe −0.010 [−0.014, −0.005], network −0.021 [−0.027, −0.015], equal-weight combination −0.014 [−0.018, −0.009], learned
combination −0.015 [−0.020, −0.010]; DNF **+0.042 [+0.027, +0.058]** (worse). Probe − random: tree −0.007 [−0.012, −0.003], junta −0.019 [−0.028, −0.011].
Both reproduce the exploratory pattern: a fixed selection rule helps every learner except greedy DNF.

**Extraction from identical evidence and representation:**

| id | contrast | confirmation | exploratory | prediction |
|---|---|---|---|---|
| X1 | learned update rule (k = all) − equal weights, random / disagreement sequences | −0.001 [−0.003, 0.000] / **−0.002 [−0.003, −0.001]** | −0.001 / −0.002 | about −0.01: **negligible** |
| X1 | update rule at k = 1 / 4 / 8 / 16, random sequences | −0.003 [−0.007, 0.000] / −0.003 [−0.005, −0.001] / −0.003 [−0.005, −0.001] / −0.002 [−0.004, −0.001] | 0.000 / −0.002 / −0.003 / −0.004 | |
| | learned update rule − fringe alone, random / disagreement sequences | **+0.004 [+0.002, +0.008]** / −0.001 [−0.004, +0.004] | +0.005 / +0.001 | |
| X2 | best fixed inference (fringe) − tree, random sequences | **−0.007 [−0.012, −0.003]** | −0.015 | gain: confirmed |
| X3 | (junta − tree) on probe minus on random sequences | **−0.012 [−0.020, −0.004]** | −0.018 | below 0: confirmed |
| R1 | fringe − tree, random / disagreement / learned sequences | **−0.007 [−0.012, −0.003]** / −0.004 [−0.009, 0.000] / **−0.007 [−0.013, −0.002]**; fringe better in 38 of 58 families (random) | −0.015 / −0.011 / −0.014 | about 0: **wrong; invented features help** |
| R2 | learned chooser with fringe − strongest fixed with tree | +0.010 [0.000, +0.020] | −0.006 | |
| R2 | learned − strongest fixed, both with fringe | **+0.013 [+0.006, +0.023]** | +0.005 | |
| N1 | network − fringe, random / disagreement sequences | **+0.043 [+0.029, +0.060]** / **+0.032 [+0.018, +0.049]** | +0.053 / +0.044 | network worse: confirmed |
| N1 | network with disagreement − network with random queries | **−0.021 [−0.027, −0.015]** | −0.021 | active helps it less: **wrong; it helps it more** |
| Z | balanced error before any label | 0.5 for every variant | 0.5 | confirmed |

**Acquisition curves** (family-averaged balanced error by number of queries, 808 outputs):

| queries | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|---|---|
| random, fringe | 0.458 | 0.426 | 0.388 | 0.338 | 0.283 | 0.251 | 0.219 | 0.203 | 0.185 |
| disagreement, fringe | 0.457 | 0.423 | 0.386 | 0.332 | 0.267 | 0.236 | 0.204 | 0.186 | 0.172 |
| probe, fringe | 0.458 | 0.423 | 0.380 | 0.321 | 0.270 | 0.233 | 0.209 | 0.192 | 0.180 |
| learned untrained, fringe | 0.458 | 0.431 | 0.377 | 0.317 | 0.270 | 0.231 | 0.204 | 0.184 | 0.170 |
| learned k = 26, fringe | 0.457 | 0.425 | 0.386 | 0.337 | 0.288 | 0.258 | 0.231 | 0.211 | 0.190 |
| random, tree | 0.460 | 0.425 | 0.392 | 0.338 | 0.287 | 0.259 | 0.236 | 0.218 | 0.202 |
| random, network | 0.467 | 0.453 | 0.432 | 0.396 | 0.357 | 0.313 | 0.277 | 0.239 | 0.209 |
| disagreement, network | 0.466 | 0.449 | 0.416 | 0.366 | 0.318 | 0.279 | 0.244 | 0.217 | 0.198 |

Outputs reaching balanced error <= 0.05 by 2048 queries: random 58.0%, disagreement 62.9%, untrained learned 64.2%, learned k = 26 54.3%. At 2048
queries: raw accuracy 0.863 / 0.865 / 0.858 (random / disagreement / learned k = 26), exactly right on every scoring vector 32.7% / 35.3% / 29.1%,
worst-class recall 0.806 / 0.826 / 0.785. **Sparse outputs** (193): random 0.414 [0.353, 0.467], disagreement 0.410 [0.347, 0.465], probe 0.414, untrained
learned 0.413, learned k = 26 0.419; again no chooser helps when one class is rare.

**Cost and break-even** (strongest fixed against learned chooser): mean queries to balanced error <= 0.05 (censored at 4,096) 1,738 against 2,010, so the
learned chooser costs 271 more labels per new task, on top of its training (296,292 labels, 106,868 branches, 914 CPU seconds). Chooser CPU per task:
random 0.11 s, disagreement 1.4 s, learned 2.0 s, probe 21 s (timings shared the machine with other jobs). There is no break-even workload. Cumulative
labels after 1,000 new tasks: 1.74 M (strongest fixed) against 2.31 M (learned, training included). **Against the 3x milestone:** the best measured ratio
is fixed active selection over random, **1.18x [1.08, 1.30]** fewer queries on the confirmation set (1.26x [1.10, 1.45] exploratory); the learned chooser
needs 1.20x the queries of the strongest fixed one. No mechanism here comes near 3x.

## E2a training families (selection only; not held-out evidence)

980 outputs in 26 families (`e2_training.json`, `e2_selection.json`). Random sequences were replayed through all five inference methods on every output;
the other choosers were replayed through the reference learner on every output, and through the other learners only on the first 74 outputs (4 large
circuits in 2 families) before that replay was narrowed for time. **Correction (2026-12-26):** an earlier version of this section compared those 74 outputs
with random on all 980 and concluded that chosen queries hurt the plain learners; that comparison was not paired and the conclusion was wrong.

| area (fringe, 883 outputs with both classes) | random | diverse | disagreement | disagreement+ | probe |
|---|---|---|---|---|---|
| fringe (reference learner) | 0.214 | 0.210 | **0.203** | 0.208 | 0.207 |
| paired difference from random | | −0.004 [−0.009, +0.001] | **−0.011 [−0.018, −0.005]** | −0.006 [−0.011, 0.000] | −0.007 [−0.013, −0.002] |

On the 74 matched outputs (2 families only, intervals not informative): tree −0.002 (disagreement), −0.013 (probe); junta −0.002, **−0.043** (probe);
DNF **+0.031** (disagreement); vote −0.009. The selections stand: the reference learner was chosen from all five learners on random sequences on all 980
outputs, and the strongest fixed chooser from all choosers with fringe on all 980 outputs, both paired.

- **Durable learning** (3,330 pairs on training families): keeping the learned rule of an output as a feature for the circuit's next outputs changes their
  area by −0.001 [−0.003, +0.001]; keeping its raw observations at matched memory by +0.001 [0.000, +0.002]; rule minus observations −0.002 [−0.004, 0.000].
  As a **starting point** before any label, a kept rule predicts the next output with balanced error 0.448 [0.417, 0.468] against 0.5 for a constant;
  kept observations give 0.497. Experience improves the starting point a little and the learning from new labels not at all (`e2_durable.json`).
- **Cost of training the learned chooser** (all 26 families): 848 states, 106,868 branches, 296,292 labels, 914 CPU seconds; the scorer's in-sample
  correlation with the measured gain of a query is only 0.09 (`e2_learned_components.json`).

## E4 (part): research decisions on recorded training runs (LCBench)

15 held-out datasets, 5 repetitions, test-regret area in accuracy points (mean over budgets of 0.25 to 16 median full runs; lower is better). Selection on the
20 training datasets chose portfolio with successive halving as the strongest fixed method.

| test-regret area | datasets held out | datasets and configurations held out |
|---|---|---|
| successive halving (no history) | 4.95 | 4.94 |
| portfolio, k = 20 prior datasets | 4.38 | **2.27** |
| portfolio with successive halving, k = 20 (strongest fixed, chosen on training data) | 3.75 | 3.51 |
| learned policy, curves only, k = 20 | **3.57** | 3.39 |
| learned policy, untrained default (k = 0) | 13.39 | 12.75 |

| id | contrast (points, 95% interval over datasets) | datasets held out | configurations held out too |
|---|---|---|---|
| L1 | portfolio with halving − halving | **−1.19 [−2.02, −0.42]** | **−1.43 [−2.57, −0.52]** |
| L2 | learned policy (curves) − strongest fixed | −0.18 [−1.19, +0.78], no claim | −0.12 [−1.20, +0.83], no claim |
| L3 | + gradient summaries − curves | +0.14 [−0.02, +0.34] | −0.05 [−0.11, +0.00] |
| L3 | shuffled summaries − curves (control) | +0.04 [−0.03, +0.15] | +0.01 [−0.03, +0.06] |
| L3 | masked summaries − curves (control) | 0.00 | 0.00 |
| L4 | policy k = 20 − k = 1 (mean of 3 orders) | **−5.96 [−9.62, −2.75]** | **−3.20 [−4.75, −1.86]** |
| L4 | policy k = 20 − k = 16 | −0.02 [−0.37, +0.30] | −0.04 [−0.19, +0.12] |

**What carried the gain: existing knowledge, not the policy.** The policy improves strongly with experience, but so does the fixed method that reads the same
prior datasets. At matched knowledge (same k), the learned policy minus portfolio with halving is −0.45 [−1.88, +1.08] at k = 1, **+1.88 [+1.05, +2.75]** at k = 4,
**+0.92 [+0.23, +1.65]** at k = 8, −0.17 [−0.92, +0.62] at k = 16 and −0.18 [−1.19, +0.78] at k = 20 (datasets held out; `e4_matched_knowledge.json`). The
policy is better than the fixed methods at the smallest budgets (5.1 against 5.9 points at 0.25 of a full run) and worse at the largest (1.9 against 1.3).
With configurations held out, a hyperparameter model fitted on the training half orders unseen configurations well enough that plain portfolio training is
best (2.27), better than the method selected on training data (+1.24 [+0.52, +2.04] for portfolio with halving). Gradient summaries add nothing that the
curves do not already carry. The selector's own CPU is 0.1 to 0.3 s per episode, negligible beside the runs it schedules (median full run 46 to 1,922 s).
No fresh training runs were possible here, so none of this is a validated compute saving.

## E0 (diagnostic): a fixed proof searcher on Metamath propositional calculus

200 target theorems in 10 sections, axioms and definitions always available, every unification attempt counted as a node.

| solved | neither | R (4 neighbours) | E (32 earlier lemmas) | both | positive control (the lemmas its proof cites) |
|---|---|---|---|---|---|
| 10^3 nodes | 0% | 4.5% | 0% | 4.5% | 82% |
| 10^4 nodes | 0% | 6.5% | 0% | 7.0% | 88% |
| 10^5 nodes | 0% | 10% | 0% | 8.0% | 91% |

- **Interaction** [solved(both) − solved(E)] − [solved(R) − solved(neither)]: 0.00 [−0.03, +0.01], +0.005 [−0.05, +0.02] and −0.02 [−0.13, +0.01] at the three
  budgets. Targets solved only with both: 1, 4 and 4.
- **The searcher can use relevant lemmas** (positive control 82 to 91%), but neither recency nor random earlier lemmas supply them, and 32 extra lemmas slow the search
  (both solves fewer than R alone at 10^5). The bottleneck in this setup is retrieving the right lemmas, not combining them. This setup is shelved, as the
  brief provides; the gap between 10% (neighbours) and 91% (the right lemmas) is the value of choosing what to retrieve, which is the same question as E2.

## Audit of the cycle-12 circuit case builder and solver (required by the brief)

`src/swm2/sl/setlearn.py`, `solve()`: the search callback `hit()` accepted a candidate only if it fit the visible labels **and** the feedback labels, and
kept searching otherwise. Every candidate that fit the visible labels was therefore checked against the feedback labels at no cost, so in cycle 12 the
feedback labels acted as extra training labels. All arms used the same solver, so cycle 12's paired contrasts (memory against no memory, the compounding
contrast, the perfect-memory control) are not biased by it, but its absolute solve counts are inflated. The E2a code does not reuse this solver. Its
choosers and learners see only the labels of the vectors they asked for; scoring vectors are never queryable, and a test flips every unrevealed label and
checks that no query and no prediction changes (`tests/swm2/al/test_al.py`, all six choosers and all six learners).

## Not available locally ($0, CPU only)

- **Fresh training runs** for LCBench: the replay can only schedule runs that were logged, so no LCBench result here is a validated compute saving.
- **Paid model calls, rented machines, a GPU, a pretrained teacher and leaderboard submissions:** none used (the API ledger is unchanged at $90.77).
- **Games and E3 (compute frontier against standard training):** deferred, as the brief allows.
- **Metamath beyond propositional calculus:** not attempted in the one-day screen.
- **New circuit families:** the confirmation set uses public archives already on disk; no new benchmark was generated.

## Reproduce

Data (public): LCBench `data_2k.zip` from [figshare](https://figshare.com/articles/dataset/LCBench/11604705) into `/home/user/carc/lcbench/raw`, converted with
`python -I lc_convert.py data_2k.zip /home/user/carc/lcbench/npz`; `metamath.zip` from [metamath.org](https://us.metamath.org/downloads/) (set.mm);
circuit archives from the [CTU benchmark collection](https://ddd.fit.cvut.cz/www/prj/Benchmarks/) into `/home/user/carc/cand/mcnc`. Raw data and run logs
stay outside the repository (`/home/user/carc/eff`). From `swm/experiments/swm3/efficiency`, with `OPENBLAS_NUM_THREADS=1`:

```bash
python e2_data.py
python e2_active.py seq --set training --choosers random diverse32 diverse512 disagreement disagreement+ probe
python e2_active.py replay --set training --sources random --kinds tree dnf junta vote fringe
python e2_active.py replay --set training --sources diverse32 diverse512 disagreement disagreement+ probe --kinds REF
python e2_active.py select
python e2_active.py train
python e2_active.py durable
python e2_active.py seq --set exploratory --choosers random diverseC disagreement disagreement+ probe learned
python e2_active.py replay --set exploratory --sources random diverseC disagreement disagreement+ probe learned --kinds REF
python e2_active.py replay --set exploratory --sources random disagreement --kinds tree dnf junta vote fringe mlp combo:0 combo:1:0 combo:4:0 combo:8:0 combo:16:0 combo:26:0
python e2_active.py replay --set exploratory --sources learned:26:0 --kinds tree fringe
python e2_active.py replay --set exploratory --sources probe --kinds junta tree
python e2_active.py seq --set exploratory --choosers disagreement@1 disagreement@2 learned:26:0@1 learned:26:0@2
python e2_active.py replay --set exploratory --sources disagreement@1 disagreement@2 learned:26:0@1 learned:26:0@2 --kinds REF
python e2_active.py report --set exploratory
```

The confirmation set runs the same commands with `--set confirmation`; `python e2_active.py families` then writes the paired per-family table. LCBench: `python e4_lcbench.py train`, `select`, `run --split datasets`,
`run --split configs`, `report`. Metamath: `python e0_metamath.py design`, `run`, `report`. Tests: `pytest tests/swm2/al`. All jobs append to resumable
JSONL files and can be restarted after an interruption.
