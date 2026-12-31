# Independent training replay for the paired scorer

From the evidence directory, use an empty destination for the practice archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m intervals.paired_archive unpack practice intervals/.cache/practice-public
python -B -m unittest intervals.review.test_joint_check
python -B -m intervals.review.joint_check intervals/.cache/practice-public | cmp - intervals/review/joint_check.json
```

## Information given to the model

The [feature reader](joint_features.py) constructs its own 105 short expressions in the documented ordering. It uses the saved parent, two edit sites and two lists of 16 expressions from each investigation. The corresponding proposal search is an input to this replay. The lesson audit separately tests how the lists were chosen. Here the only measurement data crossing the feature boundary are the first 16 logs and their signed replies. The scorer receives no future inputs, future replies, true operator, device law or task index. The investigation index regenerates public random inputs and determines the control permutation outside the model.

One parent and 32 single substitutions supply all 83 inputs per candidate. There are 14 static and 18 measured statistics per single edit. The other 19 describe the additive prediction and coincidences of the two unsigned changes relative to the parent. In particular, the additive proposal refits orientation using both errors on the paid observations. It does not execute the two substitutions together. The two measured single trajectories can themselves contain information about what a joint action would do.

All models share the outcome-dependent candidate lists and wiring. Blind still receives the static features of the chosen alternatives. Separate sums two network evaluations, each limited to one 32-field site, so its logits are additive across the two edited choices. Neither control removes information conveyed upstream through proposal selection. Joint training matches the committed data using only the listed information. This is a check of functional sufficiency and data flow, with no assurance of external process isolation.

## Independent targets and updates

After features are fixed, a separate path executes every combination. For each, it chooses the smaller signed residual over the first 128 ticks with positive ties, locks the sign, then tests the next 128 ticks. Writing h and t for the two **counts**, the target logit is (h + 4t) / 16. Terminals enter h as well as t. A fresh within-investigation shuffle preserves the target multiset. No new host interactions or charges are needed.

The [driver](joint_check.py) builds its own network and loss. It shares the CPU PyTorch runtime, seeded linear layers, SiLU, gradient clipping and Adam primitives. It checks model hashes, feature and label digests, loss and pre-clipping norm on every block. The live model and optimizer are serialized and restored after block 50. All recorded live and uninterrupted steps must agree. The driver verifies inactive gradients at every step and final inactive weights for Blind and Separate. Local snapshots and terminal optimizer states are checked when present. The public archive contains commitments and logs only.

The [fixtures](test_joint_check.py) forbid joint execution during feature generation, perturb future data, verify selected teacher forecasts with a different accumulation formula, check blind and separate invariances and compare a finite difference with a gradient through a joint statistic.

## Findings and limits

All 500 blocks and 10,000 investigations matched, including 1,296 zero-loss parents. The independent calculation reproduced 320,000 single-edit trajectories and 2,560,000 signed joint forecasts, their paid costs, fresh credits and shuffled targets. All targets were nonconstant within their slates. Every shuffle changed at least one position. All 2,500 logged step records across five histories matched a replay of the four distinct objectives. The interrupted and uninterrupted live histories were identical through every parameter digest, objective, gradient norm and tensor commitment. The local check matched all 20 snapshots and all five final optimizer states. No recorded gradient norm reached two.

| Run | Maximum gradient norm | Last block loss | Recorded feature CPU seconds | Recorded update CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| Live | 0.6404 | 5.3405 | 39.36 | 5.95 |
| Uninterrupted | 0.6404 | 5.3405 | 41.03 | 5.57 |
| Blind | 0.0704 | 5.5192 | 41.71 | 6.32 |
| Separate | 0.3279 | 5.3913 | 36.74 | 9.61 |
| Shuffled | 0.0147 | 5.5451 | 37.67 | 6.36 |

The [receipt](joint_check.json) includes historical timing and peak memory fields. The feature timer includes block loading, validation and target construction. The update timer includes gradient and parameter work and digest calculation. Setup, checkpoint writes, practice acquisition and interruptions lie outside those intervals. The reader checks reported ranges and monotonic high-water marks within each process. It cannot recover elapsed times independently. Exact replay depends on the numerical environment. Last-block losses describe training only. This check covers no subsequent choices or transfer outcomes.
