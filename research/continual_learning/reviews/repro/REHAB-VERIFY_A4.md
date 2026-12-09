# REHAB-VERIFY A4: which parameter groups contribute to useful learning (ablations)

Claims checked (cam_rehab/A/RESULTS.md):
- RESULTS.md:203, 219-222 "Measurable contributions come from the decision path only: the DecisionTrunk (removing it
  costs -0.46 [-0.54, -0.37] return and -0.34 within-decision ranking; freezing it costs -0.09 verified AUROC) and
  CandidateAttention".
- RESULTS.md:223-229 "No detectable contribution from training the ExperientialCore (36.6 M live parameters), the
  tokenizer, the feature map, the fast prior, the world and transition heads, or the retention provider ... 'No
  detectable' is not 'no': n = 3, intervals wide."
(Brief: "only the decision path matters (trunk -0.46; core/tokenizer/feature map/aux heads no detectable effect)".)

## 1. Builder-code rerun, fresh seeds 3, 4, 5 [EMP-ours, builder code]

Command (both lanes shared one lock-claimed queue; learner child pinned to the lane's CPU):
```
CAMREHAB_CPU=<53|96> CAMREHAB_RESULTS=reviews/repro/code/REHAB-VERIFY/out/A taskset -c <cpu> python cam_rehab/A/scripts/a4_ablation.py --seeds 3,4,5 \
  --cells full,remove:trunk,freeze:trunk,freeze:core_blocks,remove:core_blocks,freeze:tokenizer,freeze:feature_map,remove:world,remove:transition,remove:fast_prior
CAMREHAB_RESULTS=... python cam_rehab/A/scripts/analyze_a4.py
```
10 of the builder's 17 cells (the ones the headline rests on), 30/30 cells completed (81-199 s each). Seeds 3-5 =
families 23-25, never run by the builders (their seeds 0-2 = families 20-22). The `full` cell also performs the
builder's 12 reset-after-training interventions.

Full model, held-out normalised return init -> trained: fresh 3: -0.19 -> 0.49; 4: -0.21 -> 0.73; **5: 0.10 -> 0.07**
(no behavioural learning on family 25, although verified AUROC 0.71 and within-decision rank 0.52); builder 0-2:
0.02 -> 0.56, -0.20 -> 0.55, 0.06 -> 0.46.

Change vs the full model, normalised return, per seed (fresh 3 / 4 / 5) and mean [95 % t-CI]:

| intervention | fresh per seed | fresh n = 3 | builder n = 3 | pooled n = 6 (exact sign-flip p) |
|---|---|---|---|---|
| remove:trunk | -0.33 / -0.56 / +0.11 | -0.26 [-1.10, 0.58] | -0.46 [-0.54, -0.37] | **-0.36 [-0.61, -0.11]** (p 0.06; 5/6 negative) |
| freeze:trunk | +0.02 / -0.24 / -0.02 | -0.08 [-0.43, 0.27] | -0.12 [-0.28, 0.04] | -0.10 [-0.21, 0.01] |
| reset:trunk (after training) | -0.00 / -0.33 / +0.06 | -0.09 [-0.62, 0.43] | -0.12 [-0.25, 0.00] | -0.11 [-0.25, 0.04] |
| freeze:core_blocks | -0.14 / -0.30 / +0.11 | -0.11 [-0.62, 0.40] | -0.08 [-0.74, 0.58] | -0.10 [-0.32, 0.13] |
| remove:core_blocks | -0.05 / -0.28 / +0.40 | +0.02 [-0.84, 0.89] | +0.09 [-0.23, 0.41] | +0.06 [-0.19, 0.31] |
| reset:core_blocks | +0.05 / +0.05 / +0.01 | +0.04 [-0.03, 0.10] | +0.06 [-0.18, 0.30] | +0.05 [-0.02, 0.12] |
| freeze:tokenizer | -0.11 / -0.01 / +0.26 | +0.05 [-0.44, 0.53] | -0.03 [-0.16, 0.11] | +0.01 [-0.13, 0.15] |
| freeze:feature_map | 0 / 0 / 0 (exactly) | 0.00 | -0.01 [-0.04, 0.03] | -0.00 [-0.01, 0.01] |
| remove:world | -0.21 / -0.18 / +0.13 | -0.09 [-0.55, 0.38] | -0.20 [-0.64, 0.25] | -0.14 [-0.32, 0.04] |
| remove:transition | 0.00 / -0.22 / +0.06 | -0.05 [-0.43, 0.32] | -0.06 [-0.74, 0.62] | -0.06 [-0.26, 0.15] |
| remove:fast_prior | 0.00 / -0.10 / +0.01 | -0.03 [-0.18, 0.12] | +0.08 [-0.06, 0.22] | +0.03 [-0.06, 0.11] |

Prediction-side metrics for the trunk (fresh / pooled): remove:trunk within-decision Spearman **-0.30 [-0.53, -0.06]**
/ **-0.32 [-0.40, -0.24]**, verified AUROC -0.17 [-0.39, 0.06] / **-0.18 [-0.27, -0.09]**; reset:trunk AUROC pooled
**-0.09 [-0.15, -0.03]**. remove:world raises world-model MSE (pooled **+0.041 [0.024, 0.057]**) and nothing else.

## 2. Independent re-analysis [EMP-ours, own code `code/REHAB-VERIFY/indep_stats_a.py`]

Own paired differences from raw `result.json` reproduce the builder's A4 table exactly on seeds 0-2 (e.g. remove:trunk
-0.455 [-0.544, -0.367], freeze:trunk AUROC -0.094 [-0.154, -0.033]) and the builder's `analyze_a4.py` gives the same
fresh numbers. With n = 3 an exact sign-flip test cannot go below p = 0.25, so none of the n = 3 contrasts (builder or
fresh) is significant by an exact test; the builder's bold "CI excludes 0" rests on a t-interval with 2 degrees of
freedom. Pooling 6 seeds allows p down to 0.03.

## 3. Verdict

**Partially reproduced; the positive finding is weaker than stated, the null findings hold with stated power.**
- Pre-registered criterion "remove:trunk Δ norm. return CI includes 0" -> met on the fresh seeds (-0.26 [-1.10, 0.58]):
  the -0.46 [-0.54, -0.37] does not replicate at n = 3. Part of this is family 25, where the full model did not learn
  behaviourally (nothing to remove); excluding it post hoc (labelled as such) leaves -0.33 and -0.56. Pooled over 6
  seeds the trunk effect is -0.36 [-0.61, -0.11] (5/6 negative, exact p 0.06), and its effect on within-decision
  ranking (-0.32 [-0.40, -0.24]) and verified AUROC (-0.18 [-0.27, -0.09]) is robust. Statement supported: "the
  decision trunk carries the learned discrimination of candidate actions; its behavioural contribution is about
  -0.36 [-0.61, -0.11] normalised return (n = 6)".
- Pre-registered criterion "any core / tokenizer / feature-map / aux-head intervention with a CI excluding 0" -> not
  met (fresh and pooled): the null findings reproduce. Pooled 95 % intervals bound the contribution of training the
  core blocks to [-0.32, +0.13] (freeze) / [-0.19, +0.31] (remove), the tokenizer to [-0.13, 0.15], the world head to
  [-0.32, 0.04], the transition head to [-0.26, 0.15], the fast prior to [-0.06, 0.11] normalised return, against a
  full-model gain of +0.55 [0.20, 0.91]. Losses larger than ~0.32 (about 60 % of the gain) are excluded for training
  the core blocks and larger than ~0.13 (about 25 %) for the tokenizer; smaller contributions are not excluded. The feature map is not on the decision path in this copy (freeze = 0 exactly
  on 3/3 fresh seeds, reset = 0 exactly).
- Same caveats as the builders': 316 k-parameter copy, nearly Markov controlled tasks (history integration rarely
  needed), so the null results for the core are about this substrate [EMP-ours] and only a hypothesis for live CAM [HYP].

## Sign-off

| role | name | statement |
|---|---|---|
| builder | REHAB-A | builder statement: "Measurable contributions come from the decision path only: the DecisionTrunk (removing it costs -0.46 [-0.54, -0.37] return ...)"; "No detectable contribution from training the ExperientialCore ... the tokenizer, the feature map, the fast prior, the world and transition heads" (cam_rehab/A/RESULTS.md:219-225), not re-signed — builders are no longer running |
| reviewer | REHAB-VERIFY | partially reproduced: nulls for core / tokenizer / feature map / aux heads reproduce (pooled CIs exclude losses > 0.32 for the core, > 0.13 for the tokenizer, vs a 0.55 learning gain); trunk removal -0.46 does not replicate at n = 3 on fresh seeds (-0.26 [-1.10, 0.58]); pooled n = 6 -0.36 [-0.61, -0.11]; trunk's ranking / AUROC effect robust |
