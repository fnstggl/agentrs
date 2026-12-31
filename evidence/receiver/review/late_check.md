# Audit of late Seek evidence

The reader covers all 80 Seek recordings, their original and 32-purchase locks, both late deadlines, the supplemental random-first decisions and all 640 single-question substitutions. No new purchases, device draws or scored goals were made. From the evidence directory on one CPU thread run

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=$(mktemp -d)
python -B -m receiver.pair_data adaptive unpack "$R"
for stage in risk offers terminal
do
  python -B -m receiver.cost_data "$stage" unpack "$R"
done
python -B -m receiver.extra_data late unpack "$R"
python -B -m unittest receiver.review.test_late_check
python -B -m receiver.review.late_check "$R" | cmp - receiver/review/late_check.json
```

With original local records the positional path can be omitted. The review takes about 32 CPU seconds. Receipt totals for work include repeated computations represented in the diagnostic. Verification reuses evidence-only results at identical prefixes.

## Method

1. Verify acquisition hashes, action sequence, possible signed masses, exact field charges and device responses. The earlier [buying audit](inquiry_check.md) verifies each Seek ranking. For each replay, replace the specified query and response by the earliest matching delivery count among purchases 3 through 16. Withholding clears only payload bits, conserving token structure and nominal price. Those replies never enter the fit. The actual input for the no-reply fit remains the first 16 purchases.
2. Use the earlier independent `selection_check.membership` to enumerate compatible approval subsets and eligibility masks. Decode all 2,048 random ranks with replacement from the specified MT19937-64 stream. Reconstruct each behavioral disagreement by counting distinct descriptions with their observed multiplicities. Check all eight totals by digest, use live 63-position weights with the held 2,047-position denominator, then sort ties by draw index. Rebuild the distinct-approval and ordinary pools and the first eight distinct descriptions in draw order. Opening controls retain their one-option fallback. Verify the original and current 32 pools against the main trial.
3. Interpret deliveries directly for each candidate's first contradiction under the commissioning sign. At each deadline start afresh from the same 16 pool. For every scored model, regenerate graph bytes with the supplied compiler. Execute through the separate D01 state interpreter in `grade_check` and `preflight_check`, including status checks, then independently fit the least-error sign with an identity tie. Check every prediction, program digest, paid cost, total and four components. Compare the frozen and fresh 32 decisions to the main deployment and check both stored conventional 32 selections. The late grades leave focus at zero by design.
4. Each individual substitution replaces exactly one purchase among 25–32. It keeps subsequent recorded actions and outcomes fixed. It removes a constraint, so support can only stay constant or grow. Check prefix, normalized history, support, draw, feature and graph changes separately from sign, answer and hit-count changes.

This reuses earlier review utilities for canonical serialization, public device and goal generation, purchase verification, membership and D01 execution. It calls no experimental buyer, sampler, ranking or grading method. It uses existing conventional choices without rerunning their Monte Carlo optimization. Timer arithmetic was checked for containment. Historical timing, generalization and causal effects are outside scope.

## Results

There were 2,560 recorded purchases and 6,996 deliveries. All 32 structural cases first contradicted the original choice on purchases 17–24. Every eight-program reservoir was exhausted by purchase 24, including the distinct-approval variant. In all 48 controls the original model remained compatible. No frozen sign changed. Reopening therefore ran fresh synthesis in every structural case at each deadline and agreed with cold construction. No structural case was rescued by retaining a different early candidate.

| Policy | Latch 24 | Recheck 24 | Latch 32 | Recheck 32 |
|---|---:|---:|---:|---:|
| Frozen, old, withheld, retained learned pools | 3,334 | 3,360 | 3,334 | 3,360 |
| Random pool with original live fallback | 3,334 | 3,360 | 3,334 | 3,360 |
| Random pool with random-first fallback | 3,169 | 3,263 | 3,169 | 3,263 |
| Reopened or cold | 3,802 | 3,689 | 4,080 | 4,083 |
| Stored conventional 32, either scale | — | — | 4,088 | 4,080 |

Each structural cell is out of 4,096 over 16 groups. The [fallback correction](../repair.md) changed 32 graph choices and 1,598 answers per deadline. All 160 supplemental decisions matched. In the receipt, `rescue-random` retains the original hybrid and `random_first` uses the first random choice on exhaustion. The 48 controls were perfect in all arms.

All 256 structural single-question substitutions changed normalized evidence. Of those, 131 expanded support and changed the sample and distances, 92 changed graph bytes, 89 changed some fresh response and 86 changed the hit count. The hit count fell on 74 substitutions and rose on 12. In total 701 answers changed and 555 net hits were lost. No sign changed. The 384 control substitutions did not alter outcomes. These are repeated diagnostic perturbations of the same evidence. The intervention keeps later choices fixed, so it does not estimate how the adaptive policy would behave if rerun.
