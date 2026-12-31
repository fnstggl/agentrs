# Independent check of the runoff deployment panel

Run from the evidence directory with NumPy and one CPU thread.

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest runoff.review.test_check_panel
python -B -m runoff.review.check_panel | cmp - runoff/review/check_panel.json
python -B -m runoff.review.profile_ties | cmp - runoff/review/profile_ties.json
```

Verify the compressed pieces, whole archive and individual record digests. Regenerate the 120 setups and all 3,840 measured replies including the paired Gaussian tape. There are 21,840 ticks and 65,520 settings. All purchases count, including the 72 repeats beyond the first occurrence in a tape. Regenerate the uniform and round-robin designs. For variance choices regenerate every menu and independently evaluate the 34 stored hypotheses on the paid prefix and proposals. Compare every retained proposal's profile order within numerical tolerance. Fit ordinary signed through-zero slopes for the forecasts, compare to rational values, and reproduce all 440 menu choices, 56,320 offers and 1,914,880 forecast values. For byte-level floating forecast commitments use NumPy's binary64 matrix product. Check the stored batch predictions and the two selected indices from binary64 variance with stable ordering.

For each locked prefix check the tested candidate counts and the ten retained profile costs by direct squared differences at a best signed gain of magnitude 0.85 to 1.15. Check the recorded winner against the unrounded stored costs, reconstruct all 2,880 D01 declarations, verify the lock digests and execute distinct programs within each case. Compare all 2,053,471 legal intermediate counts against a vectorized volume conservation calculation. Ignore padded positions, especially deferred water arriving beyond a shorter line's end. Reuse the [independent emitter and interpreter validator](check_flows.md). The scalar and batch routines agree on the irregular-length and drainage fixtures. The tests change forecasts, rankings, coefficients and grades.

The two 16-lock fits share one artifact. Fit again on the full prefix for the reopened programs. Deployment uses the sign-unrestricted through-zero coefficient clipped to [−1.15,1.15], including possible magnitudes below 0.85. Rational refits of all 4,320 slopes differ by at most 2.23 × 10⁻¹⁶ from the archived coefficients. No coefficient was unidentified and 1,259 were clipped to the boundary. Compare each fresh digest using the recorded binary64 coefficient and independent integer counts. Check acceptance and total errors using the independent coefficient. Check outcomes against regenerated noise-free means. All grades reproduced.

| Buyer | Law | At 16 | Locked at 16, refit at 32 | Reopened at 32 |
|---|---|---:|---:|---:|
| Uniform | Direct | 479 | 508 | 664 |
| Uniform | Transit | 529 | 595 | 700 |
| Coverage | Direct | 797 | 806 | 1,019 |
| Coverage | Transit | 747 | 760 | 1,020 |
| Variance | Direct | 679 | 700 | 1,012 |
| Variance | Transit | 723 | 732 | 1,004 |

Each entry is the pooled local solver's acceptable count in 1,024 goals on eight paired setups. The reopened and refitted scores concern different data rights. The true structural features with a fresh slope passed all 1,024 goals at both deadlines under Coverage and Variance for both laws. The uniform buyer fell short even on the true features. These are descriptive development results.

## Numerical sensitivity

Recompute the menu variance ordering with exact rational inputs, converting the observed binary64 readings to fractions and clearing the denominators of all fitted slopes before forming the variance numerators. In 16 of 440 batches the exact first two choices by stable ordering have a different set from the binary64 choices. Every change is an exact tie on Keep or Flip. No strictly higher exact variance was skipped. The reported grades retain the actual ordered purchases.

The separate profile tie calculation checks the ten retained candidates at each of 240 locks. It omits the common squared-target term. The archived winner always minimizes the exact objective among them. There were 231 tied minima and 18 changes in the first minimizing index under exact arithmetic. Seventeen of those would produce the same artifact. At setup 82101, Coverage Transit at 16, binary64 selects reverse and stable exact order selects three forward sweeps. Their stored scores at 16 and at frozen 32 were 111 and 113 versus 117 and 115. The audit preserves both records and never replaces the observed choice.

## Limits

The replay takes about 12 CPU seconds plus roughly three for the tie sensitivity calculation. Search effort is reconstructed from the prescribed loops. The native or NumPy searches, unseen candidates, profile-table bytes, shortlist completeness and global optimality are outside this verification. The reader checks consistency of visible hypotheses, actions, commitments, costs and outcomes. It does not establish a causal execution timeline, independently measure the original resources, or extrapolate beyond these groups.
