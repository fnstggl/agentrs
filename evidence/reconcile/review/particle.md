# Audit of the conventional permutation particles

The [reader](particle.py) and its [reference kernels](particle.cpp) verify the [saved-support estimator](../sampling.md) on all 240 buyer, group and law records. The [receipt](particle.json) binds the deterministic post records and the exact public inputs and paid labels. From the evidence directory with regenerated base and post caches, run

```sh
export RECONCILE_ASSIGN_LIB="$PWD/reconcile/.cache/libassign.so"
export RECONCILE_REVIEW_LIB="$PWD/reconcile/.cache/libparticle.so"
c++ -std=c++17 -O3 -fPIC -shared reconcile/assign.cpp -o "$RECONCILE_ASSIGN_LIB"
c++ -std=c++17 -O3 -fPIC -shared reconcile/review/particle.cpp -o "$RECONCILE_REVIEW_LIB"
python -B -m unittest reconcile.review.test_particle
python -B -m reconcile.review.particle reconcile/.cache | cmp - reconcile/review/particle.json
```

## What matched

* Regenerated the source and fresh reports. Checked 414,720 public cells, 7,680 purchases with no repeated index in any trajectory, both calibration checks, action commitments, 480 prefix locks and source hashes. The earlier and later locks reuse the same public pool. All 96 reversed-code controls retained the same natural model, posterior and work.
* Traversed all 174,182,400 direct permutation states across locks with packed hit counts and likelihood products. Installed and direct log evidence and the multiplicities of 122,880 systematic draws matched. Rebuilt 960 nonlinear starting partitions with the [separate assignment DP](../assign.md). Combined the reported nonlinear incremental evidence with the four prior masses and checked the law totals, support normalization and merged direct weights.
* For observed channel frequency numerator c, the linked and unrelated likelihoods on a common denominator 80 have numerators 2c + 48 × hit and 5c. Products of nine fit in unsigned 64-bit integers. Fresh probability divides the weighted sum of linked densities by the sum of both weighted densities. Pool predictions average the within-assignment probabilities because the observation is already in the support weights. All 11,520 still-unlabelled pool probabilities and 245,760 fresh probabilities matched. The shared prediction function reproduced the stored floating-point digests. The separate integer calculation agreed within 2 × 10⁻¹².
* Regenerated 491,520 predictive proxy inputs. Recomputed each candidate's expected agreement and all 480 winners from the 68,519 retained support entries. No top tie occurred. Recompiled every point program with the shared D01 compiler and checked lengths and hashes. Ran the shared VM on independently packed reports and required exact decisions against integer likelihood comparisons. All 720 program grades matched, including frozen bytes, readout, wiring scores, expected accuracy and regret. The unrestricted mixture decisions and Brier losses matched.
* The billed partition work totals 21,769,613,952 recurrence edges across 7,193,088 one-mask and 2,398,656 two-mask partitions. Each particle sweep incurs three one-mask problems on nine columns and one joint five-column problem. Each nonlinear law also has one shared nine-column initialization. The recorded 18,732 population sweeps, 12,905 resamplings and ratio counts satisfy attainable schedules under the four-record refresh bound, final refresh and effective-size threshold. The 73,315,330 projection ratios cover pool and proxy scoring. The unrestricted fresh evaluation needs another 35,081,728 ratios outside the fit.

## Interpretation

Each active-buyer column below covers 16 groups of 512 fresh reports. Frozen and fresh point totals coincide. The oracle uses the known wiring and makes the optimal conditional decision before seeing the label.

| Law | Point at both caps | Mixture 16 | Mixture 32 | Oracle | Correct point wirings at both caps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Range | 7,552 | 7,563 | 7,562 | 7,561 | 15 of 16 |
| Peak | 7,429 | 7,450 | 7,451 | 7,461 | 14 of 16 |

An empirical mixture count can exceed the oracle on a finite draw. The active range point still lost 29.70 expected correct decisions to the oracle, and the active peak point lost 38.63. The 16-label mixtures lost 17.22 and 9.93 respectively. The receipt stores summed conditional regret in millionths of a decision. Across all buyers only four of the 240 point programs changed bytes at 32.

The nonlinear replicates differed by more than one natural-log unit in 299 of 960 evidence comparisons, including 16 of 192 for laws receiving more than half the fitted mass. The largest gap was 10.3984. These diagnostics warrant caution about finite-particle uncertainty. The check accepts the nonlinear support and incremental normalizers as recorded, verifies their downstream consequences and checks work consistency. It does not reconstruct each random refresh, establish mixing, certify process isolation or timing, or independently verify the acquisition ranking. The [fixtures](test_particle.py) exercise scalar rational likelihoods, exact special-case normalizers, invalid weights, refresh constraints and corrupted projection choices.
