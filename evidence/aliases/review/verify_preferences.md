# Follow-up inquiry crosscheck

From the evidence root, use the same CPU and NumPy settings as the editor screen.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m aliases.review.verify_preferences
python -B -m unittest aliases.review.test_verify_preferences
export ALIAS_AUDIT_LIB="$(mktemp -d)/libaudit.so"
g++ -std=c++17 -O3 -march=native -shared -fPIC aliases/review/pool_audit.cpp -o "$ALIAS_AUDIT_LIB"
python -B -m aliases.review.verify_preference_risk
```

The full inference check uses locally reconstructed checkpoints. Append `--archive-only` to the first command to skip seven neural calls per prefix. All conventional decisions, term projection checks, program executions and outcome checks remain enabled. The risk check uses only tapes and fits.

## Scope

The new reader supplies a different purchase validator to the earlier independent deployment readers. It reconstructs paired noise and replies, the common first six readings, prefix commitments, coverage, role direction from the logged posterior, and charges including repeats. It checks the recorded work formulas and timing limits. The direct numerical choice of the next question is outside this check. Actual clock measurements cannot be independently authenticated.

At both caps the reader rebuilds all signed likelihoods from each prefix. It checks maximum likelihood, the full 1,028-item random and fixed slate, all support measurements, and exact posterior moments via integer marginals. It recomputes learned and conventional coefficients. The public compiler is shared for byte identity. Separate typed D01 execution and editor arithmetic check every paid and fresh terminal, every reversal fit and graph freeze, all sham, cut and restored conditions. The conventional fits here use the original `fits` archives directly.

The ranking check reuses the separate risk evaluator in `pool_audit.py`. It checks the first and last groups (96100 and 96107), all five laws and all five new buyers at 16 and 32. For this subset it regenerates the posterior and candidate draws, synthetic proxy histories, simultaneous rewards, orientation, tie breaks and selected full and partial rules. Remaining posterior proxy rankings are accepted as inputs. All posterior exports still have direct execution, empirical orientation and cost checks.

Each total in the JSON follows the order 16, frozen refit at 32, fresh construction at 32. The series hash commits the law-indexed group rows with their 22 triples. The summary hash additionally tracks the threshold and first hitting time, using 33 for censoring. A success achieved only by rebuilding cannot replace a missed frozen deadline.

## Results

All 200 tapes, 400 profile and writer fits and 13,200 deployments agreed. This includes 352,000 paid bits used in refits, 1,689,600 goal bits, 224 reversal ties and 8,519,680 explicit D01 gate decisions. The latter count covers all 4,096 masks on every distinct dynamic export per cap. No charged unit exceeded its cap. The five buyers used 6,400 readings, 94,998 settings and 28,627 tokens. Their recorded CPU sums were 379.13 seconds in acquisition, 252.33 in conventional fitting, 59.47 in conventional judging, 170.73 in writing and 118.70 in judging the written graphs. Setup adds 28.07 seconds. The review itself used about 158 CPU seconds plus 22 seconds for the risk subset.

At 16 the delayed direct expansion scored 938 Subscribe and 873 Share out of 1,024 per law. Short scored 940 and 845, blind 947 and 862, rotated 944 and 848, split 931 and 852. The earlier pooled buyer reached 950 and 880 with the same expansion. Both delayed totals stayed unchanged on frozen refit. These comparisons give no uniform improvement from delayed credit.

The sampled posterior replay agreed on all 100 decisions. A partial slate strictly improved the internal proxy 25 times and tied the full slate 40 times. This ranking uses the estimator's simulation distribution. It does not use grading histories. Five focused checks tested altered prices, a forged noise reply with a recomputed digest, a changed prefix commitment, an incorrect probe direction and censoring.

The receipt lists warmup costs separately from measurements and fits. CPU and memory checks refer to the recorded units. Shared practice, setup and development noise restrict interpretation. The paired groups are the statistical units, and the same eight groups were already used to design these diagnostics.
