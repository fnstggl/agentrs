# Direction revealed late, independent review

From the evidence root, use the five saved CPU snapshots and the same local risk reader as for the inquiry replay.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ALIAS_AUDIT_LIB="$(mktemp -d)/libaudit.so"
g++ -std=c++17 -O3 -march=native -shared -fPIC aliases/review/pool_audit.cpp -o "$ALIAS_AUDIT_LIB"
python -B -m aliases.review.verify_late
python -B -m aliases.review.verify_outcome
python -B -m unittest aliases.review.test_verify_late
```

The first check took about 16 CPU seconds. Use `--archive-only` to omit learned inference from local weights or `--skip-risk` to omit the native posterior ranking replay. The full receipt includes both. All inputs are existing public measurements. The second check joins both independent replay receipts to the five-buyer and late tables in `outcome.json`. Group vectors, scores, thresholds, costs and correction widths matched, including 385,880 inquiry contrasts and 342 late contrasts. Reported timings are checked arithmetically.

## Independent reconstruction

The reader regenerates the early masks, residual majority estimate, positive-first reverse order and all noisy replies, including clone readings 17 through 32. It computes all decision histories from those inputs. Replay duplicates the first 16 entries and their noise exactly. It adds no purchases. Across both laws there are 512 main readings and 256 additional blank inspections. The blank endpoints give evidence about display orientation only.

It enumerates the full rule prior and rebuilds likelihoods, selector and writer inputs. It uses the separate functional forward pass, profile, library and posterior replay, plus the direct quadratic projection from integer marginals. From committed bytes the separate D01 interpreter checks clean and paid predictions, fitting the one-bit reversal anew. The shared compiler checks identity. For neutral and replay it checks both real-32 refits and own-history heads. Cold and restored decisions equal the revised bytes. The swapped decisions equal the other twin's revision. All 304 deployments matched on 9,472 paid bits and 38,912 goals. These checks include all 16 risk selections. The run carries a posterior forward and recomputes writer inputs from the archived rows. It does not test an advantage from retaining previous learned coefficients.

## What can change

The 20 forward probes ask about writes to the source. The two dynamic laws respond identically for every partition. Both sign masses agree across those laws after 16 and 24. Each reverse probe asks about a destination edit. Its raw bits are zero for Subscribe and the trigger value for Share. Thus the twin replies differ exactly when the trigger fires because display orientation and indexed flips are paired. All eight pairs had a difference during the last eight, on 52 of 64 probes. The very last response differed on six pairs.

All eight Share graphs and no Subscribe graphs changed between 24 and 32. The 32 decisions matched the true law on 15 of 16 cases. Subscribe at 98204 remained a snapshot. Under a common refit on 32 rows, Subscribe scored 914 frozen, 932 suppressing the last update and 932 revised. Share scored 823, 835 and 870. Each law covers 1,024 goals. The final update gave seven positive Share changes and one tie. The gains on Subscribe from the earlier freeze were already present at 24. The cold likelihood selection scored 946 and 878, and direct quadratic projection scored 940 and 889.

## Descriptive paired ceiling

Suppose both twins have one common immutable terminal vector on the same m goal inputs. Permit independent reversal choices even with knowledge of the true labels. If the clean label vectors differ at D positions, equal orientations incur at least D errors jointly. Opposite orientations incur at least m−D. The pair can therefore score at most

    2m − min(D, m−D).

This is sharp for an unconstrained common vector because one can match the first target and select the second orientation optimally. Exhaustive tests cover all vector pairs through length three. In these eight realized groups the bound sums to 1,943 out of 2,048. Revised decisions score 1,802, below the ceiling in every pair. It remains possible for a stronger common predictor to outperform them. This calculation assumes a common early decision, identical goal inputs and reversal-only heads. Its scope is limited to these paired targets under this purchase policy.

In the receipt, pair rows list Subscribe then Share. Each mode sequence is ordered by 16, 24 and 32. The reverse vector gives the eight actual trigger bits. The ceiling uses paired clean goals. No revised measurement displaces the early frozen result.
