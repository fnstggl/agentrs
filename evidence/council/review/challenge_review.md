# Independent check of conditional rank search

This audit takes the original sampler and initial projection pool as inputs. The reviewer contributed to that earlier solver, whose quality and correctness are outside this review. All searches here use existing paid observations. The extension reader includes the original `rival.cpp` solely to regenerate its initial population, conditional centers, anchor and coarse seeds. It neither imports nor invokes `challenge.cpp`.

## All 320 fits

All 160 tapes, 320 anchor bindings and 480 deployment records match at 16, frozen 32 and cold 32. The existing independent pilot readers reconstruct goal probabilities and sensor draws, parse canonical D01 artifacts, test every state and token combination, execute all measured and held words, and fit each calibration by integer likelihood weights. This covers 1,474,560 held predictions. The largest grade discrepancy is below 9.55e-15. No acquisition or fit exceeded the recorded CPU and memory cutoffs. Largest single fit charges were 1.234 CPU seconds rounded up and 50,900 KiB. Timing authenticity cannot be recovered from counters alone.

| Buyer | Leader 16 | Frozen 32 | Cold 32 | Appeal 16 | Frozen 32 | Cold 32 |
|---|---:|---:|---:|---:|---:|---:|
| Blind | .93286 | .93336 | .94162 | .86265 | .86611 | .91133 |
| Climb | .93552 | .93576 | .94657 | .87520 | .87798 | .90765 |
| Triples | .91422 | .91479 | .92735 | .84452 | .84533 | .85940 |
| Rival | .93974 | .94049 | .94849 | .88427 | .88776 | .92032 |

Every prefix retains the same initial rank arrays and baseline counters as the recorded anchor. The reader confirms proposal, conditional-slot, endpoint, projection, coordinate, synthetic frame and likelihood identities. For example the additional assessment count is distinct conditional rows plus twice the policy updates, 768 endpoints, 69 starts scored, slot losses and finalists. Both versions charge one final head evaluation. The original draws are contiguous by family. Counting every fourth eligible original index starting from zero recovers the number of joint updates. The selective replay volume is bounded from the ledger and reconstructed exactly in the search sample.

The proxy decreased on 190 of 320 fits. Lower estimated loss on simulated words does not imply improved held Q. The audit gives no generalization or global optimality certificate.

## Search sample

The sample was fixed before the extension replays. It uses all five cases and both budgets in group 375500 for Blind, 375501 for Climb, 375502 for Triples and 375503 for Rival. Only the paid input words and replies reach the replay binary. It receives no case labels, selected programs, target scores or fresh outcomes.

The separate implementation reinserts each role in rank coordinates and executes all 24 or 576 placements directly. It weights placements individually, including equal majority outcomes. It integrates sensor probabilities by powers and sums in extended precision. For each of the 768 resulting endpoints it executes all 2,304 proxy words and averages the predicted displayed probabilities. It compares the 69 starting proposals and selects up to four distinct starts. Each changed comparison during descent triggers full replay of all 768 search words. A separate co-occurrence count checks the selective replay meter. Every finalist is assessed on the full proxy pool. Changes must improve mean squared error by more than 1e-12.

All 40 sampled fits agree on selected rank arrays, appeal, winner index and recorded extension counters. These include 11,971,440 placement slots, 8,231,195 distinct conditional rows and 1,547,359,248 selectively replayed search frames. The reader saves 500 independently evaluated finalist risks. The largest difference against the available anchor and winning risks is 2.78e-17. Only those two risks are archived by the solver. Individual intermediate states and unselected risks lack a corresponding lock. Family-level likelihood calls and cached head occupancy have bounds and totals in the full ledger. Those checks cannot identify every possible allocation error inside a family.

A sampling caveat affects the 32 starts taken from the endpoint cloud. Their zero-based indices are 12 + 24j, all first sweeps of original draws 6 + 12j. Those draws never receive the joint two-voter update on draw indices divisible by four. The predictive average still includes both sweeps and all joint-update draws. This schedule meets the even-spacing rule. It limits the variety of direct starts.

## Reproduction

Run from the evidence directory with a single CPU thread. The first reader takes about 5.5 CPU seconds and the separate search sample takes about 42 CPU seconds here. Use GCC with unsigned 128-bit arithmetic and extended-precision long double. Different floating point libraries can change close stochastic boundaries.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest council.review.test_challenge_check
python -B -m council.review.challenge_check
tmp=$(mktemp -d)
g++ -std=c++17 -O3 -ffp-contract=off -I council council/review/check_ticks.cpp -o "$tmp/check_ticks"
python -B -m council.review.challenge_steps "$tmp/check_ticks"
```

The two reader outputs correspond to `challenge_check.json` and `challenge_steps.json`. Four tests cover altered charges including a misplaced family total, a damaged anchor, calibration errors, an altered execution digest and a tied decision.
