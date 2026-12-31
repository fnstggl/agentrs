# Independent delayed and repeated fare checks

From the evidence directory, using the retained Guide training snapshots, run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
td=$(mktemp -d)
export FARES_READ_LIB="$td/verify.so"
c++ -std=c++17 -O3 -shared -fPIC fares/review/read_guided.cpp -o "$FARES_READ_LIB"
python -B -m fares.review.read_lifecycle late | cmp - fares/review/read_late.json
python -B -m fares.review.read_lifecycle service | cmp - fares/review/read_service.json
python -B -m unittest fares.review.test_read_lifecycle
```

The verifier reconstructs the 40 delayed and 40 service cases, histories, evidence availability, stored states, costs, released graphs, fresh signs and individual clean prices. It uses the separate source, tape, inference, guided and ordinary exchange, projection, integer VM and scoring readers in this directory. The solver and grader under review are never imported. Each distinct Guide call is independently reconstructed once per history and prefix. The service uses the original acquired Rival tape. Its creator conducted this review, taking those actions as given. No evidence about their optimality is implied.

## Delayed response

All 520 grades and 280 distinct Guide calls reproduced. The reader regenerates both schedules and noise streams, including all order commitments. The two 32-order calls per participant include a repeated first 16 under matched noise, totaling 2,560 orders and 66,560 moves. Replay duplicates the original evidence in memory and represents 24 or 32 rows with only 16 exposures. Neutral purchases contain no new expiry comparisons. Suppression keeps the 24-order reopening and fits the sign from 32. The last-price perturbation has no extra purchases.

At each reopening the original 16-order candidate rows beyond the simple bank are rescored on the entire available evidence and appended to the new proposals. The 32-order reopening uses that original bank directly. Initial, replayed and suppressed code identities, on-tape errors, vote weights, edits and raw graph payloads matched. No sign changed on any branch. The receipt distinguishes the fitted release charge from the extra fit beyond the initial computation. Stored costs do not separately expose all internal timer sections. Head and examiner are distinct. No recorded eligibility miss occurred.

Issue and Extend agree through 16 on every pair. They first differ at order 17. A common raw fare function with separately optimal orientations has a sharp paired bound on the realized journeys. Both clean targets have the same orientation on each pair. The better orientation of a nonnegative raw total weakly prefers that true orientation for each. Capped absolute distance obeys the triangle inequality. Thus the sum of their losses is at least the capped distance between the two absolute target vectors. Choosing one of the true programs attains it with oracle orientation. This gives a ceiling of .834381 averaged over the 16 grouped cases, conditional on common raw predictions for each pair and the measured goals. The reader verifies the common program wherever the histories coincide. The argument does not assert that an estimator can find an optimal program on such a history.

At 24 reopening lost 296 units on one Extend case against a fresh rebuild. At 32 all 40 releases and signs matched fresh rebuilding. The two grouped means were .844299 and .805847. Their paired mean .825073 remains below the common-program ceiling. Suppressing the last eight updates changed 15 final programs, with reopening ahead on 13 and behind on two. Perturbing the last price changed all 40 preference arrays and timing estimates, 22 proposal banks and four final programs.

## Service

All 1,160 grades reproduced. This included 156 distinct Guide search calls and all 480 conventional solves. The reader rebuilds stored error counts from the entire prefix, checks their independent suffix update and reproduces the exact serialized state, rejection, vote and replacement. The maximum retained Carry state was 6,623 bytes. Carry reused a bank 42 times in 120 opportunities. The other 78 rebuilds included 8,112 rejected rows in a one-call vote. Cache and Increment reused 34 times each with identical programs and signs throughout. Final-only Guide matched fresh Guide at 32 on all 40.

The measured streams met the caps. Carry fell below .90 on 61 of 160 grades while attaining full quality on every final case. The shared purchase total was 61.528 CPU seconds across the original 40 installations. Recorded static training is separate in the practice audit. Total examiner time was 3.312 CPU seconds. Carry used 11.395 solver and sign seconds versus 11.032 fresh, 9.364 cache, 9.526 incremental and 4.562 Consensus. Even removing Carry's entire most expensive request as a sensitivity would yield under 15% savings against fresh. The loss versus Whole reached .03235 on Issue at four orders. These results do not meet the simultaneous .01 loss and 20% cost criteria.

Service mean columns give quality, request CPU, cumulative CPU and fraction attaining .90, each averaged over eight cases. The comparisons use cumulative CPU by deadline and total CPU by stream. The closest table records the highest alternative quality minus Carry, the fastest alternative matching Carry within .01 or better, and the corresponding cumulative saving. Conventional excess endpoint ticks remain separately counted. Times are input measurements. State reconstruction checks sufficient input and replay, without attesting wall-clock isolation, deletion, independence of reported timing or performance on new installations.
