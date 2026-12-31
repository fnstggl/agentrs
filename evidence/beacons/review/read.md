# Independent public readback of the beacon experiment

From the evidence root, with the project NumPy environment and one numerical thread, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest beacons.review.read_test
for reader in orders rings active deploy service summary
do
    python -B -m "beacons.review.read_$reader" | cmp - "beacons/review/read_$reader.json" || exit 1
done
```

These readers share the D01 scalar and vector interpreters. They have no dependencies on the producer's simulator, compiler, posterior, buyer, planner, solver or grade functions. They use the existing public development records. No other draws enter the review.

## Findings

* All 3,840 orders, 46,080 replies and predecessor seals match. Plain and Sweep schedules regenerate exactly. Every Active pre-reply posterior and selected word value is consistent with its actual prefix. All 1,200 chosen utilities use the specified 128 stratified draws, all 4,096 response vectors and the 32-point approximation to expected movement and switching gain. The 30,733 nonduplicate atoms count bank membership separately per prefix. Other alternatives are represented by digests. This check conditions on the logged winner and does not independently rank the 29 rejected proposals or verify their digests.
* Across 240 deadline fits, all five case masses, both finite catalogs, peak and pooled selections, 2,400 local row objectives and marginal tables check out. All rival decisions plus 1,200 Active forecasts attain the signed objective. The structural optimum already has nonnegative paid correlation each time. The knapsack repair branch is therefore unexercised. Negative logged final correlations are possible for the controls and the fitted sign accounts for them. Local ties are verified by objective, using 5e-10 absolute and relative tolerances for floating comparisons. The local_tied statistic uses a tighter 1e-12 gap and includes unactivated proposals.
* In 4,200 primary grades, 2,760 release references reduce to 853 distinct byte executions when deduplicating within each case and stage. The reader checks the delayed registers, gather definitions, program charges, causal recurrence on paid and fresh inputs, scalar spot checks, and all 20,472 suffix inversions. Changing the reply at one position and all later replies leaves every forecast through that position unchanged. All masks, head ties, losses, deadlines and tariff records agree.
* At a fresh 32, Sweep Pool, Local and Rival each recover all 40 signed devices, including all 16 history-dependent ones. The final two columns of read_deploy.json count exact normalized site rules and complete programs. They absorb the fitted sign, sort symmetric inputs and ignore unused sockets. Full agreement proves prediction parity for **any** stream on those particular devices. This does not imply population recovery. With noisy emissions all layouts remain possible. For example, Active recovers only seven Agreement programs with Pool and six with Local or Rival. Plain recovers none of the eight Agreement devices with those arms. Frozen 16 and fresh 32 remain separate.
* All 640 Sweep service records reconstruct, including full counter bytes, graph parity with Pool, cumulative build and calibration bills and goals. Retaining counts adds 3,624 bytes to the 1,814,400-byte index. Recorded total CPU seconds are 38.6262 for Fresh, 14.3801 for Cache, 14.3232 for Increment and 9.7927 for Final. The incremental saving versus index caching is about 0.40%, below 20%. Final answers only the last request.
* The 605 grouped series and 4,870 paired contrasts reproduce exactly. All simultaneous intervals include zero. There are eight installation groups. Orders, goals, arms and budgets share draws within each group. The wall, CPU and RSS values are archived measurements. The verification rechecks cap arithmetic and recorded work without attesting historical timings, isolation or chronology.

## Independent arithmetic

For each site and action, accumulate nonzero exposure and the signed response dot product **before** updating the value and last-visit tables. Their half sum and half difference are the two match counts. Relative to the always-neutral likelihood, an orientation with u matches and v mismatches has weight 3^u / 2^(u+v). The enumerator adds four nine-bit integer fields without cross-field carry and reduces all 181,440 ring layouts separately from the controls. All five groups start with equal mass.

With the fresh address sequence fixed, integrating over independent fair test polarities makes each reply conditionally fair given earlier replies and the source. Hence previous responses are independent fair signs conditional on addresses. Two recent-source rules correlate only if their chosen last occurrence is identical. Two agreement rules correlate only if they use the same pair and both sources are present. Recent and agreement have zero cross moment. The check enumerates the order of visits to four marked addresses at each horizon to integrate all these terms. At uniform ticks the single, recent and agreement second moments are approximately 0.61657, 0.79265 and 0.44049. Distinct pairs sharing a site have recent covariance 0.28705. These moments require the stated fresh distribution.

For the fitted sign, a structurally signed proposal with negative paid dot can be equivalently represented after calibration by negating every code. Maximizing over nonnegative dots therefore suffices, including zero with the stipulated tie rule. Independent controls are compared after their own refits. The planner uses an approximate empirical posterior and a relaxed objective for future switches, so maximizing a selected order value need not maximize eventual deployment quality. This is an internal development check.
