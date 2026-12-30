# The planned second measurement was never made

**Retire strip inspection for G2 superiority. D09 stays open.** The
learned two-question buyer lost to direct paired planning at 16 under
both laws. With the very same acquisitions, a fresh conventional fit
at 32 reached every uniform and structured target. No frozen approach
can strictly beat that observed score. This was an exposed comparison
of inquiry procedures, with no inference of structural invention.

[Design](design.md) · [Policies](selection.md) · [Results](tally.json) ·
[Acquisition review](review/bid_check.md) · [Judgment](review/market_check.md)
· [Residual uncertainty](resolution.json) · [Independent bound](review/resolution_review.md)

## Exact readings on new two-band scans

Each entry is out of 4,096 per law on the uniform stream. The same
particle estimator receives each policy's own ordered observations.
The first two scores also hold after refitting the polarity at 32 on
the frozen 16 graph. The last two instead fit from all 32 rows.

| Measurement policy | Dose 16 | Recovery 16 | New dose 32 | New recovery 32 |
|---|---:|---:|---:|---:|
| Passive |1311|1172|4096|3971|
| Coded |884|1382|3596|3480|
| Coverage |657|1123|4096|3616|
| Replay |26|880|3656|3341|
| Original menu entropy |2944|2833|4096|4034|
| Direct entropy |2275|2283|4096|4096|
| Disagreement |2275|2283|4096|4096|
| One-step simulation |3325|2792|4096|4038|
| Paired simulation |3241|3384|4096|4038|
| **Learned paired value** |**3126**|**2798**|**4096**|**4096**|
| Learned immediate value |3573|2792|4096|4096|
| Initial |467|1518|4096|3933|
| 100 lessons |2984|2365|4096|4029|
| Rotated credit |1284|1966|3889|3822|
| Trained blind |1324|1132|3989|3686|

The prespecified learned policy trails paired simulation by 2.81
and 14.31 percentage points. Only eight groups are independent.
For both contrasts the conservative simultaneous intervals across
180 comparisons cover the full range. Even the descriptive paired
bootstrap intervals include zero. The simpler learned immediate
policy gained 447 dose hits over the learned paired one while losing
six recovery hits. The two entropy-search and disagreement schedules
produced identical transcripts on every case. They do not give two
independent estimates of policy effectiveness.

## Why the practice result did not settle the deployment question

[Practice](course.md) rewarded a question conditional on a particular
coded companion. Under [full conditional scoring](review/full_reward.md)
the fitted preference improved over direct simulation by 0.243 points
immediately and 0.130 with the companion. [Matching update counts](steps.md)
showed that repeating 100 lessons recovers most of the gain of 1,000
lessons over the early checkpoint.

On the 16 changed paths the learned policy never subsequently bought
the specified companion in 112 opportunities, even checking algebraic
equivalence of its count function on arbitrary binary fields. The
buyer replanned. This does not exclude other words equivalent on its
remaining support. The measured conditional utility describes a
different continuation from the one executed. The conventional paired
policy also rarely bought its companion. No causal claim that enforcing
the second action would improve the score.

The two paired policies differed on 117 of 128 paid choices, including
different observations after the first divergence. On identical
prefixes and menus they differed on 16 of 27 decisions, or 12 of
19 distinct prefixes after deduplication. Learned credit assigned
zero empirical probability to 16 of its 128 observed readings, 14
despite a perfect fit to the preceding evidence. The log loss of those
events is infinite. The finite subtotal in the archive excludes them.
The fixed buyers record only a point prediction of the old rule.
Their zero counts do not measure the same posterior failure.

## What better inference could recover

At 16 on the learned paths, the particle bank contained the actual
observable map and law on 14 of 16 cases and selected it on eight.
The constrained inverse obtained 3,415 and 2,424 uniform hits, the
dense projection 3,079 and 2,842. On the structured scans the particle
fit got 3,156 dose and 2,804 recovery at 16. The late particle fit
selected the correct behavior in all 16 cases. Protected old and
recoded paths remain exact by construction. No safety result follows.

To separate these observed outcomes from the information in the
measurements, the [conditional diagnostic](resolution.md) used additional
search on incomplete histories. Of 80 changed histories across five
policies, 74 were reported complete. For the learned policy only
group 106 recovery remained incomplete. Keep that case with a full
unknown interval. For the given prior and finite uniform inputs, the
following bounds average over every possible later reply vector.
The class labels group the histories. The inverse had to consider
both sensor laws.

| Histories for the learned policy | Best early prediction, upper | Late single program, lower | Lower difference |
|---|---:|---:|---:|
| Dose |79.994%|100%|20.00 pp|
| Recovery |77.105%|87.471%|10.36 pp|
| Combined |78.549%|93.735%|15.18 pp|

Endpoints are conservatively rounded. These calculations rely on the
exhaustiveness flags of the constrained search. An independent reader
reconstructed all 1,266 reported profiles and 1,020 late cells from
the 74 complete histories, including weights and the choice of one
physical medoid per cell. No bound on a different policy or new
recipients. The additional search does not replace any earlier score.

## Work, checks and follow-up

There were 480 paths, 15,360 paid words, 491,520 pulses, 832 distinct
fits and 128 identical-transcript reuses. Buyer time was 361.69 CPU
seconds within 2,239.89 for purchases and fits. The review counts an
additional 28,704 old-rule row predictions omitted by the menu counter.
Grading took another 554.17 CPU seconds, 21,120 grade entries and
303,759,360 frames. The explanatory inverse and conditional computation
used 41.95 more CPU seconds. The original inverse returned no program
on 13 distinct fits. Their 26 missing grades stay in the denominator.
Three distinct particle fits had positive residuals. Peak reported
purchase process memory was 370,400 KiB. Training, diagnostic practice,
build, development and verification costs are separate. No matched
end-to-end efficiency or retention claim.

The [purchase reader](review/bid_check.md) replayed all receipt
checks and a subset of 16 detailed rank decisions. The separate
[grade reader](review/market_check.md) reassembled every grade
and comparison. This is internal verification. Neither the study nor
the original G2 result earns promotion. Preserve the conventional
estimators, all learned failures and the earlier [failed projection](learning.md).
There is no further strip panel. A new structural method must test
whether its search can actually create a missing state update before
attempting to learn a buyer around it.

From evidence with one numerical thread, use the archived data.

```sh
sha256sum -c strata/market.sha256
sha256sum -c strata/resolve.sha256
python -m strata.tally | cmp - strata/tally.json
python -m strata.resolution summary | cmp - strata/resolution.json
python -m strata.review.bid_check | cmp - strata/review/bid_check.json
python -B strata/review/market_check.py | cmp - strata/review/market_check.json
python -m strata.review.check_resolution | cmp - strata/review/resolution_audit.json
```

For a timed reproduction after the [training procedure](course.md),
use separate scratch with the criterion checkpoints and no later
outputs. Use the same runtime, Z3 library and compiler as the pilot.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export STRATA_POOL_LIB="$PWD/strata/.cache/strip.so"
export STRATA_PROBE_LIB="$PWD/strata/.cache/probe.so"
export STRATA_VALUE_LIB="$PWD/strata/.cache/value.so"
g++ -O3 -std=c++17 -march=native -fPIC -shared strata/pooled.cpp -o "$STRATA_POOL_LIB"
g++ -O3 -std=c++17 -fPIC -shared strata/probe.cpp -o "$STRATA_PROBE_LIB"
g++ -O3 -std=c++17 -fPIC -shared strata/value.cpp -o "$STRATA_VALUE_LIB"
python -m strata.market 100 101 102 103 104 105 106 107
python -m strata.clear 100 101 102 103 104 105 106 107
python -m strata.resolution 100 101 102 103 104 105 106 107
```
