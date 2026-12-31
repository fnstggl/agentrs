# How much can one total reveal?

This is a prior calculation and a synthetic feasibility check. The analysis uses no campaign observations. Run from the evidence root with one numerical thread.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m fares.review.ability
python -B -m unittest fares.review.test_ability
```

The recorded run used 4.88 CPU seconds and 104,588 KiB peak RSS. This includes the exhaustive information audit. It is separate from the cost of a buyer or fit.

## Identifiability and useful interventions

There are 24! / (6!⁴ 4!) = 96,197,645,544 unlabeled partitions, or 36.4853 bits, at each law. Each changed law gives clean absolute anchor prices 8 and 4. A two-boarding prefix with gap one identifies whether two routes share a ticket. A third boarding is necessary and sufficient to tell Issue from Extend. Three copies of a route at gaps two, two cost 2 or 1 respectively. Pad both probes with gaps four to keep the contrast. Thus no two partitions give the same complete clean behavior, and the known independent noise preserves identifiability because the clean symbol remains the unique mode.

* Four pairs at delays (4,1) reset separately and reveal a count of equality bits. Test one pair once, another twice and a known repeated route once. The price decodes both bits under either law.
* For Extend use routes i,a,j,a,k,a,k,a with gap two. Only the predecessor can matter. Price is 8 minus equality with a weighted 1,2,4 for i,j,k respectively. With three known distinct reference groups this also locates a in one of four groups.
* A clean Issue bill is in 2..8 since an issuance can cover at most four boardings. Extend can reach 1..8. The same order reaches both full alphabets as partitions vary. The receipt gives explicit five-route assignments. Any listed assignment extends to balanced groups.

## Finite adaptive converse

Give the investigator the law and sign for free. At most n=14 or 30 orders remain informative. Let m be the maximum clean alphabet size of an action. Pad every action with unused labels to m and relabel its symbols before the observation, retaining the labels for the original decoder. Other symbols act as erasures, equally likely under every hypothesis. Conditional on a pattern of k nonerased positions and specified erasure symbols, an adaptive tree has mᵏ nonerasure transcripts. For any true partition, exactly C(k,e)(m−1)ᵉ of those transcripts make e in-alphabet mistakes. At each nonerased step one choice agrees and m−1 disagree, including after mistakes. Unconditioned likelihood for each such transcript with the given erasures is 72^(k−e)/80ⁿ. A deterministic decoder may count at most mᵏ successes across all partitions. Fill these seats with the highest likelihoods first, multiply by C(n,k)(9−m)^(n−k), sum over k and divide by the partition count. Independent algorithm randomness cannot improve this upper bound.

| Max clean symbols | Exact recovery ceiling at 16 | At 32 |
|---|---:|---:|
| 2, single comparisons | 0.000000076 | 0.001966 |
| 4, two encoded bits | 0.000813 | 0.983502 |
| 5, count of four | 0.016944 | 0.997824 |
| 7, Issue | 0.339315 | 0.999842 |
| 8, Extend | 0.421139 | 0.999941 |

Each displayed entry rounds upward. The 32-order bounds leave considerable uncertainty about attainable performance. Any finite unsigned observation sequence has positive probability under every partition.

## First-order information

Enumerate all 4,140 route equality patterns and 964 distinct calendars. A calendar records for each boarding the count of previous positions still within three time units. For r distinct routes, a canonical assignment to j groups of multiplicities s_i has probability (4)_j ∏(6)_{s_i} / (24)_r with falling factorials. The accumulated counts are exact integers below 2⁵³. With clean probabilities p, noisy symbol probabilities are (1+71p)/80. Subtracting the noise entropy gives information in bits. Floating-point ranking can choose among tied maximizers.

| Known sign, prior | Best initial bits | Example tokens |
|---|---:|---|
| Issue | 1.676388 | 0 4 8 1 4 8 13 17 |
| Extend | 2.111130 | 0 5 8 0 12 4 9 0 |
| Equal law mixture | 2.031349 | 0 4 9 0 4 12 8 0 |

Subadditivity bounds the information of 14 **nonadaptive** purchases by 14 times the corresponding maximum. Adaptive queries can use a changed posterior.

## Score and calibration limits

True and predicted partitions differing on any route must split at least two of the four true groups, losing at least 5 unordered within-group pairs each and gaining the same number elsewhere. On a random uniform-route pair the two signed discrepancies are equiprobable. Their combined probability, including the internal gap, is at least (40/576)(3/4). Agreement has probability over one half. Split a 12-step journey into six pairs and isolate the first pair bounded by gaps four or the journey endpoints. The five boundary gaps yield an isolated pair with probability 511/1024. Given the boundary pattern, its bill difference is independent of the remainder. A zero remainder gives at least the stated discrepancy probability in expected capped units. A nonzero remainder costs at least one unit on pair agreement. This gives a conservative **population** score loss of at least 0.0032488, including the half weight of the first stratum and division by four, for a wrong partition under either changed law. Opposite signs only increase the error. For example, if a grouped program is mandatory on every trial, the Issue 16-order expected loss floor from partition errors alone is about 0.00215. This is far too weak to exclude .90, and makes no guarantee on realized finite grades.

For a fixed grouped graph every nonzero reply favors the true sign or ties. The anchor error is strictly lower for the right sign if either observed magnitude lies within three of its corresponding prediction. A tie requires magnitudes 0..4 then 0 or 8. Its probability is at most 5×2/80² = 1/640, even after graph selection. Hence the probability of repairing a negative sign at 32 is at most this for procedures always emitting a grouped graph. Positive sign wins ties already. On the true graph any correct anchor or later observation suffices, giving the stronger 0.1¹⁶ tie bound. Refitting this sign cannot repair faulty memberships.

## Small exact posterior

Eight synthetic routes in four pairs yield 105 partitions per law. Grant the sign and omit the two uninformative anchors. Enumerate all 210 equally likely hypotheses, with posterior weight proportional to 72 to the power of the number of matches. The entropy policy maximizes conditional information over a fixed 129-order menu, allowing repeats. It includes 32 uniform orders, 32 relabelings per known-law optimum, 32 reset pair orders and a repeated-route clock test. Uniform uses the first 30 in order. Both report the first maximum-weight hypothesis in enumeration order, which favors Issue on cross-law ties. The receipt includes ties and grade on 128 synthetic journeys per stratum.

With one matched noise tape per hypothesis, entropy recovered 210/210 at both horizons, uniform 193/210 then 207/210. The same entropy rule also recovered all on clean observations. The posterior is exhaustive for this small model. Noise tapes and test journeys are sampled, and ties and near-ties can affect decisions. This experiment illustrates high quality despite imperfect exact recovery. It establishes no full-scale ceiling or performance claim.
