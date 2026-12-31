# Ring identifiability and information limits

These calculations use the abstract prior and independent synthetic histories. The bounds concern a **single** purchase history, with its own fresh observations. They exclude access to other devices, buyers or goals sharing random draws. Quality refers to population expectation over the specified fresh law. There is no bound on any particular finite set of devices.

## Which behaviors differ?

Fix positive query polarity. Structural devices start with probability 1/2. Controls start at an extreme, and their address-wise first responses separate the 22 control behaviors in distribution. For Recent, poll j, observe +1 and then poll i. The second conditional probability is 1/2+h/4 exactly at an edge and 1/2 otherwise. Agreement always gives 1/2 through two polls. Two different prior sites j,k displaying +1 give Agreement probability 1/2+h/4 at i precisely when {j,k} is its neighbor pair. These conditions have positive probability. They identify signs and all undirected edges, giving 9!/2 rings and 725,760 structural behaviors. Rotation and reversal are the only ring ambiguities. Two polls are necessary for distinct Recent rings, three for Agreement. With neighbors displaying −1 then +1, Recent and Agreement have opposite directions.

Every vector of noisy answers has positive probability under every model. Coupling the same buyer randomness, any realized transcript also occurs under every alternative. Even adaptive finite purchases cannot guarantee exact recovery.

## Fresh score of a committed ring

Conditional on fresh addresses, earlier responses are independent fair signs after averaging over the independent query polarities. For any past, averaging the two polarities gives 1/2 at the next site. Let t range from 0 to 23 and average these quantities over t.

* a = mean[1 − .8^t] = .792650493 is the Recent squared norm.
* b = mean[1 − 2 × .9^t + .8^t] = .440488210 is the Agreement squared norm.
* c = mean[(1 − .7^t)/3] = .287045907 is the Recent inner product for neighbor pairs sharing one site. That site must be most recent among the union of three.

Distinct Agreement pairs and different laws have zero inner product by independence of the signs and parity. Disjoint Recent pairs also have zero product in expectation. Average across ten sites. Quality loss equals (true squared norm + candidate squared norm − twice the inner product) / 4. The correct orientation maximizes expected quality even for the wrong complete ring. Neutral loses a/4 or b/4.

A different cycle changes at least four local pairs. The symmetric difference alternates removed and added edges and needs at least four vertices. Reversing sites 1 and 2 of the identity cycle realizes four changes each with one common neighbor. The closest wrong ring therefore loses .2(a−c) = .101121 or .2b = .088098. No incorrect complete same-law ring reaches .95 in expectation.

## Exact upper limits

Grant the law and sign. Compare the actual history distribution P to Q where every purchased response is fair and independent of the ring. A poll is active when the true direction is nonzero. For Uniform, active counts depend only on the ring and addresses. Count every reset word by the set of seen sites and accumulated active count. The compulsory orders contribute zero. Convolve the count histogram for the remaining orders. Conditional on A active polls, the number J agreeing with the direction has binomial parameter 3/4 under P and 1/2 under Q. The likelihood ratio is 3^J/2^A.

Under Q the hidden ring stays uniform given any output decision. Its quality against any selected complete same-law ring has the same distribution by relabeling. To upper-bound the P mean, match the highest Q quality quantiles to the highest likelihood ratios. This maximizing coupling follows by exchanging inverted pairs. For exact success retain only the top 1/181,440 mass. The integer counts and rational sums in beacon_info.py allow fractional boundary allocations.

For arbitrary adaptive schedules, pad with hidden independent sign observations up to 11 active polls per free order for Recent or 10 for Agreement. The active indicator is determined before its answer. At each next active trial, including padding, the agreement probability is constant given the past. Thus the padded count has the stated binomial law with the maximal total. No padding is exposed. The same coupling gives the following upper bounds, rounded upward.

| Law and orders | Uniform exact | Uniform complete quality | Any adaptive exact |
|---|---:|---:|---:|
| Recent 16 | .798770 | .977396 | .980723 |
| Recent 32 | .999627 | .999962 | .999999 |
| Agreement 16 | .061349 | .867924 | .960795 |
| Agreement 32 | .440039 | .940152 | .999999 |

For arbitrary real forecasts using bought evidence, current and past addresses, earlier responses and **only the current polarity**, a posterior ring draw incurs twice the mean-square loss of the posterior mean. This follows because the earlier responses with past polarities integrated out are independent of the true ring. Thus at 16 Uniform Agreement orders these forecasts have quality at most (1 + .86792315204)/2 = .93396157602. This argument excludes additional within-word information from past polarities.

## Learning while a fresh word unfolds

online_risk.py enumerates all 181,440 rings with the law and sign granted. It draws 1,024 independent synthetic layouts, Uniform words and thresholds. Each history has 32 resets, 448 moves and 384 replies, shared across laws and cutoffs. One new 24-poll trajectory per history estimates fresh performance. Positive sign suffices by symmetry. ring_online.cpp computes the paid likelihood and then the posterior before each new response. Float64 summation is used. Tests compare against a separate rational posterior on all seven induced three-site graph possibilities and mutate current and future responses. Direction ties choose neutral at exactly ±1/2, with possible floating-point sensitivity near a tie.

The paid predictor holds the posterior fixed and uses the current visible site records. The online version additionally updates on the previous test polarities and outcomes in this fresh word. For conditional mean m and second moment v, direction u has expected loss (v + u² − 2um)/4. Compare the mean itself and its nearest ternary action. This is a theoretical decision calculation, with no executable size or timing claim. It does not consume later purchases through a free sign choice at the 16 deadline.

| Law and orders | Paid ternary | Online ternary | Mean gain | Final six gain | Online continuous |
|---|---:|---:|---:|---:|---:|
| Recent 16 | .89955 | .91312 | .01357 | .02565 | .92514 |
| Recent 32 | .98091 | .98450 | .00359 | .00748 | .98650 |
| Agreement 16 | .89152 | .89507 | .00355 | .01019 | .90535 |
| Agreement 32 | .91213 | .92046 | .00833 | .02200 | .93165 |

The original receipt inverts bounded-variable Chernoff tails with log(1600) for two tails of 40 estimates. The independent unit is a whole history. A separate support refinement in risk_support.py uses the same histories, no second sample. It uses log(2080) for a simultaneous family allowing 52 quantities at 95%. The two receipts have separate interval conventions.

Both optimal online scores lie in [.75,1] by comparison with neutral. For ternary gain, t previous fresh polls supply likelihood ratios across rings at most L = 3^max(0,t−r), with r = 1 or 2 inactive initial polls. The odds of (1+m)/2 can move by at most this factor by positive reweighting. With a paid +1 action the updated mean is at least l = (3−L)/(3+L). With paid neutral its magnitude is at most u = (3L−1)/(3L+1). Symmetry handles −1. The tick gain is bounded by max(0,−l,(1−2l)/4,(2u−1)/4). Average these deterministic maxima to bound each history's gain.

The refined upper endpoints for mean ternary gain are .030913 and .015002 for Recent, .014514 and .022536 for Agreement. Online information helps but the all-tick gains appear smaller than .03125. In this simulation even the continuous online mean has upper quality endpoints below .95 except for Recent at 32. These are sampling bounds under the granted information and Uniform design. They do not preclude successful directed acquisition or larger gains with a different prior.

## Replay

From the evidence root, use one CPU. Numerical sums can vary slightly across platforms. The all-ring run takes about 90 CPU seconds.

```sh
g++ -O3 -ffp-contract=off -std=c++17 -shared -fPIC beacons/review/ring_online.cpp -o /tmp/beacon_online.so
BEACON_ONLINE=/tmp/beacon_online.so python -B -m unittest beacons.review.test_beacon_math
python -B -m beacons.review.beacon_info | cmp - beacons/review/beacon_info.json
python -B -m beacons.review.online_risk /tmp/beacon_online.so | cmp - beacons/review/online_risk.json
python -B -m beacons.review.risk_support | cmp - beacons/review/risk_support.json
```
