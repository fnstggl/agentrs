# Conditional expansion of rotation bindings

This supplied solver can use arbitrary legal orders. It only sees the paid tape. Each solve constructs its own catalogue, transition table and candidate population. No beam, head or search state from the buyer survives to a solve.

## Reading arbitrary histories

A pose is a rotation index and an old latch bit. Precompute the next pose for all 96 rotation, side and switch triples. Identity rotations can drop their side bit because both products agree for every incoming pose. The switch must remain, even on such an identity key. Holding is equivalent to the identity with no switch for these dynamics.

1. Label every reading by the subset of keys that have appeared in its order through the current tick. An empty subset needs no binding. Once a subset is known, all its readings can be simulated. This uses the command chronology even when keys are mixed.
2. Give each reading weight three, reduced to one for the same sensor repeated during a hold without a motion between them. Sum weights over subsets to obtain released weight W(S) for every set of bound keys. Compute D(S)=W(S)+max D(S minus k), over k in S, with D(empty)=0. Backtracking gives an order that maximizes cumulative released weight. This is a computable heuristic for early discrimination.
3. Run separate beams for replacement, fixed-frame products and switched products. At a layer expand each prefix with every binding of the next key. Execute all newly released segments, reconstructing the pose just before each segment from its already known prefix. Keep up to 384, 4,096 and 8,192 partial programs in the final fit, or 96, 256 and 384 during acquisition. Rank by squared error from calibrated ternary statistics. The sign is estimated from covariance. Restrict slope magnitude to [.90,1.10] and intercept to [−.3,.3] for ranking. If the intercept hits a bound, refit the slope there with that sign. Include the prior multiplicity of the omitted identity-side choice. Use an input-independent integer mixing function for otherwise tied rankings.
4. Bound work without changing the width. For a fixed sign the previous readings give an exact minimum squared error in the slope and intercept rectangle. Eliminate the intercept analytically, clamp the slope and then the intercept, and reoptimize the slope on the resulting face if necessary. Each new zero reading can only be predicted in [−.3,.3]. Each signed unit prediction lies between .6 and 1.4 in absolute value with the corresponding sign. Sum squared distances to the allowed intervals, even allowing a different calibration per new tick. Combine this relaxed lower bound with the prefix minimum and a credit for at most one additional free side bit. Abandon a child only when this bound is worse than an already available width-sized list, with a numerical margin. This check concerns the current layer. A finite beam can still lose the eventual winner. Orders of unusually large response magnitude disable the shortcut.
5. Include the two exact literal calibrations. Give the other programs Gaussian likelihood at their fitted calibration, divided by the size of their prior space on observed keys, with a local Gaussian area approximation for two estimated coefficients. Include the sign prior and identity multiplicity. Use equal prior masses on the five cases. This is approximate ranking. No tail correction is made for pruned programs, calibration boundaries or other observational aliases.

The **peak** nominee maximizes this individual weight. Draw 192 stratified representatives of the retained distribution, filling unobserved keys from their stated priors. Compare their uncalibrated trits on 48 common independent artificial paths evenly split between lengths 12 and 16. Score by average clipped agreement at unit gain. The **medoid** is the best among peak and these representatives. The primary nomination also tries exchanging each binding with a sampled alternative under the same law for up to three passes. The utility approximation omits calibration differences. Only one program is returned for a given nomination, to receive a fresh unrestricted head. The work log retains both alternatives.

## Inquiry policy

After the two openings introduce key 2, then key 3 and so on up to key 12. Require the new key among the first two commands of that order. Fill the remaining orders with any keys. Recompute a smaller beam on the complete preceding tape at each purchase. Take 112 stratified draws, tempering the weights to preserve alternatives. Distribute the new key across the catalogue using a fixed stride coprime to the three catalogue sizes. No answer to the current order is available while selecting its commands.

For every remaining prefix and key, evaluate all nine sensor locations. The objective averages 1−exp(−1.18 D) over pairs of sampled programs, where D sums the squared differences of their predicted signed trits across the proposed readings. This is a separation surrogate for the Gaussian sensor. Keep up to eight alternatives per depth, limiting repeated keys with identical gains. When all gains vanish, use seeded exploratory commands instead. Each order saves a digest of its prefix and proposed word, pre-response estimates, work counters and the selected search scores. The opening forecasts are zero-centered. All random numbers use local fixed seeds. No scorer data enter search or acquisition.

## Reproduction

From evidence with one numerical thread and the library destination available, run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    g++ -O3 -std=c++17 -march=native -fPIC -shared gimbal/review/rival.cpp -o work/.cache/gimbal/rival.so
    python -B -m unittest gimbal.review.test_rival
    python -B -m gimbal.review.rival_fixtures | cmp - gimbal/review/rival_fixtures.json

The library override is GIMBAL_RIVAL_LIB. The fixture driver emits measured maxima to standard error. The timing exercise covers the buyer and fresh solves without compiler lowering and external head fitting. The log counts subset arcs, full simulated ticks, attempted extensions, prefix and extension ticks, omitted identity variants, discarded children, lower-bound exits, artificial evaluation and query simulations. The pair count includes comparisons bypassed for coincident poses. It is an upper count on per-pair updates.

The exercise uses three local Python random seeds, independent of the study generator. Uniform draws independent commands. Step draws pairs involving key 1 and one other key. Up favors one newly available key with the rest from the previously available range. These synthetic test schedules do not reproduce any study purchases. Goals and noise are paired within fixture. To check behavioral equality, traverse reachable pairs of states from reset for the generating and nominated models. At each step any mismatched orientation can be witnessed by choosing a sensor location where the two matrices differ. Holds add no new states. A null contrast in the fixture receipt means exact agreement on every command history for that particular pair, regardless of binding identity. This does not certify that paid evidence uniquely determines the correct behavior.

## Engineering results

Each structural row pools all six synthetic installations (three paired draws), including failures. Mean Q at 16 and after refitting or rebuilding uses a separate ordinary head on every prefix.

| Input policy | All-path matches 16 | Q 16 | Frozen 32 | Rebuilt 32 | All-path matches 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 6/6 | .98717 | .98933 | .98933 | 6/6 |
| Uniform | 6/6 | .98298 | .98618 | .98618 | 6/6 |
| Step | 0/6 | .78905 | .79312 | .98834 | 6/6 |
| Up | 1/6 | .87378 | .87179 | .98469 | 6/6 |

At 32 the structure matched literally for four of the six in each row. The other two had an unobservable side flag on an identity key. All 12 control decisions across deadlines matched in behavior. In this exercise peak, medoid and projection tied at both deadlines under the adaptive and uniform designs. Earlier effects on the less informative schedules went in both directions. Finite synthetic successes give no worst-case guarantee and do not establish an active advantage over uniform inputs.

Native compilation with warnings enabled took 5.627 CPU seconds separately. Maximum observed CPU seconds were 2.419 for a buyer and 1.242 and 1.848 for fresh fits at the two deadlines. Linux peak resident memory in this fixture process was 30,300 KiB. Repeated timings and floating point decisions may vary with the toolchain.
