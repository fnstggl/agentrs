# What two and three pulses reveal

Independent synthetic diagnostics. No study histories, scoring draws, implementation code or training records were used.

## Timing and identifiability

Write L_a(h) = floor(((4−a)h+2)/4). A routed bit adds exactly 2a to L. From reset, drive white and then black on the same preset, using a full second mask. For every speed a, L_a(2a)=2 and L_a(a)=1. The second unscaled sum is thus 10 for Fade, 5 for Trail and zero for instantaneous routing. A legal third order starts [1023,31] and has four arbitrary trailing commands. Subtract the mean of the eleven black opening readings, then threshold the absolute difference at 2.125 and 7.125. Gaussian tails with standard deviation .8 sqrt(12/11) give worst-case error bounds 1.10%, 5.55% and 5.00% for instantaneous, Trail and Fade respectively, using the public gain range.

In the noiseless mean function the black meter fixes bias, and this second tick fixes the dynamic law and signed gain. Instantaneous gain comes from the white opening. At tick one a single-site mask and singleton drive identify each input and speed by the nonzero reading 2a after calibration. Any older map agrees through tick two. To distinguish r from s as the older source of channel j, use the same preset three times. Drive r on, s off and j on precisely when a_j=3, via the known permutation. Use two black drives next and read j. Writing d for the first bit at j, the third residual is L_{a_j}(d+a_r) versus L_{a_j}(d). All nine speed combinations differ by at least one. Pad to six commands. These are shortest older-source separators. The identity permutation of Route shares the literal dynamics. Otherwise different dynamic parameters are distinguishable on some legal order. With Gaussian noise every finite tape has overlapping likelihoods, so this is a statement about the family of mean functions.

## A schedule-specific alias

Under independent uniform free commands, condition on a preset being visited k times. Its five input columns have independent uniform codes among D=2^k strings. Columns sharing a code can be permuted without changing any paid state, even in Trail. The openings cannot distinguish them. With multiplicities n_j there are H=product(n_j!) equally likely exchanges. Exact recovery of the whole function is bounded above by the reciprocal of the product of H across the eight presets, even if all other parameters and all code classes were disclosed.

The calculation sums over preset counts by a binomial recurrence. For one preset the number of assignments with no collision is (D)_5. To sum 120/H, partition the five column labels by multiplicity, count the choices of occupied codes, and multiply by (120/H)^2. One factor counts the assignments, the other is their weight. Divide the eight-preset result by 120^8 and by 256^n for n free ticks. Read masks cancel.

| Orders | Any collision | Maximum exact recovery from this argument | Upper bound on expected Q |
|---|---:|---:|---:|
| 16 | 27.2678% | 84.8286% | .998062 |
| 32 | .07155% | 99.9641% | .999995 |

For each affected preset fix one colliding pair using only the paid inputs. Pair each possible world with its swap. On the first fresh tick at this preset with unequal pair bits, histories in the pair agree up to the update. The probability of such a tick by length L is 1−(15/16)^L. The absolute meter gap averaged over independent read bits equals |gain| max(a_i,a_j), with prior mean 22/9. The maximum gap is 6.9, so the triangular reward implies at least gap/16 mean loss across the two worlds, even with an unrestricted real forecast. These first events for different presets occupy different ticks. Sum over affected presets and both lengths, then divide by 28. The resulting weak Q limits illustrate why parameter ambiguity alone is insufficient evidence of large forecast error.

Distinct index-code drives 10, 12, 16 in each preset remove these exchange symmetries. The synthetic coded schedule uses these three and their complements at each preset in eight cyclic orders after the third order. All remaining fields start from the independent uniform schedule, replacing only the initial white-black probe and those eight orders. Other ambiguity and noise remain.

## Calibration and structural uncertainty

Eight paired synthetic installations, independent of the study. For a fixed structure let z be its paid sums, w the true paid sums, and s,t their fresh counterparts. Conditional on the fixed inputs, the fitted error is normal with mean

    gain × (mean(w) + (s−mean(z)) cov(z,w)/var(z) − t)

and variance .8² times 1/N + (s−mean(z))² / sum((z−mean(z))²), with the entire sum inside the multiplier. All tested designs have nonzero variance. Integration against the triangular reward gives exact noise-averaged Q for each fixed comparison. This formula does not cover noise-dependent structure selection or adaptive design.

| Independent uniform orders | 16 | 32 |
|---|---:|---:|
| True Fade structure | .98891 | .99206 |
| True Trail structure | .98858 | .99181 |
| Trail with every older source changed to its next legal source | .85974 | .86228 |
| Trail represented by Fade with correct preset rows | .83007 | .82942 |

Correcting the linear head on an incorrect graph left substantial deficits in these examples. The wrong structures use evaluator information to isolate effects. They are not estimates of a buyer's performance.

Two separate conditional calculations reveal the law, calibration and all but one hidden block. Each uses the recorded synthetic noise and all paid observations informative about that block. One hides the entire older map, enumerating 1,024 states. The other hides the least-visited preset row at 16, breaking ties by lowest index and using the same row at 32. This has 120×243 states. Prior weights in either calculation are uniform. The decoder can select any real forecast separately at each fresh tick. The optimum summed weighted triangular reward is achieved at a support center because all downward slope changes are at centers. The reported upper value gives the omitted posterior tail its full mass. Each discarded atom has weight at most 10^−12. The largest total discarded mass was below 5×10^−10, aside from floating-point roundoff.

For Trail on uniform orders, mean optimal conditional Q was .999955 at 16 when only older links were hidden. Hiding one preset row gave .98420 at 16 and .99930 at 32, with mean maximum row probability .430 and .957. These are different conditional experiments. They cannot be added or used as bounds on a fixed deployment panel. The result suggests testing joint preset uncertainty before attributing difficulty solely to older-source identification. The eight synthetic groups offer no population guarantee or proof that conventional search is saturated.

## Reproduce

Use Python and NumPy from the evidence root with single-thread numerical libraries.

    python -B -m afterglow.review.afterglow_limits
    python -B -m unittest afterglow.review.test_afterglow_limits

Five tests cover explicit orbital counts, isolated pulse separators, column swaps, vectorized recurrences against scalar evaluation and numerical integration. The standalone run used 33.45 CPU seconds and 34,908 KiB peak locally, across all diagnostic calculations. Runtime varies. These are evaluator computations outside a deployable fit. Each synthetic tape uses 32 resets, 448 moves, 192 preset fields, 1,920 binary fields and 192 scalar replies. The 16-order check takes a prefix of the same tape.
