# Conditional inversion with a shared older board

This conventional method requires one preset throughout each paid order and all eight represented after the openings. Orders may vary every drive and mask. Other transcripts return a logged decline for the general solver. The specialist has no persistent fit, calibration, simulator, group input or hidden noise.

## Why conditioning is useful

The first eleven readings estimate the display bias. The sign of the difference between the first white reading and that average estimates the polarity. Express the remaining fit in this polarity. In the two dynamic laws the first two ticks after reset cannot depend on the older indices, since the previous-previous board is zero. The second tick can already distinguish the laws. Later ticks depend on the older mapping, fixed across presets.

At a specified mapping and calibration, resetting every order makes the local choices independent across presets. For each of the eight presets enumerate 120 input permutations times 243 speed assignments. A proposed profile produces an exact integer sequence z. Let t be the sign-adjusted readings. To score many calibrations, retain sums of z, z² and zt. The Gaussian log score at slope g and intercept b, up to a common constant, is minus

    sum(t²) − 2b sum(t) + N b² + g² sum(z²) + 2g b sum(z) − 2g sum(zt)

divided by 1.28. For a candidate older mapping, sum likelihoods within each preset, divide by 29,160 and multiply across presets. Average over the 1,024 equiprobable older mappings for Trail. The unrestricted combinatorial census at fixed calibration would use all 29,160 rows for each preset and older mapping. The implementation narrows this as follows.

1. Score all 120 static permutations with slope constrained to .85 through 1.15 after polarity, and bias to −2 through 2. Take a static shortcut when best total squared error is below 1.32 times the reading count. Identity maps use the literal graph. This is a noisy heuristic.
2. Initialize each dynamic law with a grid of seven gain and three bias values around the initial bias estimate. Use two weighted least squares updates. For the preliminary Trail profiles, use four cyclic older maps and temper the score denominator to 2.9. Rank rows by .65 times the smallest squared error plus .35 times the average over those contexts.
3. Keep 512, 224 or 96 Trail rows per preset with one, two or at least three discretionary orders respectively. Evaluate those rows under every legal older mapping. In each context drop rows at least 50 squared-error units behind the best at the preliminary calibration. For Fade all rows are available. Use six updates of conditional sufficient statistics and constrained regression for each law, then compare the laws and older contexts at their resulting calibrations. Terms more than 60 natural log units below the local best are zeroed.
4. Save the conditional best row per preset under the single most supported context as **peak**. Also draw 192 joint profiles from the two laws with equal starting weights and the retained conditional likelihoods. Use 64 synthetic jobs split evenly between 12 and 16 commands. Score a candidate by mean clipped agreement in brightness with these draws, scaled by each draw's fitted law gain. Begin with the best among peak and the samples. Greedily try one older link at a time and each distinct sampled row from that law at a time for up to three passes. The result is one legal graph. The score omits calibration differences between predicted and sampled programs. All deployment heads must be refitted by the ordinary independent regression on the paid tape.

The log includes preliminary and retained work, local profile counts discarded, exact mapping-row evaluations within the shortlist, approximate law weights, both empirical utilities and the output's unrestricted paid squared error. The projection can improve its own finite objective and still reduce fresh quality. Truncation, alternating calibration, sampled projections, score thresholds and the static shortcut preclude posterior optimality or a uniqueness claim. The compared log scores use fitted calibration points, without integrating over their uncertainty.

## Independently adaptive orders

After the two prescribed openings, visit each preset once and then a second time in adaptive order. Prioritize disagreement divided by the squared visit count with a small coverage term. After the second pass the rule can revisit uncertain presets up to six times. The design maintains separate sufficient statistics for one Fade and four cyclic Trail contexts per local profile. Updating a preset refreshes its contribution to two running regression estimates and heuristic context weights. The design uses softened likelihoods and a mixture with uniform older-map draws to guard against overconfidence in a cyclic surrogate. Its numbers are inquiry priorities, without a calibrated probability guarantee.

For a selected preset draw 384 hypothetical responses, pair them, and emphasize uncertain routing, then speed, then older links. At each of six positions consider all 32 drives and 31 nonempty masks. Maximize weighted separation 1−exp(−Δ²/3.4) for the predicted difference Δ of each pair. Attenuate its weight by .045+.955 exp(−Δ²/3.4) before the next command. Simulate this entire order using only the past answers. A tie at zero gain permits a seeded exploratory action. A likely static response between completed orders four and seven switches the remaining schedule to seeded rotating coverage with static forecasts. Each decision saves six predicted readings, cumulative counts and a commitment to prior words, answers and next word before receiving its answers. Static and design scores do not replace actual CPU billing.

## Reproduction on separate synthetic fixtures

With a single numerical thread, in the evidence directory with the library destination available, run

    g++ -O3 -std=c++17 -march=native -fPIC -shared afterglow/review/rival.cpp -o work/.cache/afterglow/rival.so
    python -B -m unittest afterglow.review.test_rival
    python -B -m afterglow.review.rival_fixtures | cmp - afterglow/review/rival_fixtures.json

The optional library override is AFTERGLOW_RIVAL_LIB. The fixture driver prints separately measured maxima to standard error. The original readings in rival_cost.json are CPU seconds and Linux peak resident KiB in the combined fixture process. They omit native build, graph compilation and head fitting. This is an engineering exercise with Python pseudo-random draws independent of the development generators. It reuses the same fixture noise across homogeneous random and adaptive purchases. Each performance comparison uses a separate direct simulator and independent regression. The frozen field always describes the program picked at 16 with freshly fitted coefficients at the evaluated prefix. The known field gives the true shape the same refit. No aggregate result on these fixtures is an inference about the development groups.

On the six paired synthetic fixtures the following means include all cases.

| Policy | Law | Picked 16 | Peak 16 | Frozen at 32 | Rebuilt 32 | Known at 32 | Exact structures at 32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random within preset | Fade | .83520 | .81733 | .83238 | .98045 | .98797 | 3/6 |
| Random within preset | Trail | .83096 | .81731 | .83378 | .98397 | .98827 | 3/6 |
| Adaptive | Fade | .91700 | .91676 | .91819 | .98518 | .98518 | 6/6 |
| Adaptive | Trail | .92099 | .92418 | .91426 | .98675 | .98821 | 5/6 |

None of the 16-order structural programs matched every true parameter. For the adaptive 16-order fits, projection improved three, tied five and reduced four scores versus peak. All twelve literal or single-permutation controls matched at both deadlines. The native build on this run took 4.184 process CPU seconds separately. The observed maxima were .930 seconds for acquisition, 2.156 and 1.447 for the two fits, with 151,468 KiB peak resident memory. These measurements are examples of resource use without a universal timing guarantee.
