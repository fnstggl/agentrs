# Conventional fit and whole-word buyer

This benchmark uses only ordered paid words and their eight displayed bits. No traces from the study were used to construct it. Every call starts anew. Rank arrays on export give the rank of each label at its own index. Label 0 always has rank 0. The four family indices are natural, single, majority without appeal and majority with appeal.

## Posterior approximation

For a proposed rule count the displayed positives and negatives among accepted tokens. Together with the prefix label totals these are sufficient for the likelihood. Integrate the 18 nuisance settings with equal mass by a log-sum-exp, caching just this two-dimensional statistic. Compute first and second moments of the low and high probabilities under the same conditional posterior.

Natural gets exact evidence. In each of the other families run two independently initialized populations from the uniform permutation prior. For a buy call use 64 particles per population and nine moves per level. For a fit use 224 and eighteen. Target an effective sample size of 58% for each new increment in inverse temperature, with minimum step 1/24 except at the end. Use systematic resampling. The rejuvenation kernel chooses short or arbitrary insertions, transpositions, interval reversal, global relabeling, exchanging a disagreeing label pair on two ballots or refreshing a ballot. Each move distribution has symmetric reverse probability. Conditional on the current temperature accept with the tempered likelihood ratio. Count continued self-transitions as proposals. Average the two normalizer estimates per family in probability space and apply prior masses .4, .2, .2, .2.

The control `map` is the highest likelihood point encountered in the family of greatest estimated posterior mass, with up to four greedy full insertion sweeps on each free family's leading point during a fit. `joint_point` separately maximizes the explored posterior mass per ordered rank tuple. The single and triple tuple denominators are 24! and (24!)³. These points can differ strongly. No enumeration, behavioral equivalence correction or global optimality guarantee is claimed.

## Predictive projection

Stratify 384 representatives from the weighted population and natural component. Compute a predictive mean on 320 synthetic words independently generated from the two stated 25-token laws, alternating equal numbers of the two. Each candidate uses its own fresh posterior head on the paid data. Propose the leading points, posterior representatives, a Borda aggregate, and single or triple orders improved by insertions on the posterior pairwise objective. The latter counts a changed vote only where it could change a majority. Refine by adjacent swaps and sampled edits. Coarse comparisons use the first 64 synthetic words. Compare finalists against the conditional point on all 320 by squared distance to the predictive mean. Emit only one program description. Projection can improve its proxy objective while reducing performance on another sample.

## Acquisition

After the two obligatory opening words use `[17,0,8,0,17,0,8,0,17]`. Under direct comparison, once 8 has challenged 17 the leader is the winner of that pair. Neither can displace that winner on this word. Under appeal, the intervening zeros make each subsequent nonzero challenger eligible against its predecessor. The last three nonzero challenges therefore give three mode votes, independent of the rankings.

On later calls construct ten candidate words from random starts. Greedily score all 25 possible tokens at each step using joint ideal-code entropy after convolution with an 8% symmetric channel and a small preference for leaders of intermediate strength. The entropy channel is a design heuristic. After a natural-family posterior estimate above .95 constrain the number of natural positive frames. The quota minimizes expected posterior squared error over all future positive and negative outcome counts, weighted by a 144-word synthetic estimate of the natural goal acceptance rate.

Score each entire word before acquisition. With 192 representatives and the full conditional sensor moments, form the covariance of the eight future displays and their cross-covariance with the latent displayed probabilities on twelve synthetic goal words. Cholesky whitening gives the reduction R in total expected squared error from the best linear update on these eight replies. Add `2.5 sqrt(R / max(.5,V))` to the joint entropy in nats, where V is total posterior goal variance across 288 events. The receipt stores per-event versions of R and V. The choice is greedy over a sampled menu and need not maximize information. The forecasts use full posterior sensor means. No partial replies enter the planner.

Each row in `forecasts` records the number of paid positive and negative displays on accepted tokens, the predicted eight-bit acceptance pattern on the chosen word with the first event in the least significant bit, and multiplicity. Together with the paid label totals this permits separate calculation of all eight reported probabilities. The tests implement this formula using integer posterior weights.

## Reproduction and scope

From the evidence directory, compile and run the optional smoke and unit tests with one CPU thread.

```sh
mkdir -p work/.cache
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared council/rival.cpp -o work/.cache/council_rival.so
python -B -m unittest council.test_council_rival
python -B -m council.council_smoke
```

`COUNCIL_RIVAL_LIB` optionally supplies an explicit library path. No CPU-specific compiler target was used. Tests ran under Linux x86-64 with GCC 14.2 and Python 3.12. Exact replay can depend on the numerical library. The independent fixture streams and four complete synthetic trajectories are engineering checks only. The smoke JSON lists Q at 16, frozen recalibration at 32 and 32 cold in that order. The four synthetic buyer runs used 0.47 to 0.80 single-thread CPU seconds each. The eight synthetic solves used 0.09 to 0.36 CPU seconds each. Those timings cover the API calls including reporting. They exclude the smoke simulator, D01 compiler and external judge. They do not guarantee latency on other hardware.

Work counters record candidate assessments by family, paid trace evaluations, unique cached likelihood cells, moves by proposal type, accepted proposals, annealing levels, proxy frames, entropy bins, candidate tokens, complete words and covariance work. `forecast_replays` counts the extra chosen-word replays for the forecast receipt. Quota evaluation adds a pass over the paid prefix and evaluates its full sensor weights. Runtime limits must be checked on each actual call. The finite populations can concentrate prematurely, miss modes or estimate family evidence inaccurately. All measurements and searches are repeated from the supplied prefix, with no retained state or inherited donor information.
