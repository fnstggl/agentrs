# What later purchases add under the Static flow policy

The mean fresh-32 gain over freezing at 16 and refitting the display at 32 was **.0413633**. The simulation interval [.028587, .048100] lies below 1/18. Of 2,048 independent synthetic Static profiles, 139 individually reached 1/18 and none regressed. This estimate concerns this purchase and completion method under the specified uniform Static prior. It places no ceiling on other methods and says nothing about Sticky. I implemented Flow and reused the policy and ranking optimizer here. These are additional checks of that implementation, without an independent implementation of the policy.

## Endpoints and refit

For every synthetic profile, compute all 255 Static output histograms by minimizing each voter's priority among available items. Integrate over final menus. The per-menu mass is 1/510, plus 1/(6 choose(8,m)) for each offer of size m from two through four. This gives exact conditional expected quality on the fresh law for each fixed profile. Reproduce paid replies and verify exact early agreement, then fit all eight display shifts on all 32 replies using physical bin order for ties. The head at 16 and the fresh head at 32 must be exact due to the singleton anchors and complete paid agreement. The estimated mean qualities were .956185 frozen at 16, .956185 after refitting and .997548 fresh at 32.

The reader also rebuilds known vote counts directly by subset, without using the completion's assignment of individual paths. Subtract known votes from each outgoing tally and add each resolved vote to every subset that still offers that item. For a goal menu of size m with n unresolved voters, each offered bin has a Binomial(n,1/m) additional count. Summing its expected absolute deviations agrees with every reported completion expectation. The mean conditional qualities are .955966 at 16 and .997542 at 32.

On each paid menu the true frozen candidate can miss by at most twice the number of unresolved votes. Any other rotation must pay at least twice the larger of the mass it places outside the menu and its summed shortfall against known votes. Summed over 32 orders the smallest wrong-shift lower bound exceeded the correct upper bound by at least 120 bin-error units. This certificate uses the realized offer schedule and only the replies at 16. All 2,048 refits kept the original shift.

## Finite simulation

The paired gap includes actual refitted heads in every run. Split it into positive and negative parts in [0,1]. On each part use a two-sided empirical Bernstein interval with error probability .02, by applying the one-sided bound to both X and 1−X. For sample variance V with divisor n−1, the radius is

```
sqrt(2 V log(4/.02)/n) + 7 log(4/.02)/(3(n−1)).
```

Clip to [0,1] before subtraction. Zero rotation changes give a one-sided binomial upper bound of 1−.01^(1/n) = .002247 on their prior probability. A union bound covers both intervals and the rate at 95%. Randomness is across synthetic installations. There is no goal-sampling error. No development or reserved records enter the calculation.

The initial replay took approximately 57 CPU seconds. From the evidence root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest assortment.review.test_flow_gap
python -B -m assortment.review.flow_gap | cmp - assortment/review/flow_gap.json
```
