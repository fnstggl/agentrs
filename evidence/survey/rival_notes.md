# Conventional adaptive solver and checks

Build and test from the evidence root with a single CPU thread.

```
mkdir -p work/.cache/survey
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared survey/rival.cpp -o work/.cache/survey/rival.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest survey.rival_fixtures
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m survey.rival_fixtures
g++ -std=c++17 -O2 -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover=all survey/rival_invariants.cpp -o work/.cache/survey/check_rival
work/.cache/survey/check_rival
```

Use `survey.rival.buy(x,y)` and `survey.rival.solve(x,y)`. The solver uses a fixed pseudorandom tape indexed by the call type and prefix length. The synthetic fixture clocks measure the individual runs and can vary. The original acquisition developer checked this implementation on disjoint inputs. This is no independent validation of deployment results.

## What is observable

Each nonstationary response constrains the product of two binary signs to +1 or −1. The graph of a single path connects every visited site because each comparison attaches its next site to an earlier one. For each hypothesized rule, cycle contradictions eliminate that rule. A surviving graph fixes all visited signs up to a simultaneous reversal in each component. Stationary calibration gives no site information. The algorithm returns a compatible simple control when available.

The first nonstationary order is a straight eastward path. Before a path's first changed comparison, all its previous sites have the launch sign. That change gives an actual crossing between consecutive sites. While both rules remain viable the buyer uses this crossing, reversal and forward again. Lag reads 2,1,1 and Run reads 2,2,2 after removing display sign. A key on the outward direction gives 2,1,2. When no crossing is known the buyer covers the other directions and explores new locations. Purchases are committed as whole paths.

On a known rule the buyer samples 128 conditional sign fields. It scores each unmeasured site by empirical uncertainty, spatial coverage and estimated improvement for nearby comparisons. For comparison sign D and potential site sign Y, revealing Y increases the expected absolute posterior mean of D by max(0, |E[DY]| − |E[D]|). This follows by adding the two conditional contributions. The path score only approximates joint value. It includes a redundancy penalty and permits contact with previously visited sites anywhere along the new order. Four partial paths at each endpoint and anchor status are retained. The result keeps a common phase when the previous paths were connected.

An early geometric alternative followed a regular helical scan with a diagnostic at the freeze. On exploratory disjoint fixtures it was weaker on Lag at 16 and similar on Run. I kept the adaptive overlap procedure. The separate receipt uses fresh fixtures after choosing the implementation.

## Continuous field and projection

The normalized covariance is the toroidal autocorrelation of the radius-six separable Gaussian filter. For given measured signs, use harmonic movement of the latent field f with independent covariance-matched Gaussian velocity v. At time t the field is f cos t + v sin t. The smallest coordinate ratio v_i/f_i determines the first collision. At site i replace velocity by v − 2 v_i K[:,i]/K[i,i]. In whitened coordinates this is specular reflection. The sampler initializes in the specified signs and uses random flight durations between .375 and .625 times pi. Rounding at boundaries uses a magnitude of 1e-14. A flight exceeding 3,000 collision iterations or violating a sign is reset and counted. Finite warmup and sampling are not a mixing certificate.

For disconnected phases or ambiguous rules, the original reconstruction uses three randomized spatial orderings with 1,536 particles each and sequential Gaussian conditioning by Cholesky with diagonal stabilization 1e−10. Draw a new component's initial phase from its first measured site. Further sites use a truncated normal and weight by the probability of the required sign. Resample at half effective sample size and retain ten phase draws per successful cloud. The `fallback` counter records clouds that lost all positive finite probability mass. Their log weight is set to −1e100. If all fail the phase vector defaults to all positive representatives. The method can miss important orientations even when this counter is zero. Relative phases are fixed within each subsequent reflected chain. Connected unambiguous data bypass the orientation approximation.

At fitting the solver uses 24 warmup flights per represented orientation and about 900 retained fields in total. Estimate expected pair products for the endpoint displacements under the public motion law. Lag includes one nearest-neighbor reading and 23 two-step displacements. For Run the probability of length k, averaged over the 24 steps, is p^(k−1) (1+(24−k)(1−p))/24, with p equal to .25 or .8125. Ignore self-comparisons. Contract paid parity components and maximize the variable signed edge objective by 56 starts and at most 32 passes of single and paired flips. The reported objective excludes contributions already fixed by the constraints. It is not a quality estimate.

## Disjoint tests

The native fixture compares displacement weights against a separate Markov recursion. Gaussian sign correlation equals twice the arcsine of the latent correlation divided by pi. For two constrained sites of opposite signs, the conditional mean sign at a third follows from pair correlations and sign symmetry. The measured errors were .0183 for the orientation correlation and at most .0176 across ten such conditional means. All three Python checks passed. No real pilot data entered these tests.

In `rival_fixtures.json`, four paired synthetic maps yielded 10,786/12,288 Lag and 10,331/12,288 Run correct at 16. At cold 32 these were 12,259 and 12,231. Some individual results were perfect. The two law totals were below ceiling. Maximum buying CPU was 1.205 seconds across 30 decisions. Maximum fit CPU was .524 seconds before export. Peak reported memory was 49,944 KiB.

There were no active orientation fallbacks on those fixtures. Disconnected independent and straight controls on the same synthetic map did have such failures. Inspection of those numerical events found minimum required standardized draws of at least 39.6 in clouds that lost all positive mass. The final eligibility bill still includes the work done in those clouds. The control quality on these cases is subject to phase uncertainty and approximation failure.
