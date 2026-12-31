# What short pulse tests can establish

From the evidence root, with NumPy installed, run

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest pulses.review.test_observable
python -B -m pulses.review.observable
```

The second command prints [the certificate](observable.json). This independent calculation uses invented fixtures only. It gives an exact clean-response construction, two statistical limits on exact identification, and collisions relevant to scoring. It establishes no ceiling on the noisy .75 hit rate.

## Diagnostic aliases

Use all displacements 32, unit rate, and report energy divided by 1024. Histories [0] and [16] both show 1. Appending eleven zeros yields 1 and 5 under Follow. Appending eleven copies of 32 instead yields 1 and 45 under Bridge. The initial single-pulse reading hides the sign. Either gap exceeds twice the tolerance.

With one pulse the two laws agree. Alternating tracks can expose the difference immediately. The word [0,32] gives 2 versus 1. Repeating code 0 twelve times gives 1 versus 12. On a single track Bridge never observes a prior displacement. For an example of cancellation with real interactions, set bits so the three displacements read in sequence are a,b,−a. Use one track for Follow or alternate for Bridge. Energy is 3a²+2b² regardless of the sign of b. Removing the third pulse reveals the cross term. If the graph of nonzero net cross terms over all purchases has several components, flipping any whole component preserves that tape.

Global reversal preserves all means. Scale can also absorb a common factor. Signed magnitudes 30 at unit rate and the corresponding 31 at rate 900/961 agree on every possible trace.

## Thirteen ideal purchases

Assume exact noiseless readings for this construction only. Subtract the empty reading. Divide each difference by the difference on [0], obtaining energy in units of the first weight squared. Choose the first weight a positive. The third trace, [0] then nine copies of 48, has ratio 2 for Follow, 37 for Bridge and 10 for every static law. In the static case the first increment distinguishes 8 from 24 despite the unknown rate. A fourth trace [1,2,3,4,5,6,7] then counts high channels. This recovers rotation, with zero rotation classified by display sign.

For either temporal law put all pulses on one track for Follow or alternate tracks for Bridge. Energy in both cases is the sum of squared successive differences starting at zero. Divide the other fifteen channels into five triples. Buy two words per triple.

1. For anchor magnitude a, 1024 times the absolute first increment lies in [.9a²,1.1a²]. All possible consecutive candidate intervals are covered by 22 maximal windows. Endpoints a≤b fit exactly when 9b²≤11a².
2. Enumerate each window's positive anchors and all signed triples. Divide the four integers by their gcd, deduplicating equal ratios. The first word uses signed positions [1,−2,2,3,−3,4,−4,1,2,−3] in the anchor-plus-triple list. At most 108 directions give the same normalized response.
3. Choose the first member of a fixed 139-word menu giving distinct second responses for that bucket. Only the chosen word costs a purchase. The checker groups by exact reduced rational keys and removes a whole first-response bucket only upon successful separation. Every bucket resolves. Any smaller feasible window inherits the same property.

The five triples determine all ratios. Choose any jointly feasible anchor and scale. This integer representative predicts every clean response. The reader computes this from an ideal rational oracle, independently of the exhaustive bucket proof. It uses neither a learned model nor pilot data.

For purchase 14 and later repeat a ten-pulse alternating-polarity excitation on a largest-magnitude channel with the same track convention. Write u for its squared magnitude divided by 1024. The clean feature ranges from zero to 61u on goals, with absolute integer maximum 62464 before division. The empty and 37u probes force centered training sum of squares at least (37u)²/2. With the specified unit ridge and free intercept, worst absolute error is at most 6.1u/(1+(37u)²/2), decreasing on [1/16,1], hence below .104 at 16 and 32. Static excitation is 5.625 with goals at most 9, giving a bound below .054. This clean code is fragile. The first increment can be .05625 against noise standard deviation .14. Exact rational bucket tests are unsuitable as a noisy competitor.

## Statistical limits

These results use a population model with independent draws and Gaussian noise, separate from the realized eight deterministic keys. The symmetry of the signed prior also concerns that population.

**Sixteen readings.** Reveal the true temporal mode, display, rate s and offset to any adaptive procedure. Condition on policy randomness and on empty-reading noise. There are M = 50¹⁶/2 equally probable displacement vectors up to global reversal. Exact means on all length-12 words would identify this vector. Twelve repetitions on one channel reveal its square, and a first channel followed by eleven repetitions of another reveals their product, switching tracks just once for Bridge.

In units of noise deviation, the [0] mean ranges over width 15s/(16·.14). Each remaining mean has width at most (37−1/16)s/.14 after subtracting the known minimum for nonempty probes, or zero for empty probes. Enlarge the first interval at each end by 2.75 and all fourteen others by 3.75. Call the box volume V. Its escape probability is at most 1−erf(2.75/√2) erf(3.75/√2)¹⁴.

Inside the box, disjoint decision regions have average volume at most V/M. For a fixed hypothesis, subtracting the conditional mean at each step is a triangular sequence of translations preserving volume, even with feedback. Among sets of given volume the standard Gaussian puts most mass on a centered ball, by decreasing radial density. That mass is concave in volume since its derivative is the boundary density. Jensen's inequality therefore bounds success by the escape term plus the Gaussian mass of a 15-ball of volume V/M. Evaluating this increasing bound at 1.1 gives less than .706. Right endpoints of 1,000 equal scale intervals give an average below .514.

**Two possible installations.** Keep offset, sign and law fixed. Use both magnitudes 30 and 31 at rate 1 versus the corresponding 31 and 32 at rate 1861/1985. Put δ = 1921/1985. Direct arithmetic bounds the first energy gap by δ and each later one by 4δ, including zero memories. Every adaptive purchase has clean gap at most d = 37δ/1024. A Gaussian observation with means ±d/2 can simulate any smaller conditional gap by scaling, shifting and adding independent Gaussian noise. The [0] cap is δ/1024. The resulting more informative independent Gaussian comparison gives equal-prior error at least .3201 at 16 and .2469 at 32 for either policy. The largest possible goal gap is only .058. This is a limit on identifying the installation, with little consequence for tolerance scoring.
