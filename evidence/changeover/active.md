# Active partial-assignment rival

This independent conventional solver uses the public job interface, three
simultaneous switches, the tariff and recipe priors, the stated noise,
evaluation distribution, tolerance and head. Its design used synthetic
fixtures only. No facility IDs, service outcomes, model predictions from
other systems or goal tapes enter either function.

```sh
g++ -O3 -std=c++17 -shared -fPIC changeover/active.cpp -o /tmp/changeover-active.so
export CHANGEOVER_ACTIVE_LIB=/tmp/changeover-active.so
python -m unittest changeover.test_active
```

`probe(ask)` returns 32 public x and y records, events and a cumulative
bill. `fit(x,y)` starts a new search from the first 16 or all 32. Its output
is one unsigned model and a bill. The caller fits a new limited head.
The algorithm targets its own chronological tapes. It requires the
maximum seen label plus one to grow by at most two per purchase, reaching
ten by the fit. Arbitrary other buyers need a different ordering or search.
Use the same compiler, C++ library and numerical environment for exact replay.

## Identification with all legal inputs

For this argument take noiseless observations on any legal word. The empty
observation gives sign and intercept. Subtract the intercept and orient
positive. Doubling every job in a word makes both dynamic mechanisms behave
exactly like Immediate on the undoubled word. A requested new value changes
once by the end of its pair. A silent pair preserves the old value. Thus
paired words alone conceal the law. A job demanding at least one on always
exists. Immediate charges for such a singleton while Confirm charges zero
for every singleton. A static bin tariff is additive and strictly positive
after orientation, with a double charge on repetition. Static labels and
tariffs can still be observationally aliased.

Let F be the adjusted charge on a doubled word. For each hidden switch let
U be its on-indicator vector, S its silence indicators and B = 1 − S − 2U.
On a job i with old state h the new state is Uᵢ + Sᵢh. Its charged count
is Uᵢ + Bᵢh. For any intermediate list w of length zero, one or two,

    F(i,w,j) − F(i,w) − F(w,j) + F(w)
      = Σ over switches r Uᵢ Bⱼ ∏ over t in w Sₜ.

Indeed the first insertion changes the state by Uᵢ, which persists
exactly through a silent intermediate list. Differencing at the last
job isolates its marginal charge. Each experiment uses at most eight jobs.

Negate and sum the diagonal i=j. Since UᵢBᵢ = −Uᵢ this gives all Boolean
moments of degree at most two of a positive measure supported on the
silence vectors. Its weights are sums of r times the number of on demands.
Two different measures on at most three points cannot agree here. Their
signed difference would annihilate the moments with support at most six.
Any nonzero signed measure on a Boolean cube annihilating degrees through
d requires at least 2^(d+1) support points. For d=0 zero total requires
both signs. For larger d split on a varying coordinate. Each nonempty
side annihilates degrees through d−1 by multiplication by the splitting
literal, so induction doubles the bound. At d=2 this requires eight.

Consequently the silence vectors are known. For each one, a product of at
most two literals separates it from the other two. Expanding that product
in the mixed differences isolates its matrix Mᵢⱼ = Σ r UᵢBⱼ. Within this
group −Mᵢᵢ gives the weighted first moments of U. The identity

    2 Σ r Uᵢ Uⱼ = (1 − Sⱼ)(−Mᵢᵢ) − Mᵢⱼ

gives all second moments. Although total mass is unknown, balance any
difference of two candidate measures with one additional atom at zero.
The support is now at most seven, still too few. No actual U is zero.
Thus U and its rate are identified within each silence group. Distinct
recipes prevent repeated (S,U) pairs. The three recipes and prices are
identified up to permutation, even for coincident prices. This is a
full-input result, with no finite-budget or noisy recovery guarantee.

## Bounded computation

The online search expands assignments rather than committing to a full
recipe at the start. It uses the sign of the empty cost. This ignores
extreme noise capable of flipping the intercept. With that orientation
the prior ratio is 2 to 1 to 1 to 1 for the matching original tariff,
Rebind, Immediate and Confirm. Rebind enumerates 2,100 balanced partitions
modulo bin permutation. The control assignment can also occur in Rebind.

* There are 40,950 allowed strings per switch. A prefix can be extended
  by any of three values per switch. Lexicographic prefix order factors
  out switch permutations. For a prefix appearing h times and admitting
  C completions, distinct strings contribute C falling h choices. Multiply
  across prefixes and by the multinomial number of prefix permutations,
  then divide by 40,950 falling three. This gives exact **prior** masses.
* Each partial assignment updates a four-dimensional Gaussian regression.
  The independent continuous priors start at their public means with
  variance 4/3. Gaussian marginal likelihoods receive a clipped density
  correction toward uniform rates and an approximate marginal box penalty.
  The fit ignores correlations in this correction. The online state drops
  candidates 38 natural log units below the best within each law and caps
  each dynamic beam at 180,000 entries. Draws ignore terms over 30 units
  below the global maximum. Posterior coefficient draws use a Gaussian
  Cholesky sample with up to six attempts to stay within bounds and clipping
  on failure. All reported masses and predictive utilities are approximate.
* The alphabet after purchases 1 through 16 has sizes
  0, 1, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 10, 10, 10, 10.
  Later it remains ten. Every newly introduced job occurs in the selected
  word. The buyer proposes 1,400 random, periodic and paired schedules per
  turn, rejecting duplicates and repeats. Rank these on 384 conditional
  draws, try all single and adjacent equal-pair edits of the leading six,
  then rescore up to 96 offers on 2,048 new draws. The objective mixes
  linearly interpolated half-unit histogram entropies at conditional mean
  rates and sampled rates, weighted .45 and .55. This heuristic spreads
  predicted readings. It does not compute exact information gain.
* Fresh selection draws 1,536 worlds and 384 independent planning schedules,
  half uniform and half clustered, using no test words. Try 384 sampled
  models plus up to 64 top candidates from each sufficiently weighted law
  and the original tariff. Each gets a fresh fit with unpenalized intercept,
  penalty 0.1 and slope centers 3.5 after orientation. Count posterior
  planning totals within 2.5 by binary searches. Two more rounds consider
  all legal one-site mutations of the best eight programs. Maximize the
  planning count with deterministic lexicographic ties. This allows an
  approximate prediction to beat a more probable structure. Only one
  program leaves the estimator.

The bills count the nominal Cartesian extensions, actual children after
prefix feasibility and symmetry, impossible assignments, truncated and
pruned candidates, rate updates, offers, omissions, conditional draws and
retries, predicted readings, planning evaluations, duplicate candidates,
mutations and head fits. `complete` stays false even when no size cutoff
fires. The selection `hits` and `total` describe internal planning only.
Global initialization builds one shared deterministic index of all
59,049 ternary strings, completion counts and the bin partitions.
Events record cumulative work after proposing and before observing.
The tests use direct run compression to check the mixed differences,
legal acquisitions, controls, dynamic reconstruction, sign symmetry,
malformed inputs and count identities on invented jobs. Refinement was
developed on synthetic jobs. No inference about pilot success follows.
