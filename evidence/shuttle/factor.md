# Coded experiments and independent motion fitting

This conventional method sees only public paid rows. It uses the public motion families and does not require a fitted neural policy or a SAT call.

## Two acquisition schedules

After the two mandated coding runs, the [fixed schedule](coverage.py) makes three passes over the nine ordered pairs of starting buttons. The third button is varied to cover all 27 triples. For each first button the three masks in the first pass give different three-bit codes to all eight positions. Later masks split each equal-code group for their first pair into equal halves. After three measurements per pair its eight position codes are also distinct. Three further fixed purchases fill the allowance.

For plain motion and memory reversal the source read after each prefix depends only on that prefix. The schedule therefore identifies every one-step source by row 11 and every two-step source by row 29. This explains the combinatorial coverage guarantee. In a load-dependent mechanism different masks can induce different motions, so the source-index guarantee need not hold.

The adaptive schedule has the same first pass and balanced cuts. Thereafter it considers every least-used first pair, every suffix and each admissible balanced mask, excluding exact prior purchases. It samples 2,048 completions from the first-two-reply factors below. The sampling weight of each factor is its number of permutation triples times 24 for plain motion, 4 for a memory branch and 1 for a load branch. This implements equal family weights with uniform controls and mappings. Keep 64 draws with the fewest third and fourth reply errors on the actual paid rows. Choose the experiment minimizing the sum of squared counts in the 16 possible reply bins. This maximizes empirical disagreement between independent draws from that retained list. Ties use a fixed seed derived only from transcript length.

This is a heuristic distribution for experiment design. Earlier full replies affect the retention ranking. Sampling is with replacement and even the best draw may contradict a third or fourth bit. No such draw serves as a claimed feasible deployment. Branch enumeration is capped at 4,096 for this design. Both schedules were built on separate synthetic smoke mechanisms before development scoring.

## Exact decomposition

The [independent fitter](factor.py) exhausts or bounds the branches below. In a branch let jₓ = Pₓ(0) and, for a special button s, let k = Pₛ⁻¹(0). For every observed first press a memory latch is clear. For a load gate the old sensor mark is a known bit of the starting mask. Each first response thus directly filters possibilities for jₓ or k. Enumerate compatible source assignments. Enforce k = 0 precisely when jₛ = 0.

For each button start with its full set of 8! permutations, retaining those giving the chosen first source and, if relevant, inverse source. Let v be the eight marks after the first press x of an experiment. If the next button is y, the second observation is the following bit of v after undoing the known output inversion.

* Normally read jᵧ.
* On a special memory press read k if the earlier press was the trigger.
* On a special load press read k if the sensor mark of v is one.

Only the first permutation remains unknown in these tests, even for repeated buttons. The fitter evaluates them with permutation sets represented by bit masks. The cartesian product of the three surviving sets is exact for the first two observations. Different assignments are disjoint as named programs, including cases exhibiting the same behavior.

The [native join](join.cpp) checks replies three and four. At position i only the first i−1 motions must be known in full since the last press uses the fixed output sources. Group checks by the subset of buttons used by those i−1 presses. Unary restrictions shrink individual domains. Binary restrictions use lazy compatible-neighbor sets and intersections. For each resulting triple apply all three-button restrictions. A returned program satisfies all four observations on every row. All named candidates are covered only when every branch has finished.

## Limits and replay

The fitter considers up to 2,048 source assignments, processes surviving branches in increasing product size, and by default tests up to six million partial or complete assignments in the join. The requested model count is an additional stopping bound. Hitting any bound gives `complete=false`. A partial list can be biased toward small branches. Missing entries and missing laws remain possible, even when every returned candidate fits.

The work counters separate source branches, first-two-reply cuts and the mass left by them, native unary, pair and triple trials, 64-bit intersections, and predicate checks. Native steps count simulated prefix motions plus final source checks. They exclude allocating or scanning tables, constructing the shared 40,320-by-256 move lookup, and precomputing each branch's final-bit tests. These operations still cost CPU. The analytical universe has 322,560 permutation entries. Triple trials count those reaching the last factor, including cases whose remaining tests are empty. The acquisition counter separately records sample replay and scoring steps.

From the evidence directory with a C++17 compiler and NumPy, run

```sh
export SHUTTLE_JOIN_LIB="$PWD/shuttle/.cache/join.so"
mkdir -p shuttle/.cache
g++ -std=c++17 -O3 -shared -fPIC shuttle/join.cpp -o "$SHUTTLE_JOIN_LIB"
python -B -m unittest shuttle.test_factor
```

The four tests use independent synthetic fixtures. They check code coverage, inversion invariance, source blocks against explicit forward motions, every remaining permutation triple against direct replay on three fixtures, and the distinction between bounded search and proven contradiction.
