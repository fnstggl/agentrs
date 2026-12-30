# Exact additive assignment

Build the native dynamic program and run the independent fixtures from the evidence directory.

```sh
mkdir -p reconcile/.cache
g++ -std=c++17 -O3 -fPIC -shared reconcile/assign.cpp -o reconcile/.cache/libassign.so
export RECONCILE_ASSIGN_LIB="$PWD/reconcile/.cache/libassign.so"
python -B -m unittest reconcile.test_assign
```

The [wrapper](assign.py) accepts a square or cubic array of real log weights with 1–9 entries on each axis. Call `p, q, score, log_z, edges = fit(log_weights, marginal=True)`. An assignment contributes the sum of cells indexed by (j, p[j]) or (j, p[j], q[j]). For a square table q is empty. With the default `marginal=False` the last two outputs are None. Negative infinity forbids an edge. Invalid or infeasible tables raise ValueError.

## State and weights

After the first k rows, use the set of consumed columns in each permutation as the state. Add any unused column in each set for row k. Paths from empty to full correspond one to one to ordered assignments. The [implementation](assign.cpp) first removes a common offset within each row. Reverse traversal computes the best suffix score V at each state. Trace the first maximizing transition, preferring smaller p then smaller q at each row. Report the selected sum in the original units.

For a transition u → v with centered weight w, let r = exp(w + V(v) − V(u)). A dead end has zero mass. Otherwise each r is at most one. A complete path's factors multiply to the exponential of its score minus the maximum, since the potentials telescope. Backward mass S starts at one at the full state. Forward mass F starts at one at the empty state. Pass both using these factors. The normalized contribution of an edge is F(u) r S(v) / S(empty). Sum this over all transitions for each table cell. The reported log partition is the maximum plus log S(empty). It is the log **sum**, so a uniform prior over permutations requires subtracting log(d!) for each permutation when comparing models.

| d = 9 | States | Transitions per complete sweep | Maximum traceback tests |
| --- | ---: | ---: | ---: |
| One permutation | 512 | 2,304 | 45 |
| Two permutations | 48,620 | 1,042,470 | 285 |

For r permutations there are Σₖ binom(d,k)ʳ states and Σₖ [binom(d,k)(d−k)]ʳ transitions. The maximum needs one sweep and traceback. Marginals add two sweeps. Topologies are cached by dimension. A full two-permutation calculation uses about 4 MiB for packed edges, 8 MiB for transition factors and 1.2 MiB for three state vectors. The solver uses no sampling or pruning threshold. Scores use floating point. Extremely small posterior probabilities may underflow, and numerically tied sums can depend on rounding.

## Scope

This calculation is exact for the supplied additive objective. Conditional on known linked events, independent channel substitutions give additive log likelihoods. Summing out one unknown match bit shared by a whole event generally couples the channels. A responsibility-weighted fit to those events solves its specified surrogate. Exact inference for the event mixture would need an additional argument. Likewise joint decisions involving several edges need their dependencies.

The [tests](test_assign.py) enumerate all assignments on independent synthetic tables up to d = 7 for one permutation and d = 5 for two. Full-size checks cover equal scores, factorization into independent permutations, every marginal normalization, additive shifts, log partition derivatives and strong signals. They also cover impossible instances and invalid tables. No development labels, fitted observations or task seeds enter these fixtures.
