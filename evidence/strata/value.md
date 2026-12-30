# Empirical value of count questions

`value.measure(replies, goals, weights, anchor=None)` returns a contiguous
float64 matrix with one row per proposed question. Atoms occupy the rows of
the two input matrices. The wrapper accepts integer replies and anchors in
0–32, integer practice goal counts in 0–48, and finite nonnegative weights
with positive total. Zero-mass atoms are ineligible even as candidate actions.
Rows must align. Limits are 1–65,536 atoms, at most 65,536 questions and
1–4,096 goal columns. An omitted anchor acts as a constant zero.

Each occupied bin B groups equal replies or equal ordered pairs of anchor
and proposed reply. Let p be the normalized prior and z the mass of B. Fields
in order are Shannon entropy of z in bits, sum of z², occupied bin count,
maximum z, exact per-goal Bayes success, conditional resampling agreement,
and best in-bin atom success. The last three average over practice goals and
sum across bins. They use the supplied predictions and weights only.

For every bin and goal k, form h(k,r), the joint mass of atoms in B predicting
goal reply r. Average the largest h over goals for the Bayes contribution.
For atom i in B let u(i) be the mean h(k, response(i,k)) over k. Resampling
contributes the sum of p(i)u(i)/z in B, equivalent to averaging the sum of
h²/z over goals. The constrained action contributes the largest u(i) in B,
using one atom across all goals. Hence resampling ≤ best atom ≤ Bayes.
No selected index is returned. Scoring is linear in atoms × questions × goals
for fixed response alphabets, with O(atoms) auxiliary native memory.
The wrapper scales weights before normalization. Positive double weights
underflowing after scaling retain the smallest positive subnormal to preserve
occupied bins. Floating-point sums can vary in their final digits.

These are finite-bank practice values. They do not guarantee calibration on
an unknown environment, improvement on future inputs or an admissible learner.
Generating the predictions, selecting practice goals and fitting the bank are
separate work.

Run from the evidence directory with a C++17 compiler.

```sh
c++ -O3 -std=c++17 -fPIC -shared strata/value.cpp -o strata/_value.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest strata.test_value
```

`STRATA_VALUE_LIB` can name an alternate shared library. `value.prepare()`
preloads it. Tests independently enumerate atom pairs and admissible actions.
On synthetic matrices with 32 atoms, 40 questions and 12 goals, 100-call
series extrapolated to 0.064–0.142 CPU seconds per thousand calls. Larger
128 × 1,500 × 16 examples took 6.8–19.3 ms each over four calls per setting.
Both covered uniform random reply alphabets of sizes 1, 6 and 33 with and
without an independent five-way anchor. Rates include the Python wrapper and
exclude compilation, data generation and prediction. They vary by host and
bin occupancy.
