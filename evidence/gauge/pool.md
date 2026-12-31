# Exhaustive calibration-integrated comparator

This development comparator reads only whole token and bit histories.
From the evidence directory on a single CPU, run

```sh
mkdir -p work/.cache/gauge
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared gauge/pool.cpp -o work/.cache/gauge/pool.so
python -B -m unittest gauge.test_pool
python -B -m gauge.pool_fixture
```

Keep the native library at the indicated path, separate from the Python
module. Python loads it once with ctypes. The function
`gauge.pool.solve(x,y)` expects equal numbers of complete eight-integer
sequences, at most 32. It accepts no installation key, mechanism, saved
state, goals or simulator. The caller enforces acquisition protocol and
bills, measures the entire fit including library load and export, and
refits the same fresh sign and intercept calibration as for other arms.

## Rules and mass

Enumerate every vector of eight gains in lexicographic order using
−4, −2, 2, 4. Connector 8 is always +4. For each vector run memoryless,
current with r in 3,4, and flux with r in 3,4. A fixed table of 65
possible states and integer numerators and denominators implements
nearest rounding with halves away from zero. Each word starts at zero.

Each graph gives six likelihood products on the complete history.
A single calibration applies across all positions. The probability
numerator over 1600 is A + sz with A in 640,800,960 and s in +17,−17.
Use its complement for zero bits. Multiply each likelihood factor by two
to avoid extremes. Even 256 factors in [0.12,1.88] give a normal
binary64 product. Computation enumerates the full discrete support
without sampling. Likelihood accumulation uses floating point and
does not certify exact rational distinctions at near ties.

With N = 65,536 use common prior denominator 5 × N × 2 × 6. Each
Filter and Flux graph contributes one copy of each product, Rewire
two. For the all-positive-four memoryless graph add 4N copies of
positive-slope products for Keep and 4N of negative-slope products
for Invert. This merges exact graph aliases while retaining separate
family totals. Log evidence removes both the prior denominator and
the power-of-two scaling. Each graph has positive prior. The 327,680
graphs represent 327,682 family-parameter points and share 1,966,080
calibration products. There are no time stops, pruning or random draws.
At 32 words the scan uses 83,886,080 state updates.

## Returned data

All four program entries have `mode` in `memoryless,current,flux`,
`r` equal to zero when unused or 3,4, and eight signed `gains`.

* `best` maximizes integrated graph probability. `memoryless` restricts
  that choice to the memoryless bank with the same prior.
* `modal` takes coordinate modes and `marginal` takes rounded conditional
  means, clipped at ±4 with halves away from zero. Both use the largest
  posterior (mode,r) sector. Rounded gains can include zero or odd
  numbers outside the generating prior. This is a projection for
  deployment. These point rules need not minimize forecast error.
* `joint` reports the top family plus parameters before alias merging.
  `mass` is indexed by mode and `family_mass` by the five plan labels.
  `conditional` follows the sector order above, with `sector` the chosen
  zero-based index. Each row lists posterior mass, gain probabilities
  ordered as above, means, modes, rounded means, the conditional MAP
  program, its conditional probability and calibration probabilities.
  Calibration order is ascending intercept with positive slope first
  at each intercept. Global calibration probabilities are diagnostics
  only. They do not enter the downstream head.
* Ties take the first scanned value. Family ties follow Keep, Invert,
  Rewire, Filter, Flux. `map_probability`, `entropy_nats` and
  `effective_graphs` describe the merged graph distribution. The last
  is reciprocal posterior squared mass sum. `work` counts the scan.

## Synthetic checks and scope

Five tests include exact small-coordinate integer checks. The latter
sum all completions of three variable connectors by multiplicity,
using rational beliefs and unscaled integer observation products. They
compare the returned graph choices, mechanism probabilities, calibration
distributions, conditional gains and evidence at 16 and 32. Other tests
cover the empty prior, all-reference histories, replay and invalid input.

The timing fixture uses five invented histories at two prices each.
The saved Linux run used 0.139–0.198 CPU seconds at 16 and 0.243–0.367
at 32, with 13,392 KiB process high-water. This excludes D01 export
and the later head. Multiple invented fits chose a different persistence
or mode than the constructed source. These exercises test arithmetic
and give local runtime examples only. They provide no group-level
performance evidence or independent verification of the comparator.
