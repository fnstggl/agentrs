# A pooled conventional fit for aggregate strip measurements

From the evidence directory, build a single-threaded native library
and run the independent numerical fixtures with

```sh
g++ -std=c++17 -O3 -march=native -fPIC -shared strata/pooled.cpp -o strata/_pool.so
python -m unittest strata.test_pooled
```

`STRATA_POOL_LIB` can point to an alternative build location. The
Python module never invokes a compiler. Both APIs accept one to 32
normalized `[word, answer]` rows. `pooled.bank(rows, fast=False)`
returns programs, masses and counters. `pooled.solve(rows, fast=False)`
returns one supported program and counters. The caller handles polarity
and any preference for preserving a compatible original rule. This fit
receives no query provenance, partner observations or held words.

## Conditioning and approximation

Start each particle with two independent uniform starts, independent
clipped increments and a fair choice of aggregation. A 32-bit mask
records which pulse positions hit either band. Dose is population
count. Recovery counts set bits whose predecessor is clear. Blanks
clear their own bit. A contiguous replacement only changes masks at
the columns it visits.

Anneal the joint prior with weight exp(−βE), where E sums squared
errors of the ordered observations. At zero error the target relative
weights coincide with the conditional prior. Each population adapts
β from zero toward five, aiming for relative effective sample size
0.6 at each systematic resampling. Stop when half the particles fit
exactly, at β five, or after 31 updates. The fast schedule uses two
populations of 512 with ten sweeps per update. The full schedule uses
eight of 1,536 with 18 sweeps. Each call starts the same deterministic
pseudorandom stream, with no state carried across fits.

* Replace one block of a randomly selected band by a draw conditional
  on its outside values under the prior. The clipped transition matrix
  is symmetric, including two ways of staying at an edge. This permits
  reverse draws for prefixes. For an interior bridge, weight each step
  by the number of remaining clipped proposal strings that reach the
  right endpoint. The prior cancels from the acceptance ratio.
* Refresh the aggregation mode by its two conditional weights. Swap
  tails of the two bands at equal heights. Exchange segments between
  particles at matching heights or exchange entire paths. These
  involutions preserve the joint path prior. For changes between
  particles apply the Metropolis test to the combined error.
* Keep the minimum terminal error over populations and both modes.
  Weight each retained mode by its terminal conditional probability
  and its population's estimated annealing normalizer times exp(βE).
  Merge identical masks of covered sites with the same mode. Sorting
  the two centers within each column retains valid walks and leaves
  all answers unchanged. Compress by systematic sampling to at most
  96 or 256 representatives. When no two pulses are adjacent, preserve
  each geometry in both modes with equal mass through compression.

These masses approximate a conditional distribution. Finite populations
can lose modes or miss exact fits, and different programs sharing a
coverage mask are merged. A nonzero `minimum` sets `unresolved` and
still returns the lowest terminal error available. Success on paid
rows alone cannot establish recovery of the true geometry.

## Supported decision

Choose the retained program maximizing expected exact agreement against
the weighted bank on 48 independent uniform sites. For a pair of
programs, count the sites hit by neither, either one alone, and both.
Divide these counts by 192 to obtain the four step probabilities. A
recurrence over previous hit bits and the running output difference
starts at two misses and zero difference. An arriving hit increments
its reading unless recovery mode suppresses it after a hit. Sum the
probabilities at zero difference after step 48. For two dose rules,
equivalently sum multinomial terms with equal numbers of exclusive
hits on each side. This calculation is exact up to floating-point
roundoff for the specified word law and empirical support. It gives
no certificate for the unsampled posterior or for structured scans.

## Accounting

`proposals` counts attempted block redraws. `scored` counts particle
evaluations including initializations, changed paths and both sides of
changed crossovers. Each evaluates both modes on all rows, reported as
`readings_scored`. `cells` counts changed columns across these proposals.
`reach` and `limits` count populations stopping at the half-exact
threshold and at the schedule bounds. `capped` indicates any bound.
`exact` counts terminal particles at zero error in at least one mode.
`unique` and `retained` refer to distinct mask and mode pairs before
and after compression. `effective` is inverse squared mass concentration
after compression. `predictions` and `signatures` count program pairs
and distinct cached probability calculations for the deployment choice.
The native fit retains all terminal particles and one scratch population.
Its column mask table uses 16 × 12 × 12 × 32 unsigned 32-bit words.
