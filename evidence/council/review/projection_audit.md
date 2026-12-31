# Conditional ranking audit

This is an internal check of [synthesis](../synthesis.md) on all four
buyer archives. Run from the evidence root with the recorded C++17 and
NumPy environment. Use an empty temporary build directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
build=$(mktemp -d)
export COUNCIL_SAMPLES_LIB="$build/bridge.so"
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -I council \
    council/review/latent_bridge.cpp -o "$COUNCIL_SAMPLES_LIB"
python -B -m unittest council.review.test_projection_audit
python -B -m council.review.projection_audit
```

The last command prints [the receipt](projection_audit.json). To split
sample generation and readback, first run
`python -B -m council.review.latent_draws "$build"` and pass
`--cache "$build"` to the final command. The audit used this split with
a new local directory. Stored samples are optional intermediate inputs
keyed by the paid tape hash. For independent reproduction regenerate
them. No sample archive or compiled object is needed from this run.

## What is shared

The bridge includes the public rival source. It calls its frozen
Posterior with only the first 16 or 32 paid traces to obtain the 384
stratified ballots per unit. It returns the ascending role lists and
modes, workload counters and a bit per occupied likelihood cache entry.
No numerical likelihoods, heads, synthetic words, scores or winners
come from this interface. The standard pilot reader handles archive
decoding, rank format and digests.

The ballot generator and its annealing weights are therefore inputs
to this conditional check. It does not certify sampling accuracy,
global search optimality or all unrecorded conventional candidates.
The neural utility and proposals are supplied. This check uses no
held goals, labels or solver grade and does not validate neural
optimization, runtime isolation, clock readings or VM execution.

## What is reconstructed

* Generate the 320 integration streams with a separate 64-bit generator
  and the fixed integer choice convention. Alternate full alphabets
  with reshuffled sextets. Integrate all 7,680 decisions.
* Convert ascending sequences to ranks. Form each tournament by explicit
  pair votes. Replay acceptance on paid and synthetic inputs, resetting
  each word and updating the previous proposal even on a rejection.
  Compress equal effective rules, preserving each sample's multiplicity.
* Use integer likelihood products on the 18-setting grid. Derive
  rational fresh readouts, marginal log likelihoods and the predictive
  mixture of all sampled outputs. Score each proposal by its own
  mean squared distance from this mixture. Compare candidate values
  to 2e−11 tolerance. Also check the conditional point and conventional
  projected winner against their stored distances, the four reported
  centers and the baseline anchor for each prefix.
* Check all pairwise orderings including comparisons across banks.
  Use exact likelihood numerators. Recompute distances within 1e−11
  of one another by rational arithmetic, cancelling the common mixture
  square and counting joint admissions for each candidate and draw.
  Follow first-in-bank ties. Give the conventional anchor the specified
  1e−12 tolerance in Union. Check selected keys, descriptions, counts,
  combined eligibility costs and the work ledger including repeated
  evaluations, rejected candidates and latent draws.

## Measurements

The 320 prefixes contain 122,880 posterior draws, 53,871 distinct
effective draws counted within their respective prefixes, 16,205
bank entries, and 14,430 distinct encoded candidate scores. The
greatest absolute discrepancies are 7.07e−14 for candidate distance
and 2.42e−13 for candidate log likelihood. All 2,240 decision records
match their expected program keys and ranks. Six first-place projection
ties and 76 Evidence ties resolve correctly.

Across 471,074 unordered pairs of scored rows, including candidates
that never compete directly, the native scores break 21 exact distance
ties and three exact likelihood ties. All are on Keep or Invert.
The maximum numerical separation in those ties is 1.25e−16 for
distance and 2.85e−14 for log likelihood. The receipt identifies each
pair by buyer, group, law, deadline and zero-based positions in the
lexically sorted objective keys. No selected key differs from exact
tie resolution.

At 16 traces the conventional candidate strictly beats the Live
winner on the shared projection objective in 96 of 160 trials and
ties the effective rule in the remaining 64. The ties are exactly
Keep and Invert. Union never switches to Live. Projection uses
representatives from the same conventional method that supplied its
incumbent, so this result characterizes that numerical objective.
It gives no new independent measurement of held quality.
