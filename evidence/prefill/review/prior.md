# Conventional partial inference for shared defaults

Build from evidence with a temporary output.

```sh
export PREFILL_PRIOR_LIB="$(mktemp -d)/libprior.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared prefill/review/prior.cpp -o "$PREFILL_PRIOR_LIB"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v prefill.review.test_prior
```

`prior.fit(x,y,scale=1)` returns one legal program and a receipt.
`prior.bank` returns the same posterior sample without decision search.
`prior.predict(models,flags,questions)` handles only the diagnostic probes.
Both fitting calls require the two commissioning purchases, then up to
30 questions each with one to three explicit writes, the specified
diagnostic line start and a single default. Repeats and zeros are legal.

## Evidence and weights

The first answer determines orientation and the second identifies a
nonzero route shift if present. For structural modes convert each
remaining answer to a constraint on the final stored value. Floor mean
preserves adjacent values as possibilities. For each question enumerate
which of its distinct writers share a slot with its reader, using the
same membership for repeats. Simulate the writes in order. Split the
compatible patterns into disjoint sets specified by required links,
forbidden links and free memberships.

Merge forced positive links. Each connected group with two or three
readers must use a different slot from every other such group. If h
groups contain at least two readers and t readers remain singletons,
there are (7 falling h) × t! / 6^(7−h) balanced read assignments meeting
the forced equalities. Every heavy group leaves at most one unfilled
position. Use canonical names for these groups. For singletons choose
proportionally to remaining capacity, excluding forbidden slots implied
by previously placed groups. Correct the importance weight by the
fraction of remaining positions allowed at each placement. Start this
weight at the fraction of balanced assignments meeting the equalities.

Once readers are fixed, each writer gets a domain from all mandatory
links and exclusions. Multiply by the product of domain sizes divided
by the number of surjective write maps. For each residual disjunction
choose one disjoint part proportionally to the number of remaining
independent assignments in that part, multiplying the weight by the
surviving fraction. Sample the resulting domains uniformly and reject
unless every slot is used. This counts each surviving assignment through
one sequence of disjoint choices. Failed placements, empty domains and
unused slots contribute zero likelihood. The mean over all attempts
estimates the probability of the paid replies under each structural law.

Use equal priors over the five individual cases with uniform coding on
the changed ones. In units of one tenth, the matching installed control
has mass two, a particular shifted route and coding has mass one sixth,
and each structural mode has its estimated likelihood. When an
installed control fits, it has at least half of all posterior mass
because each of the two structural likelihoods is at most one. It
therefore maximizes expected hit probability pointwise. The calibrated
shifted control is unique.

The sampler makes 32,768 times `scale` attempts per feasible structural
mode. `scale` is an integer from 1 to 10. For acquisition it resamples
128 assignments systematically per represented structural mode and
keeps the compatible control. `survivors`, `weights`, `flags` and
`costs` are aligned. The separate fitted choice uses `flag` and
`errors`, the latter in identity and reversal order with identity winning
a tie. `complete` is conservative, true only when both structural modes
are logically excluded. A zero sample count cannot exclude a legal
mode. If all attempts fail and no control fits, `fallback` records an
installed or shifted rule with its actual error. `strata` includes
failures, likelihood estimates, largest weight share and effective
sample size. Normalized sample weights are approximate.

## Choosing one executable

For two graphs and a fixed final reader let a and b be the sizes of
its two writer sets, c their intersection size. A random explicit entry
hits neither set, only the first, only the second or both with frequencies
21−a−b+c, a−c, b−c and c out of 21. For each case integrate uniformly
over the seven submitted values, using the same value for simultaneous
hits. Propagate the 49 possible content pairs from (0,0). Average exact
agreement at lengths 5, 7, 9 and 10, comparing floor values when
appropriate. This integrates the public goal law for a given pair of
graphs without scoring on fresh records.

Estimate expected agreement against a separate systematic resample of
min(2,048, 1,024 × scale) posterior draws. Score those candidates first.
For a fixed writer map and mode, each reader's paid constraints exclude
particular slots independently. Each remaining reader-slot edge has an
expected contribution from the pair calculation. Assign all readers
jointly by minimum-cost bipartite matching with three copies of each
slot. Refine up to 32 × scale initial candidates this way. From up to
min(16, 4 × scale) starts, test changing mode, transferring one writer
or swapping two, re-solving the entire matching each time. Stop on
no improvement or min(16, 8 × scale) rounds. The matching is optimal
conditional on writers, mode and the empirical objective. Writer
search remains local. The selected graph can be absent from the
acquisition sample. The estimated qualities reuse the samples for
selection. They are internal objectives only.

## Identifiability

There are 182,509,367,040,000 balanced read lists and
414,847,224,363,337,920 surjective write lists. The latter count follows
by inclusion-exclusion. Since each slot has writers and readers, the
link relation recovers both partitions up to a common relabeling.
Dividing their product by 7! gives 15,022,520,701,756,680,706,513,920,000
distinct link patterns per mode. A write of two distinguishes a changed
link, including for floor mean. Repeating it distinguishes the modes
on a common link. Initial explicit zeros pad both tests into the support
of the goal law.

Even granting the mode and coding, at most 7³⁰ answer paths remain after
the two compulsory openings. This permits exact identification of at
most 0.15004% of uniformly drawn link patterns, including under adaptive
probing by conditioning on the policy random stream. It places no such
limit on expected accuracy over a finite set of goals.
