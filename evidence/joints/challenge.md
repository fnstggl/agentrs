# A buyer for future loss and an independent full mask search

Independent conventional challenge, fixed before reading any pilot or
recipient outcomes. See the [prospective design](challenge_plan.md).
The only data inputs are the ordered purchased words and replies.
The implementation knows the supplied semantics, frequencies, legal
mechanisms and calibration prior. It uses a separate stratified synthetic
integration rule, with neither simulator calls nor held designs.

## Run

From evidence, set one CPU thread before importing NumPy.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOINTS_CHALLENGE_LIB=/tmp/libjoints_challenge.so
g++ -std=c++17 -O3 -march=native -fPIC -shared joints/challenge.cpp -o "$JOINTS_CHALLENGE_LIB"
python -m joints.test_challenge
```

Meter `joints.challenge.setup()` once per process. The resulting arrays
are independent of evidence. `Buyer().choose(x,y)` returns a word and
pre-reply record for the next purchase. Repeating from a prefix rebuilds
all probabilities. `fit(x,y)` returns a Boolean for the positive-clamp
route, five local four-bit acceptance masks and the decision record.
The low bit of a mask is 00, then 01, 10 and 11. The lower twenty bits
of an integer graph index hold five nibbles in catalog order. Bit 20
enables clamp routing. Compilation, graph freeze and actual calibration
on new evidence are performed by the calling experiment.

## Exact discrete posterior

Collapse Plain and Reverse to one joint-ignoring mask with total weight
.4 and a fair coding bit. Routing has weight .2. Mesh has 32 equally
weighted dictionaries sharing mass .2. Stop has 1,024 sharing the
remaining .2. Sampled parts are independent, so repeats have full
weight. The ordered rate rows give the nine combinations on the
positive display, then their complements. For each dictionary and rate
row multiply the probability of each measured bit on its clean
feasibility and normalize over all 19,044 entries. A count table of
successes within the two clean bins gives the same likelihood. No
factor for the number of possible histories enters. Computation uses
binary64, and all rate probabilities are strictly interior.

## Shared integration

The PCG64 sequence at 16204375 supplies 4,096 independent synthetic
words per length and clamp count, all 24 strata equally weighted.
Order is irrelevant to simultaneous satisfaction. Clamp locations
are distinct, positions fair, and catalog and ordered endpoints drawn
independently with replacement across joint tokens. No exclusion or
deduplication is applied. Thus the objective differs from the finite
held protocol with duplicate and purchase exclusions. A gain here is
a design estimate. Choice can exploit fluctuations in this synthetic
sample. The sample is identical at both budgets.

For each design record the clean response under every prior dictionary.
Use the Gram matrix of the centered clean indicators, computed by
population counts on packed binary columns. For the wider search
represent each assignment compatible with the clamps as a conjunction
of required local mask bits. Take the subset-minimal distinct conjunctions.
If none exist, feasibility is zero. An empty requirement gives one.
For other cases let X_R(M) be one when mask M contains all bits of R.
The indicator of at least one successful assignment is

    1 − product_R (1 − X_R).

Multiplication combines requirements by bitwise union. The kernel
expands this polynomial, merging like masks and cancelling zeros.
A term already containing the next requirement cancels against its
own product. The integer coefficient is range checked before packing.
If no positive clamp can move, both routing choices reuse the same
expansion. Setup accumulates support frequencies with a subset zeta
transform and checks all 1,058 model frequencies by direct simulation.

## Calibrated projection

For a given transcript compute the posterior predictive mean t on
each integration word and the average posterior second moment C of
the latent displayed probability. Each candidate has its own clean
vector z on the evidence. A bitwise subset transform over required
conjunctions propagates all 32 purchase indicators simultaneously.
For each resulting partition, fit the mandated head by integrating
the likelihood against the 18 equally likely options alone. Let p
and q be the head's values on z=0 and z=1, respectively. The score
averaged over integration words with candidate indicator Z is

    C + p² − 2p E[t] + (q−p) ((q+p) E[Z] − 2 E[Z t]).

E[Z] comes from setup. Weight each stored polynomial by t and subset
sum again for E[Z t]. All 2 × 16^5 programs are scored. Scan integer
IDs in ascending order and accept improvements exceeding 1e-12.
The report also includes the best prior structure's conditional
score and the unrestricted real-valued predictive loss. These
comparisons concern the same synthetic integration measure. The scan
is exhaustive among these mask graphs and uses no approximation to
the paid head beyond floating arithmetic. No claim of a population
optimum over all possible programs is made.

## Acquisition

Start with the two mandatory words. Generate a fixed pool containing
calibration, clamp routing, all nonempty selections of up to four
distinct directed catalog edges on two fixed endpoints in every
clamp setting, chains, cycles and mixed random probes. Keep the first
3,072 distinct vectors of true-model clean indicators in generation
order. These suffice for the stated prior, but different words with
the same vector can separate non-prior deployment candidates. This
is a bounded menu, with repeated purchases allowed.

For a possible measurement with predictive one-probability p, the
expected reduction in unrestricted posterior squared error for a
fresh latent probability T is Cov(T,Y)^2 / (p(1−p)). This follows
by conditioning the mean on each binary reply Y. It captures coding,
calibration and structure jointly. The conditional means for purchases
and for future designs are both a+bZ for random a,b from the same
installation and rates. For candidate vector A over dictionaries,
the covariance as a function of future clean vector Z equals

    E[a²] + A·c − p E[a] + (c + A*e − p d)·Z,

where c, e and d are the posterior sums within each dictionary of
ab, b² and b respectively. The star denotes elementwise product.
Its mean square is the squared mean plus the coefficient vector's
quadratic form on the centered Gram matrix.

Evaluate all candidates with the top 96 eigenvectors. For the remaining
positive semidefinite matrix, evaluate the block on the 128 largest e
values. The discarded norm is bounded by the Euclidean norm of omitted
coefficients times the square root of the largest residual eigenvalue.
The triangle and reverse triangle inequalities bound the full residual
norm. Intersect with the bound using all residual coefficients.
Drop candidates whose upper bound is more than 1e-12 below the best
lower bound. In descending approximate score clipped to the bounds,
take at most 128 contenders and evaluate their full quadratic forms.
Maximize after rounding scores times 1e13 to the nearest integer, with
ties in existing order. These are numerical bounds, without outward
rounding. The recorded gap compares the winner to the greatest remaining
upper bound or exact score. It can be positive if the shortlist binds.
The utility is one-step and unrestricted. It need not be optimal for
the discrete graph or the later frozen calibration.

`menu()` gives ID order. `acquisition(x,y)` reproduces all forecasts,
approximate scores, lower and upper bounds, shortlist and refined
scores. The SHA-256 commitment concatenates those arrays in this order
as little-endian signed 64-bit integers. Floating entries are rounded
after multiplying by 1e13. A forced purchase has one forecast and its
one-element prescribed ID array, with other arrays empty. The active
set has its own digest. Counts include all generated words, duplicates,
candidate evaluations, main matrix products, posterior entries, subset
updates and weighted incidences. They are work counters rather than
instruction counts. Platform-specific BLAS or eigenanalysis can affect
near ties and the rounded digests.

## Engineering checks

The [receipt](challenge_checks.json) is from the five synthetic tests.
A direct assignment implementation checks 81,920 combinations of local
tables, words and routing choices against the polynomial method. It
also recomputes forty fitted losses over the whole integration sample,
including selected programs under both caps. An independently expanded
likelihood checks the posterior, including no observations and both
opening responses. For one invented prefix direct quadratic scoring
agrees with the recorded bounds on all 3,072 candidates. Explicit
conditioning on either possible reply reproduces the selected gain.
The recorded buyer path on a separate invented example makes 92,162
forecasts over 32 purchases and spends 227 actions. The measured CPU
was 5.50 s common setup, 2.03 s for the buyer and .253 and .233 s for
the fits. The entire test process peaked at 234,664 KiB. This is a
local measurement, without timing attestation or a general performance
guarantee. The tests do not inspect any development example.

In construction, an uncompressed table exceeded its original 15 million
entry allocation. Reusing identical clamp polynomials and packing
coefficients resolved this before freezing. The first independent test
fixtures included invalid self-joints. Validation rejected them, and
only the invented fixtures were corrected. The two frozen computation
files stayed unchanged.
