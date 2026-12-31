# Collapsing the unobserved colors

This is a supplied conventional challenger. It uses the public prior,
ordered purchases, and its own random streams. It never requests a
device identifier. The synthetic probes below are separate engineering
checks.

## Inverse procedure

Represent a layout in its acceptance order, with home first. The
successive rejection prior of the seven subsequent sites has mass
equal to the product of the reciprocals of the numbers of legal sites
at those steps. This matters near the border and when exclusion zones
overlap. Break distance ties with the smaller position. Capture compares
the nearest site with the previous winner at a discount of 16. The
winner history depends on the positions and rule alone. At each
proposed layout compute both such histories with fresh focus per order.

For each history the mismatch count with all colors off is the count
of positive replies. Switching a site on adds its count of negative
replies minus its count of positives when that site won. Reversal
complements the mismatch count. Thus all 35 palettes, two polarities
and two rules are summed directly. For mismatch count e the likelihood
relative to perfect agreement is 19^(-e). The geometry marginal L is
the mean of the 140 relative likelihoods.

Each fresh fit starts with 2,048 prior layouts. Use systematic
resampling over 11 successive powers of L from .03 to 1. At each
level use 18 Metropolis proposals per layout. Propose legal single
site replacements, exchanges of acceptance order, prior-conditional
suffix redraws and symmetric single or double displacements. Include
the prior ratio except when it cancels against a conditional-prior
proposal. Invalid and null translations consume proposals. The
log mean incremental weight sum approximates the log evidence relative
to perfect agreement. The empirical normalizer may have high variance.

Threshold evidence is calculated directly, giving .2 prior each to the
two signs at width 8 and .2/16 to each other legal width and sign
combination. Use .4 for geometry. The law log groups Default and
Invert together and separately records Shift, Nearest and Capture.
The likelihood integral at each geometry is exact up to floating
point. The finite particle support, law probabilities and posterior
predictions are approximate. Law ordering can be wrong.

## Public buyer

Carry 1,024 geometric particles through the ordered evidence using
incremental marginal likelihood ratios, systematic resampling and ten
Metropolis moves per update after the first. Skip updating after the
last order. Commit predicted noisy bit probabilities and a digest of
the prior transcript and proposed word before each call. The first
two forecasts exploit the common home response. Subsequent forecasts
use 128 samples with at least eight geometric draws for exploration.

Simulate 16 independent length-12 sequences per choice, half jumps
and half clipped walks. For each proposed question collect the signed
future votes in bins by clean four-bit reply. Apply the independent
noise channel to these bins, one bit at a time. Each pair of bin
vectors a,b becomes (19a+b, a+19b)/20. The expected optimal future
bit accuracy on this empirical sample is one half plus the sum of
absolute resulting signed votes divided by twice the total number of
draws times future ticks. Subtract the corresponding prior accuracy
and add .004 times the noisy reply mutual information in bits.
Maximize over 192 simulated orders then one sweep replacing each of
the four positions by all possible sites in randomized coordinate
order. Including replay this scores 1,217 questions per decision.
The projected single program used at deployment can fall short of
the unrestricted bitwise utility. The query objective is a heuristic.

## One released program

Draw 384 layouts with colors, rules and signs from the approximate
mixture and vote on 192 new length-12 simulated tasks. Peak takes
the most likely conditional palette and geometry among the final
samples of the leading geometric family, or the most probable signed
threshold if a simple family leads. This is a likelihood nominee
within the chosen geometric rule. Medoid maximizes empirical agreement
over the sampled programs and Peak, fitting the sign on paid answers
for each program separately.

The primary release includes these alternatives, every width 1..15
and the following open geometric projection. For a fixed geometry
and integer credit, collect each handle's sum T of signed paid
answers and sum B of simulated posterior signed votes when winning.
For displayed colors d indexed by handle, the independently fitted
sign equals d[0]. This is feasible exactly when the sum of
(2d-1)T is at least d[0], including the positive-sign tie rule.
Optimize the sum of (2d-1)B by taking preferred signs, falling back
to enumerating all 256 masks by Gray code for infeasible solutions.
Emit unsigned colors by flipping d if its home bit is one. Handles
may disappear and all output positions are sorted. Relocation and
deletion sweeps on individual handles alternate with credit sweeps
over 0..16, for at most four distinct geometric starts and three
rounds each. This is local search. Internal caches of winning
indices are discarded. The release contains only the selected
threshold or geometry.

Utility in the fit receipt lists Peak, Medoid, projection, and
unrestricted majority accuracy on the solver's simulated tasks.
This last number is conditional on its empirical forecasts. It is
neither a ceiling on the true problem nor an evaluated live program.
All three programs share the inference bill.

## Independent engineering fixtures

Only unrelated synthetic installations were used during development.
There was a pre-freeze buyer error in a smoke test. The second
channel output had used 20b instead of a+19b, violating conservation
of mass. The erroneous results are retained in
[the development log](solver_prefreeze.txt) and excluded from the
following comparison. This correction preceded any main study use.
The test now sums all 16 possible noisy replies directly and checks
all forecast probabilities, expected utility and mutual information.
It also checks conditional likelihoods, acceptance-order prior, fitted
polarity and optimized colors against direct finite enumeration,
including paid ties. The test bridge includes the actual C++ source.
These are implementation checks by the algorithm contributor.

Build from the evidence directory with one CPU thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/snap
g++ -O3 -std=c++17 -march=native -shared -fPIC snap/review/solver.cpp -o work/.cache/snap/solver.so
g++ -O3 -std=c++17 -march=native -shared -fPIC snap/review/solver_checks.cpp -o work/.cache/snap/solver_checks.so
python -B -m unittest snap.review.test_solver
python -B -m snap.review.solver_fixtures | cmp - snap/review/solver_fixtures.json
```

Library overrides are SNAP_SOLVER_LIB and SNAP_CHECK_LIB. The fixture
command writes timing to stderr. Floating point and random expression
evaluation can vary across builds. The recorded deployment library
build used 7.90 CPU seconds once. The test bridge is unnecessary for
deployment.

Fixtures use six paired layouts, 32 adaptive or uniformly random
orders including the openings, and one adaptive control check each
on Default, Invert and Shift. Each receipt stores hits out of 1,536
each for jumps and walks in projection, Medoid, Peak order. The signs
are independently fitted after 16 and 32, including the frozen
16-order models. The law field on an installation indexes Default,
Invert, Shift, Nearest, Capture from zero. The fitted law field is
the highest estimated mass among four groups combining Default and
Invert.

| Orders | Law | Projection 16 | Fresh 32 | Medoid 32 | Peak 32 |
|---|---|---:|---:|---:|---:|
| Random | Nearest | .9193 | .9570 | .9580 | .9398 |
| Random | Capture | .9143 | .9419 | .9409 | .9333 |
| Adaptive | Nearest | .9631 | .9753 | .9753 | .9809 |
| Adaptive | Capture | .9263 | .9516 | .9516 | .9638 |

Refitting the signs on frozen programs changed none of the fixture
means. The three control checks were perfect. There were misses even
on the adaptive route. Projected accuracy fell to .8883 on one
Nearest and .8968 on one Capture with all 32 orders. Peak had better
adaptive means at 32, supporting retention of all three choices.
These small engineering draws cannot establish superiority or a
universal identification result.

[Recorded CPU times](solver_cost.json) include synthetic replies
in the buyer, with a maximum 1.50 seconds for 32 orders. The maximum
fresh fit took 1.47 seconds at 16 and 2.16 at 32. Peak resident size
was 30,892 KiB for the fixture process. These estimates exclude graph
lowering, final sign calibration and evaluation. They do not bound
other draws. The number of sweeps is fixed while rejected site draws,
valid proposals, and local projection work vary.
