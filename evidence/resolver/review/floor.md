# A population limit conditional on fixed coverage

Development diagnosis by an internal reviewer who wrote the separate
challenge rival. The [simulation plan](floor_plan.md) followed inspection
of the pilot. The only imported component in the estimate is the
public deterministic schedule in resolver.design. Use one CPU thread
from evidence after placing the files in resolver/review.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RESOLVER_FLOOR_LIB=/tmp/resolver_floor.so
g++ -std=c++17 -O3 -march=native -fPIC -shared resolver/review/floor.cpp -o "$RESOLVER_FLOOR_LIB"
python -m unittest resolver.review.test_floor
python -m resolver.review.floor
```

## What the inequality says

A deployable frozen prediction on this design is measurable with
respect to the first 16 questions and replies, the future input and
any extra randomness or experience independent of the new installation.
The refitted head only reads the first response, which is already known.
The population minimum mean squared error over *all* such estimates
equals the posterior variance averaged over prefixes and inputs. A
real-valued estimator with no program or work cap can attain it. Further
constraints and forfeits cannot improve the bound. This uses no
information from replies 17 through 32. Evaluating a 16 procedure
conditional on its own later replies and then pretending that
conditioning was available at 16 would change the problem.

For fixed prefix t, let p(t) denote its probability and a(t) the
probability-weighted sum of the true response functions in the basis
of 241 distinct first/last rules. Solo and Choose have separate prior
coordinates, so the matrix repeats 120 basis rows. With K the fresh-law
Gram matrix, integrated minimum loss is

    E ||f||^2 - sum over p(t)>0 of a(t)' K a(t)/p(t).

For a dynamic law let B be its 120 by 120 diagonal block. Independent
draws with replacement give E ||f||^2 = trace(B)/360 + 2 mean(B)/3.
For a single configuration use the average diagonal instead. Given
any two supports and length, count words that hit both by inclusion
and exclusion. The expected product of two selected flags is one
quarter times this probability plus one quarter times the probability
of the same position. For matching read policies the latter means
the first hit of the union occurs in the intersection. For unlike
policies this key must also have no later occurrence. Average over
uniform lengths 12 through 18. This analytic kernel uses no finite
held words.

For each dynamic law, visit the 295,240 sorted triples with multiplicity
1, 3 or 6. For the 15 nonempty prefix words the unanimous bits are
forced. Enumerate both replies for each divided bit. Each resulting
likelihood numerator is a product of 1, 2 and 3. Add the numerator
times multiplicity to all three support coordinates with repetitions.
The common denominator for joint masses is 120^3 times 3^16.
Check every prior marginal and total in unsigned integers. Norms and
matrix products use binary64. The equal dynamic mixture hides the law.
The balanced five-case comparison weights Plain twice after orienting
the display, then Solo, Choose and Revise once each. With either
empty answer those are the conditional weights. The separate dynamic
law bounds grant a 16 estimator knowledge of its true law.

## A specific cold competitor

The second routine receives only the 32 oriented binary replies and the
shared fixed questions. It recomputes the exact finite posterior up to
floating point under the balanced prior. For every sorted triple the
bit masks of its wrong predictions identify immediate contradictions
(all wrong), divided responses (at least one wrong), and the number of
divided replies supported by two votes. Thus a consistent triple has
likelihood 2^k / 3^d where d and k are the latter two counts.
Every mask, including the empty mask, is legal under either policy.
With q the 2048 correlations of these votes to the posterior mean, add
one vote at a time minimizing Kii + 2 sum Kij - 2 t qi, for step t
and existing votes j. Then replace each vote using the same objective
with t=6 and the other five fixed, stopping after no improvements
above 1e-12 or ten sweeps. Minima use the first binary64 minimizer.
The comparator is this single-start six-vote rule, a cheaper variant
of project. No method chooses between the pilot's tested solvers using
the simulated answers.

Only once the six votes are locked does the assessor compute their
conditional expected loss by integrating the true installation within
each law given the 32 replies. This conditioning is an assessment
variance reduction, using no law for decisions. Plain, Flip and all
120 Solo profiles are integrated exactly. The simulation shares three
installations, coding and all routing draws between the dynamic laws
in each group. Averages are over groups. The difference between the
two marginal expectations needs no independence between caps.
The tests check the Gram formula against the public routine, exact
integer subcases, direct ordered-triple likelihoods, conditional loss,
and representative compiled D01 plans and refits.

## Uncertainty and scope

A single true vote and any legal decision vote have squared distance
at most 1/2 by the joint-flag formula. Convexity extends this to
mixtures. The balanced random part has range at most 1/5 since the
other three controls are integrated exactly. For n independent groups,
sample standard deviation s and range R, use the empirical Bernstein
inequality (Maurer and Pontil, 2009, Theorem 4) on both signs of four
means with union bound. With t = log(2 * 8 / 0.05) the radius is

    sqrt(2 t / n) s + 7 R t / (3 (n-1)).

Treat the recorded pseudo-random draws as iid under the mathematical
model. The simulation estimates population expectations. It does not
enumerate generation seeds. Operation counts include every candidate
triple and projection vote. Recorded CPU covers native calculation
including diagnostic assessment. Setup, grading and simulation costs
are distinct from live inference. This is an information and model
comparison without an attestation of end-to-end timing or deployment
of every simulated fit. The D01 builder accepts arbitrary six masks
of the two kinds, each with two cells. All inference work is bounded
by the stated loops on arrays independent of the number of simulations.

Results apply only to fixed coverage and expected squared probability
loss. They cannot establish a limit on different buyers, hit counts,
correlated transfer data, altered priors, subsequent edits or a particular
small exposed panel. A positive equal-dynamic gap rules out simultaneous
superiority on both changes for this schedule even if a per-law gap
is inconclusive. A balanced gap alone could come from a control case.
No sign-off.

## Results

The [record](floor.json) contains 16,384 simulated pairs and every
control profile. Values below are losses. The gap is the unrestricted
16 loss minus the conventional 32 loss, or equivalently the improvement
in quality afforded by this 32 solver over the best possible 16
procedure in each comparison.

| Prior at assessment | Exact-prefix 16 | Cold 32 | Gap, simultaneous 95% interval |
| --- | ---: | ---: | ---: |
| Choose, law supplied to 16 | .050023 | .052688 | −.002665 [−.003237, −.002093] |
| Revise, law supplied to 16 | .045612 | .045628 | −.000017 [−.000758, .000724] |
| Equal dynamic, law hidden | .053680 | .049158 | .004522 [.003918, .005126] |
| Balanced five-case, law hidden | .027827 | .019663 | .008164 [.007922, .008405] |

The cold decision uses the same balanced prior in every row. Its error
on all three static controls is zero to rounding. The mixed-law bounds
imply an acquisition disadvantage even before quantizing a frozen
forecast to sixths. The estimates do not prove a separate per-law
limit against cold. They also give no basis for treating the threshold
.01 for improvement over no growth as a minimum gain over frozen.
