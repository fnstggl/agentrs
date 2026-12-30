# Independent check of conditional prediction on the two finite lists

The credit policy has 16 changed histories, two per group. Recovery
history 106 remains unresolved. Even assigning that history a difference
of −1, the late one-program medoid exceeds the unrestricted early
ceiling in conditional mean by **at least 15.1867 percentage points**
on the 512 uniform inputs and **15.1342 points** on the 512 structured
inputs. These conservative lower bounds average over all 16 histories.

| Credit quantity | Uniform inputs | Structured inputs |
| --- | ---: | ---: |
| Upper bound on early optimum | 78.5490% | 78.6028% |
| Lower bound on late medoid | 93.7357% | 93.7370% |
| Lower bound on increase in unrestricted optimum | 21.4367 pp | 21.3842 pp |

The third row gives the unresolved history a lower bound of zero.
An unrestricted decision may ignore late replies. A specific medoid
need not achieve the unrestricted optimum, so its difference uses
the more conservative bound of −1. Accuracy for each unresolved tape
ranges from zero to one. Means give each tape equal weight after
normalizing by its own conditional mass and list length.

## Reconstruction

The [reader](check_resolution.py) checked purchase and fit seals,
regenerated the exogenous questions and both input lists, and used
no true specimen labels, held replies or realized late answers.
It verifies prior multiplicities by summing ordered clipped path
pairs backwards through each supplied union of occupied sites.
Both modes are eligible. The prespecified opening and conditional
question choices are fixed by past measurements and exogenous
randomness. A hypothesis matching each observed reply induces the
same adaptive path.

Within each complete support, use a separate integer recurrence for
agreement on 48 independent uniform sites. Its state is the pair
of preceding hit bits and the difference of cumulative readings.
Select a single supported program maximizing weighted agreement,
breaking ties by larger prior weight and then earlier index. Repeat
within **every** cell of identical later reply vectors. The choices
are fixed before scoring either list. Direct weighted votes at each
input give the unconstrained optimal reading, the chosen program's
score and the score of the recorded live program. Adding the cell
tallies with their original weights integrates possible replies
without conditioning on whichever ones were actually obtained.

## Scope

Of 80 tapes the original search reported 62 complete. The extra
search reported 12 additional completions in 18 attempts, using
210,056,155 additional trials. Across 74 complete tapes the review
checked 1,266 weighted profiles and 1,020 reply cells. Six recovery
tapes remained unresolved. Partial witness sets never enter the
prediction averages as complete posteriors.

This checks the recorded stopping conditions, physical legality,
weights, branch choices and finite-list scores. Exhaustiveness still
depends on the underlying inverse search. The review ran no new
inverse and made no independent assertion that no map was omitted.
The reviewer also implemented the earlier particle method. Its
sealed choice is a fixed input here, with no replay of its search.

The comparison holds each purchased history fixed under the stated
generating prior. The histories from a shared group need not be
independent and no partner transcript is used for inference. This
quantifies information left by those measurement choices on those
lists. It gives no bound on the realized scores of particular
specimens, a different buyer, a new population, or the feasibility
of recovering the support under the original compute allowance.

From the evidence directory run

```sh
python -m unittest strata.review.test_resolution
python -m strata.review.check_resolution
```

The [summary](resolution_audit.json) rounds rational endpoints
outwards. The tests exercise clipping multiplicities, direct short
word enumeration, the fixed branch representative and the unresolved
case arithmetic.
