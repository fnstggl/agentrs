# What a short arbitration transcript establishes

Independent development checks on the [design](../plan.md), using no
pilot observations, purchases, practice histories or held cases.
Run from the evidence root with one numerical thread.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest council.review.test_order_bounds
python -B -m council.review.order_bounds
python -B -m council.review.tournament_screen
python -B -m council.review.order_draws
python -B -m council.review.order_frequency
```

Each reader prints the receipt bearing its name. The first two use finite
counts. The other two are separate engineering measurements.

## Which object can be identified?

A first challenge tests exactly one tournament comparison. Any two
different tournaments therefore have different response functions.
Even without idle proposals, every tournament on at least four roles
contains a transitive triple. Take a role beating two others, then
use the losing of those two followed by the winning one. Starting at
the top of this triple, only Appeal accepts the final proposal.
In natural order [3,1,2] and [3,2,2] have the same first rejection
and final challenge but only the former accepts on Appeal.

Idle makes the policy especially cheap to identify. The final reply
to [1,0,2,0,1] is a structural Appeal bit for either comparison
direction. Exhausting shorter patterns up to relabeling shows each
admits a total order with identical response vectors under both
policies. These short examples can be padded to nine.

Latent orders are ambiguous. In [the six-role reduction](order_bounds.json)
fix the first order to increasing by relabeling. The majority's inversion
set is the intersection of the two remaining inversion sets. Restore
all first orders by orbit counts. All 373,248,000 ordered triples yield
32,768 tournaments and, allowing either policy, 65,536 behaviors.
The number of profiles per tournament ranges from 54 to 264,334.
A transitive majority using Leader is equivalent to the corresponding
single order. Its prior probability of transitivity is about .5099 at
six roles, at most .06761 at 24 by restricting to four disjoint sextets.
No transitive draw occurred in the separate 24-role engineering sample.
Multiplicity of explanations persists even when behavior is known.

## Acquisition limits

For an explicit support bound split 24 roles into A, B and C of eight.
Voter one puts C above a strict alternating interleaving of A and B.
Voters two and three put B and A respectively above alternating
interleavings of the remaining two blocks. For each cross-block pair
two voters oppose, so its majority reveals the interleaving voter.
In an alternating ordering even the internal order of each side can
be read from its distinct cross-block win counts.

Inside one block two orders are now specified and the third is free.
Insert the items successively in first-order sequence. If item i
disagrees with dᵢ earlier items in the second order, placing it at
successive cuts among those items in the third order gives at least
dᵢ+1 distinct extensions. The inversion coordinates run independently
from 0 to i−1. Summing the products over all orders therefore gives
8! times the product of i(i+1)/2 for i=1..8. The three independent
blocks and eight choices of interleaving sides give at least
8[(8!)²·9!/2⁸]³ distinct legal tournaments, exceeding 2¹²⁶. The
first two compulsory traces reveal no comparisons between positive
roles. At 16 only 112 discretionary replies are available.

Even at 32, universal exact identification fails for Leader. For any
i below j in a transitive order, leave one ranking alone, move i just
above j in another and j just below i in the third. Their majority
reverses only that pair. Under the transitive reference each step
can compare just one of 276 pairs. At least 36 reversals agree on
every tested step after 32 traces, 164 after 16 and 244 after six.
Couple the buyer randomness and noise to the same path under the
reference. For equal prior weight on the reference versus a uniform
single reversal, the error probability is at least the unseen
fraction divided by two, or .4420 at six. This conditional test
does not represent the random triple prior or a Q penalty. If both
hypotheses must be transitive, just 23 upward consecutive comparisons
in three traces suffice to verify a supplied order without noise.

### Population bounds for purchases independent of a donor

Let M=24!. A uniform order has maximum atom 1/M. Exchangeability
bounds the maximum atom of a majority tournament by A(24)/M.
A(n) bounds its number of automorphisms. Nonregular tournaments
split into invariant degree classes, so take the largest product of
bounds across all nonempty two-block splits. For odd n also include
n A((n−1)/2)², by fixing a vertex in a regular tournament and
preserving its two neighborhoods. This gives A(24)=4,822,335 as
an upper bound.

Grant the true mode, sign, rates and even feedback after each bit.
The given noise can be simulated by extra randomization after a
symmetric channel at error min(f,m)/(1−|f−m|), using fractional
rates. With internal randomness fixed, each hypothesis maps its
n-bit error strings bijectively to channel transcripts. If a decoder
can satisfy prior mass at most V/M per transcript, it can cover a
total mass at most V·2ⁿ/M in units of error strings. For any one
string the available prior mass is at most one. Fill these slots
with most probable strings first, allowing fractional last capacity.

| Traces | Route exact upper | Majority exact upper | Route MSE lower |
|---|---:|---:|---:|
| 6 | 1.493e−15 | 7.197e−9 | .0090637 |
| 16 | .57917 | .88107 | .0003486 |
| 32 | .99181 | .999955 | .0000011 |

The last column averages over rates and allows arbitrary prediction.
To see it, draw an independent order from the posterior after purchases.
The minimum expected squared loss is the expected probability of a
true admission rejected by that draw, times (1−f−m)², by conditional
variance. On Route a challenge wins exactly when all preceding items
are lower. Write G(i) for the probability that the current item is a
particular role and all preceding items belong to a fixed set of i
other roles. Average (i/24)ᵗ over t=1..24, multiply by 1/24 and
mix equally with the corresponding sextet value. Conditional on the
current item, the intersection size k has a hypergeometric distribution
from drawing five of the other 23, giving (k/6)ᵗ on that half.

For a role with i lower in the first order and j lower in both, the
directed disagreement contribution is G(i)−G(j). The differences
i−j are independent insertion coordinates in the permutation count.
Round each cost down to units of 1/100,000, convolve their histograms
and use each cumulative volume for V in the channel argument. Sum
the resulting lower tails. These bounds do not exclude .97 for a
cold predictor. Any donor-dependent order of purchases violates the
no-information premise.

## What a receiver can check

[appeal_probe.py](appeal_probe.py) gives the donor-independent procedure.
Follow the two openings by [i,0,j,0,i,0,j,0,i] and its exchange, twice,
with i=1 and j=2. Of the 16 nonzero challenges in these four traces,
two pass without appeal and all pass with appeal. Use the 16 known
anchor bits and 16 idle rejections to flip when over 16 mismatch.
Call Appeal on at least nine corrected nonzero successes. A union
bound at .15 error gives mode error at most .002211 for Leader and
.001063 for Appeal, counting sign ties as possible errors.

The four-trace version uses only the openings and one exchanged pair.
Orient by anchor majority. Among the six later nonzero responses,
accept Appeal on four successes or on three plus both first nonzero
successes. Its upper errors are .012976 and .018448 respectively.
This leaves two discretionary traces.

With a **correct supplied relation** the full schedule has three true
admissions for Leader and seventeen for Appeal, out of 48. Sum the
two-binomial count probabilities against the squared error of the
specified 18-choice posterior mean. Take the worst true setting and
the worse bin. This bounds the loss for the graph with the correct
mode, unconditionally over the measurement noise. Add .94² times
the mode-error bound, so conditioning on a successful test cannot
bias the calibration calculation. Expected Q is at least .994400
on Leader or an ordinary order and .996725 on Appeal. These are
expectation bounds over new readings given a correct, executable,
in-budget representation. On Appeal this schedule buys no comparison
information at all. On Leader it probes one pair. No check of general
donor validity follows from the high score on a true message.

[tournament_screen.py](tournament_screen.py) gives a separate option.
After the short check insert roles 3..11 and 12..20 into two paths,
each new item placed just before the first item that beats it. Every
later vertex beats its immediate predecessor. On a match both traces
have all eight admissions under either policy. Accept a message at
ten or more corrected yeses. Add the anchor sign bound to the error
probabilities. Match rejection is at most .006646.

On an independent unrelated graph, the disjoint paths have independent
rank restrictions. For Route, insertion i sets a new record with
probability 1/i. For three orders, count uniform rank insertions in
each voter, keeping the partial ranks of leader and predecessor.
The recurrence uses the actual update rule. Its histogram counts all
(9!)³ profiles. After convolving the two histograms, use .97 on a
true admission and .15 on a rejection to upper-bound acceptance.
The [bounds](tournament_screen.json) are .016414 on Route, .053504 on
Leader and .421228 on Appeal. This is weak against unrelated Appeal
and says little about nearby rivals. **The path choice reveals at
least sixteen donor comparisons** and all internal comparisons by
transitivity when a single order is known. A packet deletion on that
same tape retains the disclosures. Keep the fixed primary schedule
and a genuinely cold buyer separate.

## Can the transitive policy class reach the target?

Every fixed transitive order without appeals has population admission
frequency a=ΣG(i)=.07913333. For the true tournament let b be its
admission frequency. Write Z and Y for their binary outputs on a
random objective position. Even a freely fitted population head
leaves binary residual variance

    b(1−b) − Cov(Y,Z)² / [a(1−a)].

Since Cov(Y,Z)=a(E[Y | Z=1]−b), a lower envelope is
b(1−b)−a max(b,1−b)²/(1−a). It is concave. Replacing b with an
unbiased sample frequency within a fixed graph therefore gives a
conservative expected lower bound. Preserve possible negative values.
This holds for any selected fixed order independent of future goals,
including one informed by the entire true tournament.

[order_frequency.json](order_frequency.json) uses 131,072 independent
engineering graphs and four full/sextet stream pairs per graph.
Multiply by the independently averaged price gap squared. The resulting
simultaneous upper limits on mean Q are **.967292 for Leader and
.855219 for Appeal**. These are Monte Carlo limits for the registered
population, with no appeal allowed in the transitive competitor.

[order_draws.json](order_draws.json) separately grants an oracle head
fitted on each sampled pair of evaluation streams. Optimistic mean
Leader losses in Q points are 4.471 for the best constituent voter,
4.714 for rank sum and 4.325 for outdegree. Dropping Appeal on the
correct majority graph costs at least an estimated 13.319 points.
The two engineering readers share a simultaneous two-sided 95%
Hoeffding family of 14 estimates with independent graphs as units.
The frequency-envelope loss radius is .114 points and the oracle
loss radius .085 points. These results locate a reason to model
cycles and stored context. They establish neither a learned advantage
over conventional majority inference nor a transfer safety guarantee.
