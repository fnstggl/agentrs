# Distinguishing a dictionary from its repair rule

Only the mathematical prior and independent synthetic fixtures enter
these checks. The deadlines allow substantial information. They do not
guarantee exact identification. A construction below can identify the
repair very reliably while leaving enough command ambiguity to exclude
.95 mean quality.

## What the conflicts identify

Grant the display sign. The second response on two keys is a conflict
exactly for an inverse pair. For two distinct noninverse keys, exclude
the two keys and both inverses. An additional conflicting third key
exists precisely when the first two edges form a directed two-edge path
in either order. That key closes the directed triangle. A repeated
single key never conflicts. Structural behavior therefore differs from
both controls, which respond to repetitions at lags one or two. Different
signs already differ on the first tick.

Collapse the 15 inverse pairs. Two resulting undirected edges meet
exactly when some orientation of the second gives the triangle test
with the first. Recover the six items as the five-edge cliques of
this intersection graph. Pairwise intersecting edges either share a
vertex or fit in a triangle, so these cliques are exactly the stars.
Each edge belongs to its two endpoint stars. Orient one edge arbitrarily.
For any adjacent edge, knowing which orientation makes a directed path
determines its orientation. Connectivity propagates this to all edges.
The sole remaining orientation choice is global reversal.

Protect commutes with transposition, including on conflicts. The two
orientations are a forced tie. Promote instead deletes the column ending
at the new source. For distinct a,b,c consider

    c→a, b→a, a→b, a→c.

Promote returns 0010. Reversing every edge gives 0011. No shorter
sequence separates the transpose. Through three ticks only a conflict
on tick two could have caused an asymmetric update, and that conflict
just reverses the sole relation. Exact enumeration finds 2,400 differing
length-four strings, with goal-law probability 10621/3600000. The repair
rules themselves separate on x, inverse(x), x at tick three.

The behavior counts per sign are 30!/(2 × 6!) for Protect and 30!/6!
for Promote, or 97.217 and 98.217 bits respectively. The formulas
divide by all item permutations, and by global reversal only for
Protect. All distinct behaviors have a witness of at most four ticks.
This length is different from the cost of *finding* a witness.

The exact-prefix construction `identity.canonical` takes up to 225
inverse tests, 105 × 2 × 26 triangle tests and two final tests. Each
prefix could be padded to a legal reset order. Conditional on the
correct sign, repeating each 31 times with majority votes bounds the
chance of any oracle error below .000039 by a union bound. This is
well outside both budgets.

## A timing-only construction

Fix keys 0 through 15 in order. Their first conflict occurs by the
sixteenth distinct key because a strict order on six items contains
at most 15 comparisons. Double each of the first 12 in one order.
In another, give the first 12 once and double the last four. Pad the
end to 24. The first conflict is followed by a conflict under Protect.
Under Promote any immediate duplicate is safe. This separates even
unrelated dictionaries in noiseless behavior.

For a stronger noisy test, allocate r extra copies of each key at
positions 16 through 2, proceeding backwards. Whenever an order is
full, start another containing one copy of the prefix through the
current position. Put each extra copy immediately after its key.
Ignore final padding. With r=12 this takes 14 orders. Adding r=14
takes another 16. The mandatory 48 repeats have true conflict zero
on both structural devices and estimate the sign by majority. This
uses all 416 or 832 moves. Conditional on a structural device, call
Protect when any key has at least 7 of 12 or 14 of 26 observed
duplicate conflicts after decoding.

| Deadline | Worst probability of calling Promote on Protect | Worst probability of calling Protect on Promote |
| --- | ---: | ---: |
| 16 | .000542 | .000753 |
| 32 | .000000295 | .000000449 |

The first bound uses one guaranteed conflict key. The second uses
a union bound over 15 keys. Both add the anchor sign-error tail,
charging ties as errors. These are rule diagnosis bounds with no
claim about the official graph head or emitted code.

**Why this fails at prediction.** Fourteen commands remain unseen.
Permuting those commands preserves every likelihood. The 16 fixed
edges touch at least five vertices, ruling out a nonidentity item
permutation fixing them individually. Transposition followed by a
permutation could fix only mutually disjoint inverse pairs, at most
six directed edges. Thus there are at least 14! equal-likelihood
behaviors for each dictionary even after all 32 orders.

For any acquisition limited to these fixed 16 keys, couple a uniform
dictionary with its reshuffling on the 14 unused keys. Share report
noise, buyer randomness and fresh inputs. Both worlds have the same
marginal law and give identical measurements. By the triangle
inequality any estimator has mean loss at least half the mean true
disagreement. The following check uses 16,384 independently simulated
dictionary pairs with one goal each. Hoeffding's inequality on
whole-word fractions gives a simultaneous one-sided 95% margin
sqrt(log(40)/(2 × 16384)) on the two disagreements.

| Rule | Mean disagreement | Nominal upper mean quality |
| --- | ---: | ---: |
| Protect | .293596 | .858508 |
| Promote | .276065 | .867273 |

These estimates apply to the restricted set of 16 fixed keys. A buyer
using the remaining keys can escape the coupling.

## What the likelihood permits at each deadline

For a candidate with d disagreements over N reported bits the likelihood
is .9^(N−d) .1^d. The fixed buyer's probabilities of its choices,
conditional on its past, are common across hypotheses. Reporting errors
never alter the hidden update. Every finite observation is possible,
including under a wrong dictionary. A relative likelihood of 9^k for k
fewer mistakes is evidence, with no guarantee of uniqueness.

For arbitrary adaptive designs grant the rule and sign, assume a fresh
uniform dictionary, and condition on independent algorithm randomness.
Discard the two mandatory orders and the first tick of every remaining
order by conditioning on their independent noise. There are
n=23 × (orders−2) potentially informative binary reports. For each
behavior the map from noise to transcript is bijective, even if the
buyer reacts to earlier replies. Thus the 2^n transcript probabilities
are 9^(n−j)/10^n, each repeated C(n,j) times. From M equiprobable
behaviors any decision rule can count only one correct guess per
transcript. Giving it the largest 2^n entries of the combined M lists
and dividing by M gives a success upper bound.

| Rule | Failure lower bound at 16 | Failure lower bound at 32 |
| --- | ---: | ---: |
| Protect | 1.5755 × 10⁻⁷ | 1.4614 × 10⁻⁴³ |
| Promote | 1.9656 × 10⁻⁷ | 4.4837 × 10⁻⁴³ |

To translate this into a weak quality bound, two different inverse
matchings differ on at least four keys, producing at least eight
different ordered two-token answers. If inverses agree but triangle
sets differ, each side loses at least one triangle and its reversal.
Each of the four triangles contributes six ordered three-token
differences. Those triples have distinct tokens. The remaining case
is Promote transposition above. Taking the smallest of these three
prefix bounds, distinct behaviors disagree on at least

    min(8 × .975/30², 24 × .975 × .95/30³, 10621/3600000) / 36

of the goal population. This also holds modulo a global output flip,
since all canonical behaviors agree on the first tick. Decode any
predictor to the closest behavior modulo a flip. An incorrect decoding
requires loss of at least half that minimum distance by the triangle
inequality. The same argument allows a later free sign choice for an
otherwise frozen predictor.

The resulting lower bounds on mean error are only around 10⁻¹² at
16 and 10⁻⁴⁸ at 32. They exclude perfect guarantees and say little about
.95 quality for unrestricted schedules. No conclusion follows about
the actual fixed development draws.

## Reproduce from the evidence directory

```sh
python -B -m unittest precedence.review.test_identity
python -B -m precedence.review.identity | cmp - precedence/review/identity.json
python -B -m precedence.review.unseen | cmp - precedence/review/unseen.json
```
