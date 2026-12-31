# What the contact bits determine

These calculations use only the abstract displacement prior and
independent synthetic fixtures. They give an exact reconstruction by
order 26. At order 16 that same schedule still has **20!** distinct
behavioral completions. Neither conclusion is an impossibility result
for other 16-order schedules.

## Symmetry and shortest witnesses

The display flip is the first report. The two initial four-stroke
orders separate the three control patterns from structural behavior.
After orientation, repeating one key four times gives 0111 for immediate
repetition, 0011 for lag two, and 0000 under either structural law.

The second landing reports whether two displacements are opposite.
For keys x,y that do not sum to zero, the third landing reports a
return to either the first position or the origin. Excluding the
known inverse of y, exactly one third key returns to the origin.
Its inverse gives the key for x+y. This also works when x=y. Thus
agreement through three steps gives the same addition table. Adjoin
zero, and the map taking one layout to the other is an additive
bijection of the plane. Over the prime field it is linear. Conversely
every invertible linear change of coordinates preserves the entire
landing history.

The group has 48 × 42 = 2,016 elements. Its action on bijections is
free. Each law and sign has 48!/2,016 behaviors, or 191.9723 bits of
information. Inverse pairs alone leave 2²⁴ × 24!/2,016 classes per
matching. For different layouts, a disagreement about inverses is
visible in two ticks. If the inverses agree and the addition differs,
three are necessary and sufficient.

For equivalent layouts, the laws differ on x,y,x,y for any inverse
pair, giving 0111 versus 0110. A difference requires visiting one point
three times, including the initial mark if applicable. Nonzero moves
require at least four ticks for that. If the layout is entirely unknown,
a fixed universal test takes exactly 14 ticks. Repeating one key 14
times suffices. The following construction defeats every shorter test.

* With at most seven distinct keys, assign first coordinate 1 to all
  of them and give them different second coordinates. The lifted
  first coordinate visits no residue three times through tick 13.
* With m>7 distinct keys, designate D=m−7 keys occurring just once.
  At least 2m−13 are available. Assign these first coordinate 2, the
  rest 1. Use distinct second coordinates within each class. The
  lifted running sum increases to at most 13+D. A triple visit would
  require lifted coordinates p,p+7,p+14. There are at most D possible
  values of p, including the starting position. Each span of 14 must
  include between 1 and 6 increments of type 2. Translating all their
  second coordinates by the same offset can therefore leave equal
  endpoints for just one offset per span. Avoid the at most six bad
  offsets among seven possibilities.

Any such partial assignment extends to a bijection.

## A finite reconstruction

After the mandatory openings, let X be key 0 and U1 through U6 be
keys 1 through 6. In order three, execute

    X repeated 20 times | U1 | U2 | U3 U3 | U4 U4 U4 | U5 U2 U2 U2 U2

Tick 14 identifies the law. At tick 20 each point of the X line has
been marked three times counting the initial mark. Decode the first
all-zero block after the prefix as giving an independent Ui, using
U6 if none. Up to the first independent candidate all tests remain
on the line. Exhaustion of the 5! assignments of the other multiples
of X shows that every fully collinear block after a collinear prefix
has a hit, even under Toggle. At the first independent candidate the
entire block consists of new, distinct off-line points. The last
block uses the earlier collinear U2 as its repeated shift. Five
collinear candidates exhaust the remaining nonzero multiples. The
checker also tests every possible first independent displacement and
its preceding line assignments, 17,544 prefix cases across both laws.

Write Y for that independent key and normalize X to (1,0), Y to (0,1).
The two supplied pair scripts pass an exhaustive independent check.

| Law | Script |
| --- | --- |
| Paint | XAABABAYYYYYAXAAYBBXAYBXXYBBBAAX |
| Toggle | YBXXXAYBAAYAYXAXABBXXBBBAAABYXXB |

For each law the 46 × 45 ordered assignments of A,B outside the basis
give 2,070 different 32-bit signatures. Enumerate the signatures in
the solver and read the unique pair per measured word. A deployed
program needs only the recovered displacement vector and mark update.
No lookup by goal script is required. Normalization is harmless by
the linear symmetry. There are 23 pairs, for 2 + 1 + 23 = 26 orders
and 828 moves through identification. The remaining six orders bring
the paid total to 32 and 1,032 moves. The exact layout reproduces all
clean bits, so the agreement head recovers the correct sign uniquely.
Even recomputing the finite test per pair requires only 47,610 word
simulations. These are operation counts, without a runtime claim
about a particular executable.

## What to expect at 16

With no noise every consistent behavior has the same likelihood under
the buyer's realized choices. Under the uniform prior every orbit also
has the same weight. For an unrestricted design, there are at most
2³¹ possible replies per long order for Paint. For Toggle an upper
bound is 783,051,638. Count paths by total marks and whether the current
cell is marked. A move can reach any other point, a hit removes a mark
and a miss adds one. This deliberately allows the displacement choice
to vary with state. Even with these relaxed capacities each law
requires at least seven free orders, hence nine in total. Capacity
alone leaves 16 undecided.

For the reconstruction above, taking the remaining labels in ascending
order gives exactly 13 pair queries by 16. The first 28 labels are
then determined in the chosen basis. The last 20 have never appeared.
All 20! permutations preserve the entire transcript and are inequivalent
since a basis is fixed. Expected exact recovery conditional on this
evidence is at most 1/20! under the ideal prior.

A separate goal-law calculation bounds the quality of **any** buyer
confined to a fixed 28 labels through the lock. Draw a uniform layout
and independently shuffle its unused 20 entries. Both worlds have
the same marginal distribution and identical lock observations.
Use the same algorithm randomness and goal script. If their targets
differ on fraction d, the sum of the two frozen predictors' errors is
at least min(d,1−d), even granting a separately chosen arbitrary late
output flip in each world. Taking expectations bounds mean score by
1−E[min(d,1−d)]/2.

The synthetic replay uses 32,768 independent layout pairs, one fresh
56-tick script per pair. Folded disagreement lies in [0,1/2]. Hoeffding
with a union bound over the two laws gives a nominal simultaneous
one-sided 95% margin sqrt(log(40)/(8 × 32768)).

| Law | Mean folded disagreement | Upper mean score |
| --- | ---: | ---: |
| Paint | .385409 | .809172 |
| Toggle | .383380 | .810186 |

These estimates concern the specified prior and the fixed label subset.
They place no bound on a buyer covering more labels, and give no success
claim about particular stored groups.

## Error floor of the old features

Grant the true layout, sign and complete prior history. Restrict access
to the current key to its equality indicators with up to r previous
keys. This covers the old lag features. After t ticks let m be total
marks, c the current point's mark, and h=m−c. Each fresh uniform move
can reach 48 other points, of which h are marked. Up to min(t,r) keys
can be identified. Even if these are maximally informative, the
indistinguishable remainder costs at least

    max(0, min(h,48−h) − min(t,r))

mistakes summed over all 48 fresh choices. For the continuation, a
miss moves to (m+1,1), a Paint hit to (m,1), and a Toggle hit to
(m−1,0). Weight the immediate cost and continued expected error over
the 48 choices with fresh probability 1−min(t,7)/35. Give the copy
branch zero immediate loss and its most favorable feasible next state.
Backward induction from tick 56 gives exact rational lower bounds,
shown rounded down.

| Current-key information | Paint error | Toggle error |
| --- | ---: | ---: |
| One lag | .225339 | .161756 |
| Both lags | .209127 | .145603 |

For a frozen head on fresh independent reset scripts, the probability
of at most 716 errors in 14,336 bits is at most exp(−256 D(q∥p)),
where q=716/14336 and p is the corresponding lower bound. This uses
the exponential chord bound for each whole-script loss in [0,1].
No within-script independence is assumed. Even granting both lags the
probability is below 3.82e−12 for Paint and 5.40e−6 for Toggle.

## Reproduce

From the evidence directory, with the Python standard library only.

```sh
python -B -m unittest plotter.review.test_tile
python -B -m plotter.review.tile | cmp - plotter/review/tile.json
python -B -m plotter.review.coupling | cmp - plotter/review/coupling.json
```
