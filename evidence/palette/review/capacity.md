# How much can the first 16 orders identify?

This calculation is for the ideal prior of a **fresh uniform balanced
theme**, conditional on either structural mechanism and a known display
flip. Assume the theme is independent of buyer randomness, practice,
the other twin's data and evaluation scripts. The buyer may choose new
orders using all earlier replies. No finite list of public seeds is used
as a prior. In particular this calculation does not assign probabilities
to the eight deterministic development cases or to a procedure supplied
with a correlated group key. It reads no measured panel.

| Budget and access | Upper mean score | Upper probability of .95 population score | Upper probability of .95 on one fresh panel |
| --- | ---: | ---: | ---: |
| Any buyer, lock at 16 | .922690 | 1.066e−9 | .219 |
| Same graph, arbitrary later flip | .923566 | 2.131e−9 | .239 |
| Fresh fit at 32 | 1 | 1 | 1 |

The second row even allows an oracle to choose the sign from later theme
information before the independent goals. Bounds on the unrestricted 32
case are inconclusive. The finite-panel event refers to 256 independent
words from the specified editor distribution. It is weaker than
a statement about population quality. The .95 target is beyond the mean
16-order capacity of this model, even for a predictor outside the grammar.

## Number of themes

For one row let A, B, C denote sums of the eight indeterminates in each
role. Let AB* mean the sum of eight matched products aᵢbᵢ, and similarly
for other starred products. The polynomial for an allowed ordered triple is

    ABC − AB* C − AC* B − BC* A + 2 ABC*.

The coefficient of exponent three on each of the 24 variables in its
24th power counts the labeled balanced tables. The +2 implements row-wise
inclusion–exclusion at a triple equality.

For a single flag index let i,j,k,h be how often it supplies the matched
products AB*, AC*, BC*, ABC*. The three remaining single multiplicities
are r = 3−i−j−h, s = 3−i−k−h, t = 3−j−k−h. Discard negative entries.
Give this index weight 6³/(i!j!k!h!r!s!t!). Convolve eight copies by
addition of the four matched counts to obtain weights W(a,b,c,v).
Writing f = 24−a−b−c−v, sum over nonnegative f

    W(a,b,c,v) (−1)^(a+b+c) 2^v (24!/f!) (f+a)! (f+b)! (f+c)! / 6^24.

The factorials count assignments to the unmatched single columns after
placing the matched factors. Exact integers give
2,603,513,841,445,901,846,056,149,102,087,664,393,550,561,280,000
role tables. Equivalently, see `role_matrices` for the ungrouped count.
The acceptance rate of the three-column rejection draw is about
0.0000516503. The independent signs multiply the count by 4²⁴. Denote
the result by N, with log₂ N = 208.8330086314. There are 4N+16 displayed
functions across mechanisms and signs, or 14N possible joint population
draws of theme, rebind and one shared changed-device sign.

Enumerating all 1,344 local rules on 256 palettes gives distinct functions,
each balanced. A one-tick installation separates distinct rules on some
palette. Paint with zero at root isolates the display flip. Different
single bit controls separate on a one-hot palette. A structural theme
cannot equal a control because root reads flag zero and every style
depends on three essential inputs.

## Timing and forced ties

Every sequence of replacements alone gives the same transcript for the
two timings of one theme. For a known rule, install at zero, then paint
with only flag c open. This flips the else branch under Reference and
holds the previous value under Capture. One tick cannot separate timing.
For a restoration test, insert a push of any inner key
between these two steps and replace the final paint by a close. Three
ticks are necessary for a timing disagreement specifically on a close.
Pushing the root then closing restores current bit zero under both laws.

With unknown rules, the first free order can always separate the timings
in five ticks. Give each flag a distinct two-element subset of five ticks
and activate it at exactly those two. Install any key and repaint four
times. On the selector's three zero ticks, the else flag takes both values
because its two-tick set differs from the selector's. For instance use
palettes 15,113,146,164,72. Complementing the same subset of flags on
every tick preserves this property and gives 0,126,157,171,71.

For a lower bound on any four-tick prefix of that order, complement
columns to zero on the first tick and permute them. The rule family is
closed under these operations. There are C(15,8) = 6,435 multisets of
eight remaining three-bit columns. In every case a selector has two
distinct other flags constant on their respective branches, so suitable
signs make one rule constant on all four palettes. A script of four ticks
can reobserve at most two installed keys. Give both that same role triple
and choose their signs separately to match any anchored zero-palette bits
by complementing both outputs if needed. The balanced completion exists
by taking three copies of all eight cyclic translations of the triple,
one translation per role assignment, and permuting rows. Other keys seen
only once cannot separate timings. This lower bound allows the prefix to
depend on both anchors and forbids feedback inside the order.

## Relating local and population error

Let w be the probability of a nonroot style at a uniformly selected scored
tick. Track the probability p[d] that root is still recoverable and depth
is d. Start at p[0] = 1. Each close moves to max(0,d−1) with mass .22.
Each push moves to min(5,d+1) with mass .24. Paint stays with .22.
Replacement stays with .32 except that at depth zero it permanently
destroys root. At the cap a push acts as a replacement while retaining
root beneath the stack. Average p[0] **after** each of 24 steps and
subtract from one. This gives w = .9360248308102984.

Conditional on being nonroot, the active key is uniform. For Capture its
installation palette is uniform, and for Reference its current palette
is uniform. Commands, including stack survival, do not depend on either.
If two known-timing themes differ on dᵢ of the 256 palettes at key i,
their population disagreement is w Σ dᵢ / 6144. Local distances and
multiplicities from **each** local rule are

| Distance | 0 | 64 | 96 | 128 | 160 | 192 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Count | 1 | 34 | 280 | 714 | 280 | 34 | 1 |

A one-key change must preserve all three roles and hence costs at least
128 disagreements. Multiple changes also cost at least 128. Flipping one
branch attains the minimum w/48. For identical themes at different timings,
every installation agrees. All nonroot ticks other than installations
use independent palette draws and disagree with probability one half.
The resulting gap is (w−.56)/2 = .1880124.

## Counting transcripts and quality

The first mandatory order exposes only the granted flip and root. The
second exposes eight independent branch signs. For a fixed random tape,
each reply prefix determines the next order. Thus there are at most
L = 2^(8+8(n−2)) transcripts at n orders. Exact identification succeeds
on at most L/N of the uniform themes, below 1.814e−27 at 16. At least
28 orders are necessary for guaranteed identification by this count
alone. No sufficiency is asserted. Even if arbitrary additional observations
can select either orientation of a frozen graph, there are at most 2L
possible predictor functions.

As a first check, themes within .05 of the same predictor are within .10
of each other. Thus Σ dᵢ ≤ 656. Convolve the distance histogram 24 times,
even allowing unbalanced neighbors. The volume through that radius is
1,480,546,682,896,915,726,676,973, giving a success fraction below .002686
at 16. The following argument is stronger and bounds the mean too.

Fix an arbitrary predictor h over input histories. At nonroot key i and
its effective palette x, let qᵢ(x) be h's probability of displaying one
after undoing the given sign. This integrates over the remaining public
context. Conditional on h viewed as a fixed function, the distribution of
fresh inputs uses no theme data. For each possible local function f define

    eᵢ(f) = Σₓ |qᵢ(x) − f(x)| / 16.

Thus for any theme T the mean error p(h,T) is at least
w Σᵢ eᵢ(Tᵢ) / 384, discarding any root errors. No assumption that h is a
grammar member, probabilistic decoder or local rule is needed.

Take b = 55/8. Let t be the smallest local eᵢ(f). Complement closure gives
t ≤ 8. A candidate at distance k in units of 16 from a nearest rule costs
at least max(t,k−t), by minimality and the triangle inequality. For the
histogram counts H above,

    Σ_f b^(−eᵢ(f)) ≤ Σ_k H[16k] b^(−max(t,k−t)) ≤ M.

The middle expression is convex between consecutive breakpoints, so its
maximum is at 0,2,3,4,5,6 or 8. Exact rational evaluation gives M < 1.018016.
Multiplying over keys and enlarging the sum to all local assignments
bounds each predictor's exponential mass by M²⁴. Sum over L possible
predictors, even when selection is adaptive, and divide by N. With
α = 384 ln(b)/w and B = min(1, L M²⁴/N), this proves

    E[exp(−αp)] ≤ B,    E[p] ≥ p₀ = −ln(B)/α.

The second inequality follows by Jensen. For p ≤ .05 the success bound is
B b^(384 × .05/w), rounded conservatively up to min(1, B b²¹). Use 2L for
a free later flip. The same argument applies to randomized algorithms
by conditioning on independent internal randomness.

## Independent finite-word check

Given theme and fitted predictor, the 256 fresh reset words are independent
in the ideal model. Let each Xᵢ in [0,1] be the fraction wrong in a word.
They need not have identical means. Their average expected error is p.
For λ > 0 and u = 1−exp(−λ), convexity on [0,1], independence and the
arithmetic-geometric mean inequality give

    E[exp(−λ Σ Xᵢ) | theme, predictor] ≤ (1−up)^256.

As a function of z = exp(−αp), the right side is (1+u ln(z)/α)^256.
It is increasing and concave on [exp(−α),1] if 255u/α ≤ 1−u.
Jensen and the exponential bound therefore replace p by p₀ on the
right. For the event of at most 307 errors out of 6144, put q = 307/6144.
The script uses u = (p₀−q)/(p₀(1−q)) if positive and admissible. Markov's
inequality gives exp(−256 D(q||p₀)) with binary relative entropy in nats.
No tick-level independence is assumed. This probability bound applies only to fresh runs.

## Passive schedules and replay

For a fixed independent script `capacity.fixed_limit` computes each key's
set of observed installation or current palettes. The product of the
numbers of distinct local response strings upper-bounds possible leaves.
Do not condition this calculation on a transcript generated adaptively.

`passive.py` also integrates the leaf bound over independent legal Editing
words with the stated command probabilities. For Capture, only installation
ticks can add a bit. For Reference any nonroot tick can. A finite command
recurrence counts the informative ticks per word and convolves over words.
The 16-order mean score upper bounds are .879501 and .907740 respectively.
For Capture at 32 the mean informative budget is only 142.4 bits, and the
mean score upper bound is .942321. These are averages over independent
script choices. They give no bound for an individual seed.

The registered six-tick separating prefix starts by reinstalling a known
key at zero. It leaves 552, 168, 24, 8 and 0 locally constant candidates
after the consecutive paints. Capture has only one continuation, Reference
at most 30 given the anchored bit. Even granting an arbitrary adaptive
remainder gives mean score ceilings of .917431 and .921732 at 16 orders.

Run from the evidence directory. The scripts use only the standard library.

```sh
python -B -m unittest palette.review.test_capacity
python -B -m palette.review.capacity | cmp - palette/review/capacity.json
python -B -m palette.review.passive | cmp - palette/review/passive.json
```
