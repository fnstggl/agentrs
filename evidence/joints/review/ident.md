# What an eight-call recipient can check

Independent design analysis from the public laws. No pilot, practice or
recipient seed enters these calculations. From the evidence root run
`python -m unittest joints.review.test_ident` and
`python -m joints.review.ident`. The latter prints the [receipt](ident.json).
Error grid keys 1, 3 and 5 are twentieths. Population calculations use
the raw independent word law, before duplicate filtering, removal of
paid probes or sampling the 256 designs. No gate decision follows.

## A selective guard for a changed-law donor

Use `guard(ask)` or the equivalent `guard_next(y)` and
`guard_decision(y)`. Keep a donor only if its offered law equals the
returned call. Otherwise use the no-message solver on the identical
tape. All buyers can ask the same questions without the donor.

The four-token design U = [0,5,9,17] clamps mounts 0 and 2 to opposite
positions. One part runs from both to mount 1. Mesh forces equal source
positions whatever its parity. Stop always works by setting mount 1 to
the complement of the forbidden target. This is shortest for **uniform**
Mesh versus Stop separation. For every word of length at most three the
two laws' possible answers intersect even when each catalog is forced
homogeneous. Idempotence, order invariance and identical parts reduce
the exhaustive check to 1,351 subsets of the eight clamps and twelve
oriented edges. U and the always feasible empty word collide on the
original bit. A known Stop entry can be falsified in three tokens by
clamping its forbidden pair and drawing its edge. No single legal
design feasible on Plain can reject every Stop table. Homogeneous
forbiddance of 00 and of 11 would require two pins of each polarity.
All four pair codes would then need to occur on edges, requiring at
least eight tokens.

Buy [], [0,1], [] and require the two empty readings and the complement
of the middle reading to agree. If they do, call Stop when at least four
of five U readings match the anchor, Mesh when four differ. Abstain
otherwise. Stop buying guard information once the decision is fixed.
If the first two anchors already conflict there are six spare purchases,
if only the third conflicts there are five. Use them for individual parity
checks and a row check when possible. After four U calls, unanimity or
a 2–2 split fixes the decision, leaving the last slot for a catalog test.
A 3–1 split requires the fifth U. All paths use eight purchases and at
most 39 actions. These probes prioritize checking the law. Many paths
buy little or no evidence about individual entries.

Write f,m in probability units, and let e be f for Mesh and m for Stop.
The probabilities of unanimous correct and incorrect anchors are
A=(1−m)²(1−f) and B=m²f. Let G(t)=(1−t)⁵+5t(1−t)⁴. For independent
recipient errors the wrong call probability is B G(e)+A G(1−e), at
most 0.0164794921875. The correct call probability ranges from
0.26721 to 0.83801. Tests integrate all 256 adaptive response paths
under both orientations and all nine rate pairs.

Condition on a true Mesh or Stop recipient and a structurally faithful,
truth-identified **opposite-law** donor fixed independently of recipient
noise. If rejected, require exact fallback parity including eligibility.
Because Q lies in [0,1], expected harm against this same-tape fallback
is then at most 1.648 points, below two. This is unconditional over
recipient responses. Accepted wrong transfers can be arbitrarily bad
within the score range. A mistaken extraction, a same-law part mismatch,
a different acquisition policy or a different baseline needs a separate
bound. Plain and Rewire answer U like Stop.

## Exact identification

The noiseless relaxation has a sharp worst case of 13 calls including
the two openings. A row test clamps mount 0 at b, mounts 1,2 at 0,1 and
draws one part from 0 to both. Reversing both edges gives a column test.
Stop rejects exactly when the corresponding forbidden bit equals b.
Ask both rows of part zero. Two positives identify Plain or Rewire,
separated by [3,4]. Rewire leaves both rows feasible as the one at
mount 2 moves to 3. Two negatives identify Mesh, then two zero pins and
one edge read each parity. Mixed answers give Stop and one bit, leaving
nine more bit tests. The solver checks all 1,058 structures under both
orientations. Fixing the orientation leaves at least 1,057 structures
even if Plain is omitted. All differ on legal assemblies, so ten
informative bits cannot suffice.

With positive noise every finite transcript can occur under every
structure. Grant the correct law, orientation and rates. Each response
after the two calibration calls has conditional probabilities between
e=min(f,m) and 1−e. For any tree of t calls and any one structure its
leaf probabilities are majorized by the product of t binary channels
with error e. Indeed, the two child distributions are each majorized by
the same shorter product. Applying their separate doubly stochastic maps
and mixing the two branches to obtain the actual split proves induction.
A decoder for N uniform structures has average decision-region size
2^t/N. Concavity of the interpolated sum of the largest leaf probabilities
gives the following upper bounds after averaging all rate pairs.
They concern exact recovery, which is stronger than high Q.

| Budget | Mesh upper | Stop upper | Best possible error on either symmetric pair at .25 |
| --- | ---: | ---: | ---: |
| 8 | .60415 | .03462 | .103516 |
| 16 | .89817 | .60271 | .024290 |
| 32 | .97928 | .88276 | .001784 |

## Limits on a frozen bit

For each pair, count exact surviving assignment sets after each joint,
weighted by all 60 choices. Start with the uniformly placed pins.
The two Mesh catalogs 00001 and 10000 give clean outcomes 00,01,10,11
with masses .434542, .164777, .164777, .235904. A single binary
representation may be given separate, perfect real-valued heads for
the two truths. For fixed heads the best bit for each word depends
only on its outcome pair. Thus exhaust the seven binary partitions
and a constant, fitting each coordinate by its within-cell mean.
At f=m=.25 even this relaxation has paired mean MSE at least .027061.
At .15 it is .053039. The .25 long-only floor is smaller at .018469.

Consequently a bit reaching .02 loss in one of those two .25 worlds
cannot do so in the other. Any reliable such bit would classify them.
After the common openings every distinguishing observation is one
binary-channel use and agreeing answers give no information. Repeating
a separating probe attains the binary testing bound in the table when
the pair and sensor are known. Thus with identical side information
and an equal prior the chance of exceeding .02 loss for a 16-frozen bit
is at least .024290, even with oracle head updates later. This is an
absolute loss floor for a two-world subproblem, separate from donor harm.

For Mesh 11000 versus Stop 00000 the clean disagreement is .687690.
Any common real forecast incurs paired average MSE at least this
disagreement times (1−2e)²/4 at equal rates, by using the pointwise
midpoint. At .25 this exceeds .04298. Here a separately refitted
oracle head can help substantially, so the common forecast restriction
matters.

There is also calibration loss. Grant the true structure and allow
each next call to target either clean bit. With fair unknown orientation,
independent uniform rates and no donor information, the sufficient state
is the two reply counts and their positive totals by clean bit. At leaves
average the posterior variances for the test mix. Multiply by the prefix
probability so that the two child costs sum, then minimize over the clean
bit queried. Include both mandated opens. The optimal expected loss as a
function of fixed feasible fraction is the infimum of affine functions,
hence concave with equal endpoints by symmetry. Its minimum is about
.008671, .003984 and .002169 at 8, 16 and 32. These bounds require the
stated independent prior and test mix. Neither they nor the exact-recovery
bounds justify a general claim of superiority.
