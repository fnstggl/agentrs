# Can a perfect circuit pass the tap intervention?

**No on the independent fair population with an optimal fresh binary
head.** This is an exact control calculation after registration. It
does not score any development device. Leave the original draw, arms,
decision thresholds and failures intact. Retire this source as planned.

In draw.cut, one site in the first set of five is replaced with an unused
site. In fit.compile_groups the median of each five-site set feeds a
single agreement decision. Suppose every wire had been recovered.
On independent fair inputs, the other four sites must split two and two
for that changed site to matter (6/16). Then the new bit must differ
from the old one (1/2). The median changes on 3/16. Agreement changes
only when all remaining medians agree, which has probability 2^(2-k)
for k disjoint groups. Independence makes these factors multiply.

The fixed single pixel is independent of agreement because complementing
all bits preserves agreement. The best two-entry head therefore gets
1 - 2^(1-k). Even the identity head after the tap replacement gets
1 - (3/16) 2^(2-k). Population majority refitting retains that accuracy.

| Groups | Intact | Replaced tap | Fixed | Excess after tap | Independent replacement of one whole median |
|---|---:|---:|---:|---:|---:|
| 2 | 100% | 81.25% | 50% | 31.25 pp | 50% |
| 3 | 100% | 90.625% | 75% | 15.625 pp | 75% |

G2-v2 asks for a positive intact effect and for the upper bound on
cut minus fixed to be nonpositive. The tap changes the computation, yet
a correct graph retains most of its predictive power. Increasing the
sample size on these inputs would make that residual clearer. A failure
of this condition alone cannot diagnose faulty induction. The proof
does not cover spatial correlation, imperfect recovery, finite head
estimation, or a different fixed reference. It does not establish
whether a particular finite draw passes. The separate comparison against
strong restarts remains essential.

## Why a stronger intervention still needs a witness

A complete independent replacement of the message from one median also
illustrates a trap. For three groups the replacement ties fixed accuracy,
yet the chance of agreement conditional on its new output is 1/2 for
one and 1/6 for zero. A constant negative decision hides this information.
Flipping one median for two groups merely inverts the target, so head
refitting recovers 100%. Neither score alone certifies removal of the
relevant distinction.

For future sources, before launching, take a known correct reference
through the real compiler. Construct twin inputs differing in the
necessary distinction, fix all unrelated inputs, and copy an independent
message through the proposed cut with the same replacement on both twins.
Check that intact and sham separate the twins, the cut merges their
deployed features before the head, and restoration recovers the original
outputs exactly. Also check the existing aggregate criteria under each
goal distribution and a fresh head. Reject inadequate tests before
training. No substitution into this frozen study.

## Reproduction

Run node influence.js and compare stdout to influence.json. Pure enumeration,
32,768 and 1,048,576 equally likely assignments including five independent
spare bits. One spare supplies the registered replacement. All five supply
the additional diagnostic. The active pixel represents the fixed pixel
by complement symmetry even if the central site is inactive. Counts are
indexed by observed feature then truth. Heads break ties toward zero.
No training or hidden results enter this computation.
