# Why a perfect route fit can miss nearly a third of deliveries

D09 development only. The adaptive solver reproduced every
answer it had purchased at 16 and 32. At 16 none of its 16
structural programs computed the actual delivery function.
Given 32 orders and permission to rebuild, 13 of 16 were
functionally exact. None recovered the literal permutation.
The two controls and the single-contact rebindings are exactly
solvable by simple fitting. Keep the conventional methods.

## Identification

All 96 minimal successful routes have five contacts. A reset
and four open contacts or fewer cannot distinguish the two
structural rules. After the anchors, one more order can
distinguish the timing and all single-contact alternatives.
With all settings open in tick one, only Staged stays silent.
The earlier input can matter when every current contact is
held fixed. In a straight route on the identity wiring,
two past open contacts (mask 65) followed by three now
(mask 17043456) give delivery. Replacing just the earlier
mask with zero removes delivery. The current-only port and
all its readouts merge the two second ticks.

The [structural derivation](review/support.md) recovers a
behavioral equivalence relation from the 96 terms. There
are 30! / 768 Through functions and 30! / 384 Staged functions
after normalizing the display. An eight-tick Staged word
has only seven informative bits, so 14 discretionary orders
permit exact identification on at most 45.88% of independent
uniform assignments, even adaptively. For independent uniform
masks this upper bound falls to 11.84%. These are expectations
for fresh independent wiring and buys. Neither the seeds
nor the fixed panel are treated as a hidden identification
service. The activation and fixed-schedule bounds do not
rule out .95 prediction accuracy or exact recovery at 32.
The [second derivation](review/conduit_read.md) bounds any
current-mask-only predictor at 78.17% Staged in expectation,
even knowing the wiring.

## Quality on 4096 fresh readings per device

Mean percent, eight paired devices per class. Each cell shows
the frozen decision on 16 followed by a **new** fit at 32.
Every arm within a purchase schedule uses the same paid data.

| Schedule | Solver | Through | Staged |
|---|---|---:|---:|
| Uniform | Best single input | 54.43 / 54.79 | 53.51 / 53.44 |
| Uniform | Fixed wiring library | 66.96 / 66.23 | 64.96 / 65.71 |
| Uniform | Pooled decision tree | 56.67 / 58.66 | 57.51 / 59.79 |
| Uniform | Random search | 67.50 / 66.82 | 65.29 / 65.88 |
| Uniform | Permutation exchange | 67.13 / 68.86 | 67.10 / 69.29 |
| Uniform | Equal count weights | 74.64 / 74.64 | 72.02 / 72.02 |
| Uniform | Estimated phase weights | 74.64 / 74.64 | 73.99 / 75.74 |
| Density | Permutation exchange | 67.62 / 68.41 | 66.78 / 68.48 |
| Density | Estimated phase weights | 74.64 / 74.64 | 73.51 / 74.87 |
| Design | Permutation exchange | 70.11 / 79.96 | 68.03 / 72.82 |
| Design | Estimated phase weights | 74.64 / 62.08 | 73.50 / 73.86 |
| Design | Route certificates | 72.37 / 96.74 | 69.14 / 98.97 |

The true-structure control scored 100% at both deadlines for
every rule and buyer. With the same certified solver **frozen**
from 16, the 32 scores remained 72.37 and 69.14. The strong
new fits exploit changed structure. The buyer and fitting
prior both matter. Permutation search on Design is far behind
route search at 32. Conventional count averaging avoids the
early cost of choosing one poorly constrained wiring.

On Design Through the count graph has exactly the same
weights at both deadlines. Two flips change. Groups 692205
and 692206 have 130 and 128 paid errors under the correct
display at 32. The latter ties to direct. Reversing these
predictions loses 4,116 fresh correct readings across both
devices. For the fresh route solver, all remaining 1,405
structural mistakes are unavoidable by **any** deterministic
readout of its released one-bit feature, even with the
evaluation answers for selecting that readout.

## What failed

The [constructive buyer](review/design.md) identifies disjoint
paths by thinning positive settings. Its fresh solver searches
over contact order and compatible matchings among paths.
In earlier engineering examples on 12 other pairs it reached
exact recovery in all 24 at 32. The actual paired study rules
out assuming saturation. The [independent reconstruction](review/certificates.md)
finds 19 ambiguity witnesses. Each has a second, different
wiring consistent with all the paid evidence. At 32 the
shortest separating words before right-padding with zeros are
5190 and 156161 for the two Through misses and 2052 followed
by 49216 for the Staged miss. A negative one-swap search on
that last case did not establish uniqueness. All witnesses
remain evaluator-only.

On 692201 Through the greedy cover loses one of four path
proofs at 17. A smaller new positive comes first. Its path
uses contacts within older, larger positive masks, so the
algorithm skips those masks in its disjoint search even
when their actual proofs remain compatible. This may lose
useful information. Improving an early predictive model and
retaining route witnesses are distinct interventions.

## Scope and costs

All three schedules spent 33,280 moves each, 40 tapes each.
Acquisition CPU seconds totaled .038, .046 and 16.047.
The adaptive route solver used 6.29 seconds for the forty
16-order fits and 7.85 seconds for forty fresh 32-order
fits before calibration. One fit never enumerates 30!.
The random and exchanged permutations each use 2,097,152
proposals when no exact singleton exists. The fixed library
uses both timings on each of 256 fixed permutations. The
reported timing range in its work dictionary records logical
feasibility only. The library tests both anyway.

The separated readers checked 2,120 deployed artifacts and
3,240 grades, plus 1,200 adaptive decision prefixes. All
eligible within the per-method caps. The original procedures
also replayed each purchase, choice and artifact using the
saved replies. This is internal checking with multiple
implementations. No outside sign-off or locked replication.
Keep every competitor. Test [joint credit](grow.md) in the
remaining early prediction gap. A late win by reconstruction
is already a demanding challenge to the frozen-graph claim.
