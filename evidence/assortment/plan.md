# What can a tally reveal about a sequence of choices?

D09 development. [Conditional traversal](../detour/decision.md)
admitted experiments that disabled rejections and isolated a
single path. Keep the question of generating a whole conditional
explanation from endpoint errors. Here a display combines six
hidden choices. The same change in a tally may come from
different individuals, and two changes can cancel. We need a
predictor of how the tally changes if we rearrange the offers.

This is a local simulation of substitutions in a catalog. No
real consumer, preference data or external system is involved.

## Experiment

Each of six positions has a permanent strict preference order
over eight items 0 through 7. An offer is a nonempty subset
represented by its eight binary availability flags, low bit for
item zero. Every reset order specifies three consecutive offers
before receiving a single vector of eight counts summing to six.
The counts describe **only the final choices**. Preferences and
the display code persist across orders. No position identifiers,
intermediate choices, random tape or mechanism keys are exposed.

* Keep uses six ascending rankings. Always choose the highest
  available item, with 0 preferred to 1. Code changes only
  the display by rotating bins one position to the right.
* Single has six copies of the first random ranking.
* Static has six independent random rankings. Choose the
  most preferred item in each offer.
* Sticky has the same six rankings. On the first offer take
  the most preferred item. At every later offer keep the
  previous choice if available, otherwise take the current
  most preferred item. Reset only at order boundaries.

Single, Static and Sticky use the same random rotation c.
The reported count for item i is in bin (i+c) mod 8. Each
paid order costs one reset, three mask actions and one read.
Charge 24 availability settings and eight bin readings per
order. Use [1,1,1] then [2,2,2] as common calibration. All
masks 1..255 are legal thereafter. At 16 orders freeze the
entire graph including all preferences and state updates. At
16 and 32 fit only the display rotation by minimum total
absolute count error on all paid orders, taking the smallest
shift on ties. Include a separate new program built from all
32 for every method. Same D01 limits. Use five CPU seconds
for acquisition and five per fit with head, 512 MiB, one
thread. Charge failure as zero quality.

For each g = 1013200..1013207 use default_rng(g) and call
permutation(8) six times then integers(8) for the rotation.
Use no seed or record index in fitting. Independently use
default_rng([712350,g]) for 256 unseen six-offer sequences
shared across cases. The first 128 sample each subset by
drawing integers(2,5) then choice(8,size,replace=False).
Draw the remaining 128 by integers(1,256,size=(128,6)).
Keep g+1000 and g+2000 for recipient and delayed-revelation
diagnostics. No practice or evaluation overlap.

Score Q = 1 minus mean absolute **sum** of eight bin errors
divided by 12. Moving one choice between two bins loses 1/6
on that order. A useful gain over no growth is one corrected
choice every three orders, or 1/18. Target 1. Preserve the
.02 control harm limit, both goal strata, eight independent
groups and the 50,000 simultaneous contrast allocation. This
panel is for screening and diagnosis only.

## Hypothesis

Can experience learn which parts of a tally belong to the
same hidden decision, and use this to propose a joint
computation? Before learning, test reconstruction from
arbitrary and deliberately informative offers. Require a
mechanical replay and conventional pooled search, including
whole-ranking moves, matched random, a fixed library, the
unchanged computation, no growth, disagreement buying, a
separate active solver and privileged reference execution.
Keep ambiguity, cap failures and stronger designs visible.

If there is measured headroom, train on independent smaller
mixtures of rankings with public responses only. Estimate
the effects of adding, replacing or removing one contributor
by predicting held-out count changes. Use these estimates
to propose a full ranking given the other inferred choices.
Compare to replacing one whole ranking by exhaustive best
response and by random generation under the same deployment
cap. Cross proposals and the choice among them. Credit the
supplied grammar and inversion techniques separately. No
training on a saturated source. At most two substantive
revisions, with no claim from a diagnostic improvement alone.
