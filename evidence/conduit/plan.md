# Can joint interventions recover a missing route?

D09 development. On the [two-axis task](../intensity/decision.md),
a strong joint estimator corrected much of the error of fitting
one component at a time. Choosing between the initial estimate and
the conditional replacement could not have won. Earlier work on
[paired edits](../intervals/decision.md) used the measured effects
of individual substitutions. Here any set of up to **four**
activated contacts is uninformative in the same-frame rule.
A discovery must include the whole path. Can practice with
joint interventions teach the learner which contacts to connect?

This models the binary availability of a modular delivery line.
All settings and responses are simulated locally. There is no
access to external equipment or software. Compared with the
[priority network](../lanes/plan.md) there are no per-lane
observations, priorities or comparators. A probe elicits a
single bit at each tick. A signal can take any open route.

## Public settings and scoring

Submit eight consecutive frames from reset. Each frame is
a mask in 0..2^30−1, little-endian binary channel indices from
zero. Pay one reset, three ten-bit settings per frame, one
request, 26 moves, 240 individual bits and eight binary responses.
No replies before the final request. No hidden data besides
these replies reach the investigator. Order one is all zeros.
Order two uses masks 1,2,4,8,16,32,64,128. All further masks
are legal, repetitions charged. No within-order adaptation.

A display flip applies to the entire installation. The old
program shows contact 0 alone. Keep and Invert preserve its
input and use flips 0 and 1 respectively. Rebind uses one
contact sampled in 1..29. Two structural changes instead
measure actual delivery through five consecutive layers.
There are three tracks numbered 0,1,2, with addition modulo 3.
At each layer i=0..4 every track j has two outgoing contacts,
one leading to j, one to j+1. A hidden permutation of the 30
mask positions assigns a different contact to each edge in
layer, source and offset order. Bit one opens the contact.
All sources at the left are available. Delivery to any final
track counts. One batch can split or merge without congestion.

* Through uses a path of five contacts open in the current frame.
* Staged uses the first two layers of the previous frame then
  the last three of the current one. The intermediate availability
  set starts empty and is overwritten after each tick.

Twins share wiring and display convention. Every probe involving
at most four distinct contacts in total returns the same constant.
An all-open frame after reset distinguishes the timings. With all
open and then silent first-two-layer inputs versus silent and
then silent inputs, common current frames can have different
answers. A conventional solver gets this entire structural prior.
The graph supplied at deployment gets no host, key, permutation,
scores, masks beyond the current stream or label information.

Use groups 692200..692207, paired across the five mechanisms.
For each, use default_rng(g) to permute 30, then draw the new
single input and a flip with integers(1,30) and integers(2).
Use the sampled flip for the three changed installations. The
host propagates actual reachable sets. Test 256 fresh sixteen-tick
orders. From default_rng(g+1000000) draw 256 by 16 independent
integers in [0,2^30). For the last 128 orders replace ticks
after the first with their predecessor when the corresponding
independent 128 by 15 uniform draw is below .4. Otherwise keep
as drawn. No exclusions. Primary endpoint is fraction of
the 4096 correct readings. Report the second half of each
sequence and the two settings distributions separately.
Quality target .95. Useful no-growth margin 1/16. Keep one
D01 graph from 16, recomputing a single output flip by majority
agreement from zero on both prefixes, ties to direct. Include
a separate fresh 32 graph in competition. No routing in the head.

## Headroom before practice

Charge five CPU seconds and 512 MiB per full acquisition
policy, separately the same limits per solver including
proposal work, release and calibration. A cap miss counts
as zero. Record actual clocks and operations. Compare independent
uniform masks, a blind density sweep and adaptive acquisition
targeting complete paths and cuts. Check strongest offered
conventional methods including joint search over all edge
permutations, a conventional logic learner on pooled examples,
the fixed original, no-growth, matched random and the true
graph. Full enumeration of assignments may not be feasible.
Report bounds, aliases and actual search limits. Reconstruct
release through a clean consumer. A separate reader will try
to prove a ceiling or construct a competitive cold solver.
Do not promote from this pilot. Paired history-level differences,
50,000 exploratory comparisons at most and two-sided 95 percent
simultaneous Hoeffding intervals. Harm below .02, sham equivalence
within .01. The two structures are one simulator family.

If useful headroom remains, learn a joint generator from the
outcomes of partially disabling and restoring sets of contacts.
Train only on smaller assemblies. Compete with the same
generator without experience and with the best conventional
joint inference, including controls discovered during the screen.
Test the usefulness of transmitting an executable connection
pattern with all bindings removed on fresh installations that
retain only the relation. Reserve groups 692300..692307 for
receiver work and 692400..692407 for delayed disclosure. If
a constructive buyer already permits perfect recovery, preserve
it, record the ceiling and follow the failure path. Preserve
both negative and positive evidence. No confirmation or later
stage uses these examples.
