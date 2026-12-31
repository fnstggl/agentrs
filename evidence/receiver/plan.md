# Retrying a patch after a local conflict

D09 development. On the last form [most imported links were
untested](../prefill/review/reuse_check.md). The [causal mark
test](../replica/falsifier.md) has a three-question conventional
solution. Test a different issue in collaborative editing. A local
change receiver has to decide **whether the reason for rejecting
a proposed change survives a later edit**. The receiver can be
order sensitive. It runs before any convergent merge. An unseen
operation, a permanent rejection and a deferred change may all
produce the same visible bit. A retry can separate them.

## Event interface

Every fresh document begins at committed root zero with displayed
bit zero. One purchase submits one to four deliveries and buys one
terminal bit. A delivery is one packed token

    ((id * 7 + parent) * 32 + metadata) * 2 + value

ID ranges 1 through 6, parent 0 through id−1 and value 0 or 1.
Repeated IDs inside a purchase must repeat an identical token.
Metadata from most significant to least significant is five bits,
author, section, final, manual, urgent. ID order limits ancestry,
not arrival. Count deliveries, ID and parent settings, five metadata
bits and one value bit per delivery, resets and replies.

Committed or permanently rejected IDs are ignored. A patch whose
parent is uncommitted has no effect and may be retried. A child
of the current committed revision commits unconditionally. Every
commit sets the current ID, metadata and displayed bit to those
of the patch. Previously committed IDs remain committed and cannot
become current again. A delivered change with a committed parent
other than the current ID is stale. The installed receiver ignores
stale changes. The Route control uses the installed rule, flipping
the value on an automatic (manual=0) commit. Keep and Invert use
installed semantics with identity and reversed output. Route and
the structural changes share a random output reversal. A fresh
head chooses only the lower-error reversal on a paid prefix,
identity on a tie.

For current metadata p and a stale proposal q form these eight
bits in order, indexed from zero

    author equal, section equal, p.final, q.final,
    p.manual, q.manual, p.urgent, q.urgent

All are observable operations on the history. A guard is the OR of
three disjoint pairs of signed literals. Each tuple [i,b,j,c] means
feature i equals b and feature j equals c. Require i<j. All six
feature indices distinct. Use lexicographically sorted triples
of such tuples, each value bit independent. No tables indexed
by conflict outcomes in a deployed graph.

* A new stale submission commits when the approval guard A is
  true. On denial, if a separate eligibility guard D is true,
  mark the ID pending. Otherwise reject permanently.
* In Latch, pending patches remain eligible until approved.
  Each retry commits when A is now true, else stays pending.
* In Recheck, a retry first requires D **in its new context**.
  Failure permanently rejects even if A would now approve.
  Otherwise evaluate A as in Latch. Patches are never retried
  implicitly.

A model is [mode,A,D], mode one of linear, route, latch or recheck.
Use empty guard lists for the first two modes. Both guard languages,
the four skeletons, context tests and routing are engineering.
A new program must wire its predicates and pending writes.
No hidden features, source ID, goal labels or true programs in
the procedure. Structural twins share both guards and coding.
Some coincide on all possible evidence. Count such cases.

## Probes and held-out goals

Buy a manual mark [id 1, parent 0, metadata 2, value 1] and then
an automatic mark [1,0,0,1] in separate purchases. For fixed and
adaptive comparisons use any direct question or fork as follows.

    direct(p,q) = (1,0,p,0), (2,0,q,1)
    fork(p,q,s) = direct(p,q), (3,1,s,0), (2,0,q,1)

Here p,q,s range over all metadata. A direct question reveals A
on the structural receivers. In a fork, if the first stale proposal
was accepted, the reply before coding is 1−A(q,s). If it was
denied the reply is D(p,q) A(s,q) in Latch, additionally multiplied
by D(s,q) in Recheck. Missing, duplicate, unchanged and recoded
cases must stay in all assigned comparisons. Restricting these
buyers to a common grammar does not constrain an eventual stronger
challenger. No ceiling claim from failure to find an experiment.

Goals use the following four sequences of patch IDs with the
corresponding parents indexed by ID starting at one. Each goal
draws independent fresh metadata and values in increasing ID order
and uses the identical token whenever an ID recurs.

| Deliveries | Parents | Issue |
|---|---|---|
| 1 2 3 4 2 | 0 0 1 3 | Retry after a second revision |
| 1 2 3 2 4 2 | 0 0 1 3 | Overlapping retries |
| 4 1 2 3 2 4 3 4 | 0 0 1 2 | Early child and late predecessor |
| 1 2 3 4 2 5 3 6 4 2 | 0 0 0 1 4 3 | Competing forks and descendants |

For each of 16 generator groups g=0…15 use Python
Random(18196350+g) to sample two independent guards uniformly by
sampling six distinct feature indices and pairing consecutive
indices, then sampling six separate randrange(2) signs for each
guard. Sort each pair and its literals together and sort the
three pairs. Draw A then D then randrange(2) for reversal.
Goals use Random(18296350+g), in table order, 64 examples per
row. Alternate randrange(32) and randrange(2) per distinct ID.
Primary score is terminal rating hits out of 256 on the longer
words. All interventions, including self-retries, are judgment
units within one generator. Keep the same goal inputs across all
paired comparisons. Separate each structural law and every control.
Use the original 16 graph with a fresh sign at 16 and 32, plus
a fresh 32 fit. Preserve the 16 and 32 ceilings separately.

## Before learner work

Attempt to disprove meaningful headroom by using exact conditioning
on direct and fork observations and optimizing for the stated
goal distribution. Include a fixed independent schedule. Count
the number of behaviorally different responses to retries and
report the distinction between hidden guard equality and equality
of every legal continuation. Compare two witnessed histories
from an installed collision. If an analytic solver saturates,
stop this source. No scoring of learner variants before the
screen. A learner would have to learn to ask about conditional
eligibility and to construct predicates that remain useful on
fresh overlapping forks.
