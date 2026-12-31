# What can a total fare reveal about a transfer?

Local D09 development. A [page formatter](../pages/decision.md)
revealed individual boundary choices, enabling full conventional
recovery with 32 carefully chosen orders. Held validation helped
some receivers but still admitted plausible wrong fragments.
Test whether feedback can teach a procedure to recover and use
a group when no individual decision is shown. A fare transfer
can also prolong the life of a ticket. Several unrelated validity
windows run concurrently, and the effect of an early renewal can
disappear completely in the final price.

## Local simulator

A request starts with no tickets. Submit eight boardings in order,
then read one signed integer for the whole itinerary. A token
4i+d−1 means anonymous route i in 0..23 after d in 1..4 units of
elapsed time. Pay one reset, route, delay and commit per boarding
and one terminal request. That is 26 primitive moves and one
reply. First order eight copies of token 3. Second order [3,0]
repeated four times. All later tokens arbitrary. No intermediate
feedback. Buy 16 such requests to freeze, 32 overall. Only legal
input, price, previous choices, replies and independent random
draws are available. No installation identifiers, future workload,
target groups, ticket state, clean bills or fault information.

* Keep charges one unit per boarding. Reverse reverses its sign.
* Waiver charges one except on a single free route b.
* Issue assigns a separate ticket to each of four groups of six
  routes. Board free if the ticket for the current route's group
  was issued at most three time units ago. Otherwise issue a new
  ticket for that group now, charging one. Free transfers never
  change an issue time.
* Extend uses the same groups and validity interval. Every
  boarding resets the relevant group's time, even when free.

The three last rules also have a single fixed sign, either +1
or −1. For g=1224800..1224807, numpy.random.default_rng(g)
draws b via integers(1,24), then sign 1−2*integers(2), then
permutation(24) in consecutive groups of six. Every noisy reply
is the sign times (total plus offset modulo nine). Use
default_rng([61209,g]), draw random(32) < .10, then integers(
1,9,size=32), and multiply. Match these offsets across rules and
buyers. The occasional error never changes a ticket. Reserve
g+1000 and g+2000 for reuse and late evidence. No practice,
validation or confirmation on these development cases.

## Grading

Use default_rng([61210,g]) and independent journeys.
First draw routes integers(24,size=(256,12)) and delays
integers(1,5,size=(256,12)). Next draw routes integers(24,
size=(256,16)), delays integers(1,4,size=(256,16)) and
random((256,16)). If the last entry is below .40 use the
same route as the preceding emitted boarding, excluding the
first. Reset each journey. Compare the final signed predicted
amount with the clean signed total. Score each as one minus
absolute error capped at four units and divided by four,
averaging 512 journeys equally. Report exact matches and the
two strata too. Goal .90. Require 1/16 improvement over no
growth, saving one capped fare error every four journeys.
Keep .02 harm including plausible wrong transfers. Use eight
paired groups and bounded simultaneous two-sided 95 percent
intervals for at most 50,000 development comparisons.
Do not promote on this small panel.

At 16 release one D01 program computing a nonnegative total
by streaming over tokens. A fresh sign minimizes the sum of
capped absolute errors on the purchased itineraries, positive
on ties. Refit this sign alone from zero at 32 and also build
fresh solutions on all 32. Give each buyer five CPU seconds
per 32 purchases, each fitted release five CPU seconds including
lowering and head. One thread and 512 MiB peak. Misses score
zero. Record all attempts, purchases, computations and bytes.
No answer lookup on journeys. An engineered solution alone
can only establish feasibility.

## Screen and learning question

Use specs [mode,b,groups] with Python integers. Mode 0 has b=0,
groups=[] and no discount. Mode 1 has b in 1..23 and groups=[].
Modes 2 and 3 implement Issue and Extend with b=0 and groups
the four sorted lists of six route IDs, sorted
lexicographically. All conventional solvers receive the model
families. buyer(ask) returns a dict with x,y,events. Each call
asks a list of eight int tokens and gets a single Python int.
Before calling, commit n the zero-based order, forecast the
integer or probabilities, and before the lowercase SHA256 of
compact sorted-key JSON [x,y,word]. solve(x,y) takes the public
lists of orders and scalar responses through 16 or 32, returning
(spec,work) with JSON-compatible counts and commitments.

Test random, fixed coverage, direct comparisons and feedback
before training. Include strong fixed construction, matched
random generation, no growth, strict deterministic identity,
wider pooled optimization and separate independent competition
plus any feasible exact competitors. Examine a smaller exact
instance, conventional power, separability and the gap between
having and using a good proposal. Retire the primary comparison
at a demonstrated conventional ceiling. At most two substantive
revisions. If room survives, learn which relationships to
construct by propagation of evidence from tickets and paid
counterfactual validation on smaller networks. Learn from
observed totals only. Compare the same computation with
feedback removed or shuffled. Test a sender fragment against
deletion, restoration and plausible misleading memberships,
with and without validation and adjustment for uncertainty.
