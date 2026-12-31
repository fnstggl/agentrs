# Can an arbitration rule learned from sequences be reused?

D09 development only. On the [logger](../telemetry/plan.md) a cold
search recovered every active 32-trace structure. It also transferred
part of its solution to a replacement. Here a new proposer faces a
decision procedure where the identity of the next comparison depends
on previous results. Comparisons share latent orders. They need not
be transitive. Reusing one established ordering may break the
behavior of the whole arbiter.

A local simulator takes a short batch of resource allocation proposals
and reports whether each one displaced the previous choice. This tests
predicting and replacing legacy scheduling behavior. No real users,
priorities, data, external services or control of physical systems.
Practice, pilot, donor and receiver all run locally.

## Behavior and prices

Twenty-four proposal roles 1..24 and an idle option 0. Reset with
one item as leader L and previous proposal P. Submit eight more items
in order, with replacement. For c in this sequence, accept iff

    c differs from L AND
    (c beats L OR (appeals are allowed AND c beats P)).

If accepted, c becomes leader. Always set P to c after this decision.
Only after the entire trace return the eight noisy bits. The display
has no effect on true choices. At deployment predict the displayed
probability at each decision on longer streams.

One ranking assigns each role its own priority in 1..24 without ties.
Idle always has rank 0. A beats B if A has higher priority in a strict
majority of rankings. Ties on repeated proposals never beat. The two
proposed mechanisms use three independent uniformly distributed orders.

* Keep uses one public natural order, no appeals, direct display.
* Invert complements just the display.
* Route uses one unknown order, no appeals.
* Leader uses majority voting and no appeals.
* Appeal uses the same three orders as Leader and allows appeals.

Give all five equal weight. For the last three cases use the same
independent fair complement in each paired group. Use independent
uniform false alarm f and miss m levels chosen once from 3%, 8%, 15%.
The price of a displayed one is f on rejection and 1−m on admission,
complemented when the display is reversed. Report one for a uniform
draw strictly below that price. Share variates by purchase and step
across buyers and paired cases only. New independent draw on a repeat.

Every buyer starts with [0] repeated nine times, then [0] followed by
eight ones. These have identical true replies on every case. All
subsequent nine-token traces legal, even repeated idle. Each costs
one reset, nine symbols and one terminal read, 11 actions. Record nine
field choices and eight replies separately. Fourteen further choices
to freeze at 16, then 16 more to 32. An idle during a trace is a
proposal, never a free reset. All methods see the public protocol,
their ordered purchases and the same priors. Hide labels, g, random
tape, underlying preferences, true decisions, scoring and all future
data during induction.

## Split

Use Python Random(g) for g=375500..375507. Draw four consecutive
sample(range(1,25),24) lists, in each case append those priorities to
[0] in role order. First for Route, remaining three for both majority
forms. Draw choice((3,8,15)) twice then getrandbits(1). Retain all
draws. Use Random(g+100000) for 32 times eight consecutive random()
uniforms. Goals use Random(g+200000), 128 streams with 25 items each.
First 64 use repeated choice(range(1,25)). For each of the remaining
64 use sample(range(1,25),6) then 25 calls to choice on that list.
No goal stream can be bought. Reserve groups g=376500..376507 for
receivers, with new entity IDs and sensor parameters, reversed display,
switched appeal policy on changed cases and shared effective comparison
only. Six traces including openings. Keep unrelated E tasks untouched.

## Deployment and screen

Start with a single numeric comparison. Extend to learned priority
lists and voting or a second temporal argument. The three rankings,
comparison and acceptance syntax are supplied by the designer.
Different orderings or factorizations yielding the same tournament
and decisions are behaviorally equivalent. No table of pair outcomes
or lookup by history in deployment. One D01 program, ≤256 instructions,
≤32 delayed cells, ≤65,536 charged entries. Emit the binary admission at
steps 2..9 of a purchase and 2..25 of a goal. Fit the two-value head
from zero on the displayed outcomes at each cap by integrating over the
18 equiprobable sensor and flip choices with no other features.
Canonical bytes frozen at 16 for both grades. Also include cold 32
reconstructions with every row. Report Q = one minus mean squared
error against all 3,072 true probabilities, plus each goal half,
opposite-answer sentinel and privileged true structure. A .01 gain
over no growth corresponds to a ten point probability error throughout.
Target .97. Protect Keep, Invert and misleading transfers separately
within .02. No accuracy advantage can be inferred from equal replay.

Use single-thread CPU caps of 10 seconds per full buyer, 5 per fit
including compilation, 512 MiB peak. Overruns score zero. Separate
setup, refit, grading, diagnostics, acquisition, verification and prior
costs. Preserve failed searches. Use eight paired groups and simultaneous
two-sided Hoeffding bounds over at most 100,000 exploratory comparisons.
Retain all ties and stronger solvers. Pilot before practice. If warranted,
practice on smaller arbitration systems, never these 24-role cases.
Test learning to compose comparisons from predicted responses, using
only self-purchased answers. Preserve the distribution, strongest
competitors and cost cap across at most two substantive revisions.
No claim of confirmation or independent external approval.
