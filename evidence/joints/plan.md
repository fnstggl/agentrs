# Assembly checks with noisy terminal feedback

D09 development only. [Negotiation](../resolver/decision.md) gave a
recipient no way to question its donor and gave its frozen head no
way to use later evidence. Now a recipient can spend its own tests
to look for a counterexample before using a learned relation. Later
purchases can calibrate two probabilities in a fixed representation.
The application is finding conflicts in a small assembly specification.
This is a local simulator. No hardware, physical safety or production
claim. The earlier [freight](../freight/plan.md) experiment used
monotone link availability at fixed locations. Here a purchased design
defines a new network, which may contain cycles. The location and
role of each joint are inputs. No catalog of whole designs.

## Public port and split

Four mounts 0 through 3. Each mount accepts either of two positions.
Every reset starts with no constraints. A word has zero through six
tokens. A clamp 2i+b requests position b at mount i. A joint
8+16k+4i+j goes from i to j, i different from j, with a catalog
number k in 0..4. Repetition, arbitrary order, disjoint components
and contradictions are legal. The terminal reply is one noisy bit.
Count one reset, one action per token, one terminal request and the
number of field settings, two per clamp and three per joint. Allow
32 purchases. Start with [] and [0,1]. Both openers have the same
clean outcomes across all installations. Every later choice may
use only public evidence and prior information. Charge every repeat.
Recipient budget eight including the same openers.

A design fits if there exists ONE simultaneous setting of the four
mounts satisfying all installed constraints. Hidden operating modes
are fixed for an installation. All catalog entries sampled independently
with replacement. Bit index 2x+y refers to positions x at i and y at j.
Retain all draws, including duplicate parts.

* Plain ignores the joints. Reverse changes only the output coding.
* Rewire ignores joints and routes the position-one clamp at i to
  1+(i modulo 3) for i greater than zero. Mount zero stays fixed.
* Mesh requires x XOR y to equal a fair bit per catalog entry.
* Stop forbids one uniformly drawn pair (x,y) per catalog entry.

For each group draw a false-alarm probability f and miss probability
m independently and uniformly from {0.05,0.15,0.25}. The probability
of a one is f for infeasible and 1−m for feasible. Complement these
probabilities when the display flips. Plain is positive and Reverse
flipped. All remaining cases share a fair flip in that group. Use a
common independent uniform draw by purchase index across the five
cases and all buyers. A bit is one if that draw is strictly below
the displayed probability. Perfectly correlated measurement tapes
for paired trials do not constitute independent replications.

Pilot groups g=340200..340207. Use Python Random(g), drawing in
order five getrandbits(1), five randrange(4), two choices from
(1,3,5) in twentieths, then getrandbits(1) for the flip. Use
Random(g+100000) for the 32 consecutive random() values. The learner
never receives g, the law, rates, assignments, flips, simulator,
judge programs, raw uniforms or opening labels other than replies.
Expose design priors to all competitors. Practice, if warranted,
will use single joints on two mounts without multi-link compositions.
New recipient groups g=341200..341207 use independent identities
and parts. Cycle each error one step through the three levels from
its paired pilot donor and reverse display relative to the donor.
No recipient enters practice or selection. No sealed data.

## Scoring and cost

Use the existing D01 VM, bounded by 256 operations, 32 delayed integer
cells and 65,536 charged entries. One terminal bit z. The start
retains only consistency of the clamps. A legal extension can keep
track of possible joint settings, synthesizing Boolean predicates of
the two local positions. Per-part tables of which local pairs are
allowed are permitted. No word tables, solver invocation, posterior
or routed ensemble at deployment. Freeze canonical serialized graph
bytes at 16. Independently fit the same restricted head at 16 and
at 32 from zero. Given just z and each measured bit, integrate the
two rates and the display flip under the 18 equally weighted options
above. Predict the resulting posterior mean displayed probability
conditional on z. No access to word, time or task label in this head.
Also run separate competitive cold reconstructions at 32.

Primary Q is one minus mean squared error against the true displayed
probability for 256 held-out designs per case. Use Random(g+200000).
For each of the first 128 designs choose a length uniformly in 3..6,
the next 128 in 7..10. Choose the number of clamps uniformly in
0..2, their locations by sample(range(4), count), and bits in order
by getrandbits(1). For remaining tokens draw k=randrange(5), then
i,j=sample(range(4),2) in that order. Shuffle the full word in place.
Reject duplicate exact words and redraw the whole design. Exclude
overlap with paid probes by using a separate common goal pool for
every buyer, dropping the union of all pilot purchases in that
group and drawing replacements at the original indexes in order from
the same continuing stream and length stratum, without repeats. Future
buyers must report any new overlaps and separately rescore the whole
comparison on a fresh common set with the same exclusion procedure. Preserve the
initial pool and the exclusion count. Never use goal scores in search.
Two real changed laws. Duplicate goals are not statistical units.
Show the long subset separately, the calibration error of a true
structure with the same head, and an opposite-answer sentinel.
Useful gain versus no growth set at .01 Q, the cost in mean squared
error of a ten-point probability error throughout. Target Q .97.
No promotion trial or downstream cost claim. Report paired simultaneous
bounds over eight groups. The screen can reject a mechanism, never
establish a general win.

Allow 10 single-thread CPU seconds, 512 MiB per installation per buyer
and separately per fitting method at each budget excluding common
setup, judge and verification, all metered separately. Include failed
work. Overruns count as failures at quality zero. Limit each buyer to
256 actions at 32. Give the pooled solver every ordered observation and
the entire prior. No restrictions on legal designs beyond the public
port. Freeze static, blind, variable coverage and information-seeking
policies and strong domain competition before outcomes. Reconstruct
the strongest procedure independently and check fresh refits before
drawing conclusions. Keep application, split, clocks and competitors
fixed across interventions. A change to a paid record invalidates
all dependent readings. Retire after two substantive revisions without
a change in the decision.
