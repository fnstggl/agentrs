# Can four short checks validate an inferred alarm rule?

D09 development. A [recipient](../joints/decision.md) previously inferred
the entire useful donor message by checking it. Study a local simulation of
replacing a remote event logger. We can afford short commissioning runs
before deploying a predictor on longer recordings. We care which channels
change together, and whether a quiet frame advances the logger's reference.
An unordered set of dependencies can be shared by devices that use different
write rules. No physical safety, hardware or production inference.

## Public protocol

Sixteen binary channels in public slot order. Bit 0 has weight 1. Submit
eight arbitrary 16-bit frames from reset. Receive eight displayed bits
together at the end. Count a reset, two byte tokens and one clock per
frame, and a terminal request, hence 26 actions, 128 field values and
eight replies per trace. No partial replies. The first two traces are
eight zeros and [65535,0] repeated four times. Then 14 discretionary
traces to freeze, 16 more for recalibration or separate cold builds.
Charge every repeat. The starting program signals a simultaneous change
of slots 0 and 1 relative to the last frame, including reset at zero.

For a given logger the comparison begins with a zero reference. A true
event occurs when the set of changed channels relative to that reference
contains both ends of at least one installed pair. The reference then
updates according to the installed policy. Noise never changes memory.
These five equally weighted cases have the same clean opening replies.

* Plain keeps the starting rule. Reverse flips only its display.
* Rewire uses any one of the other 119 pairs and updates every frame.
* Adjacent uses 16 distinct pairs and updates every frame.
* Posted uses the same 16 pairs and updates only on a true event.

Each case has independent per-frame observation errors. Choose two
probabilities f and m once from 2%, 5% and 10% with replacement. Before
possible complementation the probability of a displayed one is f at
rest and 1−m on a true event. Complement these probabilities for a
flipped display. Use a fair flip for the last three cases. Within group
share rates, that flip, and every uniform by purchase and frame across
all buyers and cases. The reply is one if the uniform is strictly below
the resulting probability. Learners get public priors, actions, prices and
paid replies. Exclude case labels, seed, source, tape, goals and hidden
parameters from the solver.

## Split, target and scoring

Use Python Random(g) for g=360500..360507. Enumerate pairs as masks
in itertools.combinations(range(16),2) order. Take sample(pairs,16),
choice(pairs[1:]) for Rewire, choice((2,5,10)) twice and getrandbits(1).
Use Random(g+100000) for consecutive random() measurements in purchase
order. Hold back g=361500..361507 for paired recipients. Change channel
identities, nuisance rates, display and starting reference. Transfer only
the pair fragment on public binding slots. Never transfer the donor
write policy, calibration, state, tapes or searches. Four discretionary
traces after opening. Compare matched evidence with and without a donor,
independent wrong and near misses, removal and restoration. Compare
also to the strongest acquisition without the donor. No test exposure
during practice. Practice, if warranted, uses fewer channels and shorter
interaction sets. No sealed data or other domains.

For each g use Random(g+200000) to generate 128 new goals of 24 frames
each. For each frame draw k=randint(2,5) then sample(range(16),k).
Set those bits in a mask. In the first 64 goals toggle the selected
channels relative to the previous frame starting at zero. In the
last 64 present the mask itself. Score every frame with equal weight,
report both halves. These longer recordings cannot be purchased. Q is
one minus mean squared error against the true displayed probabilities.
Report effects in percentage points. A .01 gain over no growth offsets
a ten percentage point probability error throughout. Target .97.
Report the true graph plus fresh calibration and an inverted-probability
sentinel. Independent groups number eight, structural forms two. Use
simultaneous two-sided 95% bounded paired intervals over groups.
This is a development rejection screen with limited precision.

## Resource and comparison lock

One ordinary D01 program with at most 256 nodes, 32 delayed cells
and 65,536 charged entries. Each frame enters high byte then low byte
plus 256. Only the low step output is visible. No whole-frame or
history answer tables, solution IDs, callbacks or deployment ensembles.
The sole output z is binary. Fit from scratch on the measured (z,y)
pairs using posterior mean displayed probabilities under the 18 equally
weighted rate and flip options. The head has no slot, clock, frame or
source features. Freeze complete program bytes at 16 and independently
refit at 16 and 32. Retain fresh cold rebuild competition at 32. Charge
10 single-thread CPU seconds per buyer across 32, 5 per fit including
compilation, 512 MiB per process. Cold starts, training, judge, refit,
verification and setup measured separately. Overruns score zero. No
computation claim from hidden costs.

First screen with blind random walks, systematic coverage, a fixed
mixed design and a feedback buyer. Compare exact single-pair search
and strong independent conventional induction including pooled cold
reconstruction. Keep stronger late arrivals. Test a reduced exhaustive
problem and analyze ambiguity before training. No superiority test
on a saturated or non-identifiable source alone. Follow the same
distribution, meter and rivals through at most two substantive revisions.
Guard all unchanged and relabel cases and misleading transfers separately
at .02. No confirmation or stage advancement on these groups.
