# Which handle captures a drag?

D09 local development. In the [mount study](../gimbal/decision.md)
a well-designed early interaction could isolate each hidden
command. The beam had no remaining structural mistakes before
the freeze. On an interface with snapping, multiple invisible
handles can produce the same highlight. A change in position
can move the winning handle without changing the observed bit.
Can learning from the relative value of competing boundaries
on other drags help construct the right geometric comparisons
and memory updates? Separate paired training from predicting
absolute value. Check conventional methods first.

## Public port

A 16 by 16 surface has integer positions q=x+16y, with x,y
in 0..15. Each order resets the cursor, submits four pointer
samples and requests a batch of four highlight bits. Arbitrary
positions, jumps and repeats are legal. No mid-order replies.
One reset, two coordinate tokens and a commit per sample and
one report cost 14 primitive moves. First buy four zeros and
then [1,16,17,0] to check the home indicator. These two orders
cannot separate the changes. Stop after 32, freeze after 16.
Buyers and solvers get only the price, public distribution,
their ordered commands, replies and independent randomness.
No device label, hidden color, location, noise tape or goal.

* Default highlights x>=8. Invert reverses this visible bit.
* Shift highlights x>=b with b drawn from 4..12 except 8.
* Nearest compares squared Euclidean distances to eight
  handles and reports the color of the closest.
* Capture subtracts 16 from the squared distance of the
  **previous winning handle** before comparing. The initial
  winner at reset is the origin. Save the new winner after
  each comparison, even if the bit did not change.

Use smaller position q first to break distance ties.
In both changed classes home at q=0 has color zero.
Seven other handles share four ones and three zeros.
The last three classes share a fair output reversal.
After any reversal flip each individual reading with
probability .05. Noise never changes focus.

## Split and decisions

For g=1215200..1215207 use numpy.random.default_rng(g).
Draw b by choice from [4,5,6,7,9,10,11,12] then the reversal
by integers(2). Place handles by successive uniform
integers(256) proposals. Reject squared distance below 16
from the origin or below 9 from any previously accepted
nonhome handle. In acceptance order assign a permutation
of [0,0,0,1,1,1,1]. Then sort by q. Pair each group across
classes and schedules. Use default_rng([45370,g]).random(
(32,4)) < .05 in purchase order. Replaying uses no new draws.
Reserve g+1000 and g+2000 for reuse and delayed observation.

Draw independent goals with default_rng([45371,g]).
First integers(256,size=(128,12)) for jumps. Then draw
integers(16,size=(128,2)) starts and integers(-3,4,
size=(128,11,2)) increments. Apply each increment to the
last position, clipping both components to 0..15 at each
step. Both lengths are 12. Score per-tick accuracy against
the noiseless displayed bit, weighting all 3,072 ticks
equally. Report both path types separately. Goal .90.
The minimum useful gain over no growth is 1/24, one saved
highlight error every two full paths. Safety loss limit
.02. Use all devices, including ambiguous and unchanged
ones. Eight paired groups, simultaneous two-sided .05
over up to 50,000 contrasts. Development only.

Export one canonical D01 binary feature before seeing
any goals. The restricted head is one bit of polarity,
set by majority agreement on paid replies, ties keeping
the feature. Refit it from zero on 16 and on 32 with
identical frozen bytes. Also release fresh constructions
on all 32. Charge five CPU seconds per acquisition and
five per full fitted release including lowering and
calibration. Limit resident size to 512 MiB, one thread,
a miss scores zero. No map from paths or complete
positions to stored task answers. Arithmetic tables
for coordinate extraction, squares and sign comparisons
are public operations. Encode comparisons, routing and
delayed state as executable instructions. Supplied
constructions receive engineering credit only.

## Development checks

Use specs [threshold,credit,handles]. A threshold from
1..15 uses zero credit and an empty list. Otherwise
threshold is zero. Handles are sorted [q,color] pairs
starting at [0,0], at most eight. Integer credit 0..16.
A buyer(ask) returns x,y,events in a dictionary with
a forecast for each order before the response. A fresh
solve(x,y) returns (spec,work) in JSON. No source access
beyond the public port. Keep the conditional class prior
available to all rivals. Start with fixed, space-filling,
local and adaptive designs. Keep ordinary geometric
search, library, random grammar, changed restart schedule
and independent rivals. Include an exact small-instance
check and the privileged full reference as diagnostics.

If practical room survives the strongest solver, train
on smaller layouts of two to six handles with credits
0,4 or 9 and separate validation. Hold out the eight
handle composition and 16-unit recapture. Compare a
decision learned on direct paired outcomes to predicting
absolute future utility on the same alternatives, shuffled
experience and nonlearned choices. Goals for learning
must be newly paid interactions on those practice
installations. Never feed hidden layouts to learning.
At most two substantive revisions. Retire for superiority
on a demonstrated conventional ceiling.
