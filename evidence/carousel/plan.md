# Which motion would have been different after a collision?

D09 development. Keep the [joint inference question](../assortment/decision.md).
When a shared observation is wrong, can experience propose
a useful pair of changes that no sum of individual residual
messages can distinguish? In the aggregate choice experiment
the contribution of a voter was independent of the other
voters given a program. Here changing one mover can change
another mover's state on the next tick. The practical task is
to forecast local congestion on a simulated sorting carousel
from a movable occupancy counter. No physical equipment.

## Public experiment

There are 13 sites numbered clockwise from 0. Reset six movers
to sites 0, 2, 4, 6, 8 and 10, with all holds clear. Each of
five successive ticks broadcasts one of eight commands. Command
0 always means no displacement. Each other command has a
persistent response for each mover in −1, 0, +1 sites clockwise
modulo 13. The same response applies wherever it is now.
A held mover proposes to remain at its present site regardless
of the command. Proposals are simultaneous. Coinciding sites are
allowed. There is no interaction between movers merely passing
each other. There are five cases.

* Keep. Every mover uses the listed responses
  [0,1,−1,1,−1,1,−1,0]. All proposals take effect and there
  are no holds. Display offset zero.
* Code. Same with offset one.
* Direct. Each mover has its own command responses. Every
  proposal takes effect, with no holds.
* Yield. When two or more proposals refer to the same site,
  every mover proposing that site stays at its **old** site.
  All other proposals take effect. No second collision pass.
  No holds.
* Dwell. Every proposal takes effect. Each mover proposing
  a site with at least two proposals will be held on the next
  tick if it was free on this one. A held mover becomes free
  after one tick even if the coincidence persists.

Only at the end choose the clockwise start site p from 0..12.
Return the number of movers in the four sites p through p+3
with wraparound, plus a persistent offset modulo 7. Read one
number only. Pay one reset, five broadcast actions, one site
setting and one reading per order. The first two orders use
all zeros with p=0 then p=9. All other orders are free choices.
A string of zeros before an experiment permits shorter effective
histories. All arms have the response grammar, mechanics, sensor,
prices and prior. No hidden positions, flags, rules, identities,
offsets or answers in the public feedback. This is a public
physical prior. Selecting one of the listed laws alone earns
no invention credit.

## Development split and deployment

For each g in 1046400..1046407 call default_rng(g), then
integers(-1,2,size=(6,7)) for commands 1..7 and integers(7)
for the offset. Direct, Yield and Dwell share these parameters
and opening evidence. Preserve every draw including dormant
interactions and ambiguity. Use g+1000 and g+2000 separately
for reuse and delayed observations. No previous practice
weights. For the 256 unseen longer jobs use default_rng([531274,g]).
In order for lengths 8 then 11 draw integers(8,size=(128,length)),
then integers(13,size=128) for the sensor. Use identical goals
within group. Score the displayed reading by exact accuracy
over all 256. Also keep both lengths separately. One more
correct load decision in 20 jobs is the minimum useful gain
over no growth. Target 1. Control harm limit .02. Keep the
50,000-comparison simultaneous allocation, eight independent
groups and paired practice histories. No confirmation here.

Use the D01 interpreter and its existing resource limits.
Encode each command as itself and combine the final command
with 8p by addition. The sensor address can affect output
only. At 16 freeze one graph and refit only a display offset
on all 16 and then all 32 orders. Maximize exact agreement
and take the lowest offset on ties. Include independently
rebuilt fresh 32 programs, all competitors and identity
reconstruction. Five CPU seconds per acquisition and five
per fit including calibration, one thread, 512 MiB, charge
a miss as zero. Include search, initialization and failures.

First construct a collision, a distinguishing experiment and
a resource-bounded reference. Try to falsify headroom by
conventional inverse search and informative sensing. Compare
fixed, random, position-focused and adaptive investigations.
If there is useful headroom, train a shared proposer on public
consequences of joint edits on smaller motions. Compare the
same search with marginal, interaction and no learned credit.
Separate the supplied mechanics from the executable bindings
acquired through feedback. Stop at a demonstrated ceiling or
after two substantive revisions. Preserve failed predictions.
