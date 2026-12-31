# Which assignments are possible, and which ones can be skipped?

D09 development screen. The conventional [partial search](../changeover/active.md)
could expose one new job at a time. It solved all the first
active tasks. Here every observation concerns a joint threshold
on **all** fields of two records, regardless of which classes
have been seen. Study a different task in which a locally admissible
match can prevent a better future allocation. The proposed reusable
computation compares **two streams** and updates progress on several
overlapping prefixes of the first stream. It must survive a change
of catalog and a fresh numerical display fit. This concerns synthetic
scheduling, with no real orders, service decisions or external data.

## Input and response

A reset contains an ordered list of requests followed by an ordered
list of available time slots. Either list can have zero to six items.
Each item is a byte of eight binary attributes. Every pair of lists
in bounds is legal. Repetition costs another reading, one reset,
one action per byte and a terminal action. No state across resets.
Buy 32 observations, with the first two fixed to ([],[]) and
([0],[0]). Forecast the final numerical display, given both lists.
The two changed mechanisms always agree on these openings. Only
the noisy terminal reading is visible. Do not supply latent item
values, matching decisions, type, setup seed, noise or goal words.

Use one record score given by a dot product of eight integer
weights and the eight signed features, +1 for a set bit and −1
otherwise, low bit first. A slot can serve a request when the
slot score is **at least** the request score. Each request needs
one slot, each slot can be used once, and assignments respect
the order of both lists.

* **Aligned** and **Reverse** count compatible pairs at identical
  indices. Extra items are ignored. Both score bytes by their low
  bit only, weight 1 on each side. Reverse changes just the display
  sign. **Binding** moves the single selected bit on each side
  independently and uniformly to any position in 1..7.
* **Queue** serves the longest possible prefix of the request list.
  The head request blocks later ones until served. A slot can go
  unused. The first compatible slot can always be taken.
* **Flexible** may omit arbitrary requests as well as slots. Count
  the largest possible number of ordered assignments. Keeping only
  the front request can lose feasible later assignments.

For each pair of changes, the 16 weights of the two vectors are
independently uniform in −64..64. Share those weights between the
twins. There is no axis-by-axis supervision or sparse promise.
Both changes need a new order dependency, in addition to combining
many attributes. A useful calibration or copying a known dynamic
program alone gets no invention credit. Record which parts of
a future program writer are researcher supplied.

The meter for count c gives sign times (offset + scale times c),
plus independent zero-mean Gaussian noise, standard deviation .18.
The offset is uniform in [6,10], scale uniform in [2,3]. Use a
common fair sign except + for Aligned and − for Reverse. Same
offset, scale and noise vector for all laws in a group. In Python
Random(g), draw 16 inclusive integers in order, first requests,
then slots, then the two binding axes, then offset, scale and
1−2 getrandbits(1). Use Random(g+200000) for noise, gauss in order.
The site key and goal seed are confined to the evaluator.

## Deployment boundary

Start from the aligned first-bit counter. Freeze one D01 executable
after 16. At most eight request registers, eight progress registers
and eight additional bookkeeping registers, within D01 node and
table limits. A lookup may implement arithmetic, threshold or a
feature projection of one record. No table of pair outcomes or
answers to lists. No calls to matching software at deployment. A
single terminal integer count in 0..8. Fit two coefficients from
scratch by minimizing SSE plus .1 times squared distance of the
slope to 2.5 times the sign of the empty reading. Free intercept.
Use identical structural bytes on the 32-observation refit and
keep cold rebuilding on all 32 as a separate competitor.

Use every generator 197100..197107 for feasibility. Score each
of the five laws on all 128 clean new lists at 16, frozen 32 and
cold 32. With Random(g+800000), for each pair first draw the request
length uniformly 7..8 and slot length 7..12 then independent uniform
bytes for requests, then slots. Primary hit within .9 of the clean
total, including equality, less than half a unit at the smallest
scale. Keep absolute error, first tested cap attaining 104/128
and capped cost (32 when censored). Four additional correct orders
per 128 is the minimum useful gain over the initial computation.
Keep losers and failures. This is a development screen only.
Training can use only purchased responses on smaller problems,
with neither changed full composition exposed. No later transfer
recipient or separate confirmation groups used here.

## Feasibility and attribution

Before training, establish collisions, feasibility, true structure
under exact and noisy calibration, a reversed sentinel, controls
for stopping and joint information, and a strong equal-work
conventional attack on this inverse problem. Keep independent
challenges, fixed schedules, adaptive buying, posterior search,
full fixed control library, random and structured alternatives.
A conventional ceiling in either changed class at either cap vetoes
superiority. If the source remains useful, test if inducing a joint
predicate and a predecessor relation from residuals helps over
fitting the two components separately. Transfer keeps the rule
on public attribute axes and changes the local index map, all item
instances, rates and display coding.
