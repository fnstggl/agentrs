# Identifying the production network by tick counts

The public grammar allows exact recovery by the fourteenth lot, including the two calibration lots. The [instrument](instrument.py) uses only purchased outputs and public service settings. It receives no group, law, order, obstruction list or internal timestamps. This construction gives a conventional ceiling for [the task](plan.md). It makes no claim of a minimum number of purchases.

## Recover each station's distance from the exit

Measure absolute departures after calibration. In a three-job burst all jobs arrive together. The first two each take six ticks at the same named station j and zero elsewhere. The third takes one tick everywhere. Put two bursts in a lot, starting at times zero and 72. The first burst finishes by tick 24. Six lots suffice to use each named station exactly once.

The first two departures relative to the burst start are 6 and 12. The third is 12 + d, where d counts stations from j through the exit, including j. Here is why the rule holds even with consecutive obstructed handoffs.

On a line, write D(r,s) for the release time of worker s on job r. Service starts when the upstream release and this worker's previous release have both occurred. After service, a blocked worker waits until D(r−1,s+1). Absent releases are at the burst origin. This is precisely the time at which the next worker can take the completed job. No further lookahead is needed, since the previous release already includes any downstream blocking.

Number line positions from zero and let j occupy position h. The first job releases all preceding workers at zero and all others at six. On job two, preceding workers still release at zero except possibly h−1, which releases by six. This remains true along a run of blocked handoffs because the relevant downstream release is from job **one**. The second job consequently releases worker h and every successor at 12.

When h is positive, the third job starts at h−1 by max(h−1,6), even if the preceding handoff waits for the release at h−1. Thus it finishes service there by max(h,7) ≤ 11. A blocked final approach can hold it at h−1 until tick 12. Worker h starts it at exactly 12, also true for h = 0. All successors are available by then. This proves d = 12−h on both sorts of line.

At a fork, a tested station in an arm at position h has the same bottleneck at 12. The other arm finishes the third job by tick four, and the last four workers have finished the second by tick 12. The result is d = 8−h. A tested station at position h in the final chain is reached by the third job by tick 4+h ≤ 7 before waiting, giving d = 4−h. Either arm has the same argument. The observed distances therefore distinguish a line with 1 through 12 once each from a fork with 1 through 4 once and 5 through 8 twice.

## Resolve the remaining ambiguity

**Fork.** After eight lots the final chain is known. At each arm depth the two station names are known as an unordered pair. For arm naming, place the smaller station of the entry pair in the first arm and use it as anchor. For each other depth test its smaller station and the anchor on the same isolated job, giving both six ticks and all other stations zero. Space these three jobs by 72 ticks each. The departure delay is 12 if both lie in one arm, six if they lie in opposite arms. This fixes every depth pairing in the ninth lot. Before testing there are 16 ordered assignments in eight equivalence classes. The tests distinguish every class. Swapping both complete arms preserves all possible observations because their states are independent and their finishing times enter only through the maximum.

**Line.** For each handoff after position h start another simultaneous burst. The first job takes six ticks only at h+1, the second is all zero and the third takes six only at h. The first two depart at six. On job one the release at h is zero, and at h+1 it is six. Hence D(2,h) is six if h is blocked, zero otherwise. Earlier workers release job two at zero even with consecutive blocks. The third job reaches h by D(2,h) and starts there at exactly that time. Every successor releases job two by six. Thus the last departure is 12 for an obstruction and six for space. Two such bursts fit in a lot, so six lots test the eleven handoffs.

After b boundary tests with t positive results, there are binom(11−b,4−t) block candidates plus one free-buffer candidate if t is zero. Every such candidate explains all these probes. Distinct obstruction sets are behaviorally distinct by the corresponding boundary test. Installed and rerouted identity orders share one syntax when the order coincides.

## Accounting and validation

Unused jobs in the last diagnostic lot and every later lot through 32 draw all 13 entries by repeated randrange(7) from Python Random(9148740 + n), where n is the previous lot count. These purchases remain charged. Each prefix of 16 or 32 includes 6n replies and 78n input integers. The fit checks all purchased departures and both orientation costs but returns the uncalibrated specification separately. The nonzero calibration replies uniquely fix orientation. The exact counts apply to prefixes of this design starting at eight lots. The returned representative is a consistent completion even on an ambiguous prefix.

The [tests](test_instrument.py) use a separate recurrence based on start times. They cover every four-obstruction set, all sixteen depth assignments on a synthetic fork, both signs, frozen and fresh recovery and independent longer lots. A second check exercises the public event simulator on 430 separate synthetic devices. Run from the evidence directory with `python -B -m unittest departure.test_instrument`.
