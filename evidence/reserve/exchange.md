# Joint changes to the assignment

First substantive repair of the [guided search](proposals.md).
The real candidate lists at 16 did not include one exact structural
behavior. Even perfect selection using all held answers in hindsight
would leave the adaptive Rival case below .94 on each changed law.
Earlier [cold search diagnostics](review/bench_search.md) found that
43 of 49 incomplete fits admitted no immediate improvement by one
edge reassignment or label swap. Can proposals tied across many jobs
traverse the barrier? Keep the same six schedules, actions, weights,
caps, rival set, grader and both output budgets. No new purchases.

For two benches a,b, group the jobs joining either to a third bench c.
For each such c there may be one or two jobs. Swapping which endpoint
they use, together if both exist, is legal. No pair is copied. A subset
of these groups may switch in a single proposal. Flipping every group
is just a global renaming. Hold the first group fixed and consider
all settings of the remaining bits. At most 128 possibilities per
pair including the original. This is a supplied larger neighborhood.

Start from the saved [first projection bank](proposals.md) at each
allowed prefix. Charge the original complete fit again to each
competitor along with the new work. Keep the bank and direct fit on a
single-bench solution without changes. For an edge solution start at
each of its first six points in deficit order. Use three independently
shuffled passes of all 45 bench pairs, with temperatures .65, .30,
.09 in that order. Evaluate all alternatives by the original
contraction deficit. A sample can traverse a higher-cost alternative.
The other factor in the sampling weight is exp(.45 times the change
in the sum of learned sharing log odds). Save both the joint
proposal with best deficit and the sampled one for consideration.
Keep the original projection rule, retaining up to 72 candidates in
deficit then paid-error order. Compare

* Joint using the real bank and learned interaction,
* Neutral starting with exactly the same bank and disabling the new tilt,
* Ordinary starting with the flat bank and neither learned tilt,
* Scramble using scrambled feedback at both stages.

Measure the complete changes, number of proposals and behavior,
effect on previously positive deficits and fresh use at both caps.
Verify a truth-blind deterministic replay. A single frozen graph
through 32, separate reopened and cold fits and no hidden lookahead
remain mandatory. Failure to beat stronger cold fits continues
to block G2. Measure the complete repair on control cases too.
Direct use of the placement law is engineering. The possible
contribution of learning is the choice among joint rebindings.
