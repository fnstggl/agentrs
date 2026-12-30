# Does the refitting rule itself impose a ceiling?

Even the best delayed bit selected after seeing all goals falls 28 hits
short of the fresh projection. Consider any deterministic early graph,
with no limit on states or computation, frozen after 16 paid rows.
The graph is a function of public histories with one terminal state
per word. Its only deployed head is a separate majority at each state,
falling back on global majority on uncovered states, with ties zero.
This is a bound on this particular diagnostic system and readout.

## Conditional upper bound

Fix the early transcript, later **words** and goal words, but integrate
over the possible later **replies** and goal replies. These word draws
depend on the paid words and private design randomness independent of
the hidden device. Under the practice simulation, a uniform prior on
named three-state transitions and independent decoder bits therefore
gives equal weight to each compatible complete pair conditional on
these inputs. The seeds are for reproduction. The learner cannot
condition on the device seed, index, source label or hidden data.

For one goal, its early output state fixes a subset S of the sixteen
later words that reach it and an integer c, the signed difference of
its earlier label counts. For later replies y the refitted answer is

    1[c + sum(i in S, 2 y_i - 1) > 0].

If uncovered, global majority is included by using all later words
and the global early difference. The same statement applies to each
fixed tape of a randomized early decision. Allow a different subset
and **any** integer threshold on each goal. This relaxation ignores
consistency across goals, the root and transitions, the early error,
how a learner might find the mapping and even whether the learner
can see future inputs. The classifier can depend on the future words
in the bound. It cannot depend on the unrevealed replies except
through the threshold. Thus the sum of the 64 independent best
scores is a valid upper bound on expected 32-refit accuracy.

Enumerate all 65,536 subsets. For each, group all compatible devices
by the positive count in the selected later positions. The optimal
threshold takes an upper tail of the grouped signed goal margins,
including empty and full tails. Compute exact integer masses. Also
compute the unrestricted posterior vote given the full later vector.

## Feasible lower bounds

Use all 32 existing test-pair iid3 transcripts with equal case weight.
No selection by result. Compare to actual fresh decision rules supplied
only the paid words and labels. First, the earliest complete compatible
program in base-three transition digit order and decoder order. Next,
select one compatible transition by maximizing conditional agreement
on 256 independent proxy inputs per later transcript, from the same
published tape rule. Every candidate is refit by majority. Break ties
by initial order. A third solver can average over all compatible tables
to predict new answers directly but is an unrestricted diagnostic.
Check exports and conditional counts against the earlier solvers.

Using three states is an explicit prior available to all. Applying
the same fixed solver elsewhere can have zero support. This is a
law-conditioned falsification test, advantageous to the upper bound.
The numbers are conditional expectations over devices given these
specific early data and word draws. They are neither a realized-score
bound nor a population confidence interval. A gap only against the
unrestricted vote is insufficient for an impossibility conclusion.
Keep the same procedure, even if the bound is inconclusive. Do not
apply this argument to richer heads or adaptive purchases that depend
on the new replies.
