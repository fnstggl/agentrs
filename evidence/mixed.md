# Can two learned instructions work together in an unseen graph?

Development test on branch d54dabb. See reuse.md for environment and commands.
The experimenter supplies two separate blocks of practice, the two candidate
unit types, a basis and a tree grammar. Within a block each task is a
different hidden function of two or three inputs out of four. The learner
gets 32 noisy scalar responses per task. It receives no input roles, graph,
law identity, operation targets or per-node values. One block uses a smooth
law. The other uses a discontinuity in the first argument in six histories
and an oblique boundary in the other six. Practice never composes the
functions of different blocks. Coefficients vary by training history.

For each block, learn both a polynomial-phase unit and a conditional unit
that mixes two learned nonlinear branches with a learned affine decision
boundary. Anneal the sigmoid to sharpen the boundary. Score all retained
candidates by fitting each on the first 24 examples of four independent
selection tasks and predicting the other eight. Keep one instruction per
block. This gives each full bank 40 distinct practice/selection tasks
(1280 rows). The control repeats four tasks four times for block two,
and receives the same validation tasks. It sees 28 unique tasks (896 rows).
The repeated-task control has the same fitting schedule, random starts,
number of decisions and memory slots. Instructions are then frozen.

On 12 independent practice histories, score four fresh recipients per history
for each of three conditions:

* old uses the first instruction three times.
* switch uses the second instruction three times.
* compose requires a balanced tree mixing the two instructions. Either
  can be at the root. The lower left instruction differs from the root.
  The lower right matches it.

Each graph hides four ordered roles out of five. The investigator generates
20 x 2 binary graphs, 60 x 4 three-leaf graphs, and 120 x 8 graphs for
each of two four-leaf shapes. Total 2,200. One path through research_episode
and deploy handles all cases. The tree is directly executable. The output
slope and bias are refitted independently on the actual observations. No
test question or label enters the search. The graph grammar includes the
answer's shapes. Credit is for composing learned operations under hidden
wiring. This is exhaustive search within a designed grammar, not discovery
of a new primitive language or a learned search algorithm.

The first eight examples are free. At most 24 additional labels from 48
offers can be bought. The active rule measures disagreement, the passive
rule uses arrival order. The stopping rule uses fit and disagreement with
a four-purchase minimum. Its curve holds the last decision after stopping.
Metrics at 8,12,16,24,32 are MSE on 96 untouched queries. Independent
replay buys its own observations. same_rows forces replay to use the new
arm's purchases. Cross feeds another task's labels only during choice and
refits on actual data. Restore replays the actual labels. One_kind limits
a graph to one type of instruction, chain removes balanced graphs, and
plain omits conditional units. The kernel selects among 15 ridge and
kernel settings by leave-one-out on identical observations. This last
control lacks prior experience. Controls that see the active arm's rows
also benefit from its spending. ms records the episode only, excluding
scoring, and kernel includes all five fits. Use total CPU for program cost.

## Outcomes

At 32 examples, active MSE is .00756 on old, .04234 on switch and
.06347 on compose. On compose the paired loss penalties relative to
active are .22982 [.16684,.28758] when every node must use the same
instruction, .10160 [.06406,.13946] for chains only, .10595
[.05012,.16910] for locking the first graph, and .45585 [.38672,.51930]
for crossed replies. Restoration recovers the original curves. Intervals
are exploratory paired 95% bootstrap intervals across 12 training histories.

The same-row replay penalty is -.00564 [-.06230,.04631] on composition,
+.02475 [-.01601,.08195] on switch. More unique tasks have not reliably
improved acquisition. The active advantage over passive on compose also
includes zero. The stop arm uses 1042 labels in 48 composition problems
rather than 1536, and MSE increases by .000107 [.000048,.000171].
For an exploratory .05 threshold, 32 of 48 meet it at the final budget
with active, passive and stop, 31 with independent replay. The experiment
used 135.90 CPU seconds across all arms and 10.21 seconds for the initial
one-history pilot without the kernel, excluding imports and analysis.
Extra practice, unequal baselines and synthetic data prevent any inference
to human performance or general compute savings.
