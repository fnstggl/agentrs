# D09 • paired proposal learning after the ceiling

Retire the heat calibration pilot for superiority. No amount of training
can outperform a solver that already recovered every tested graph.
It remains useful as a practice substrate. At 16 the greedy procedure
overlooked improvements that only appeared in pairs. On 79 of 96
changed-case paths at least one combination improved later measurement
error despite both alternatives alone failing to improve it. The
learned question here is narrower. Can the procedure learn to propose
useful joint edits without executing the combinations first? Keep the
strong conventional solutions, full enumeration and all later outcomes
separate from this proposal comparison.

## One reusable algorithm

Each episode observes eight independent reset tapes from an anonymous
instrument. It starts from the known program, taking zero, one or two
steepest single steps, as specified by the independent draw index modulo
three. It then evaluates every incoming single substitution and keeps
four alternatives per destination, indexed by paid meter loss. Force
no change if the starting graph already fits, for the initialization
steps only. The chooser can always retain the candidate it started from.

The [shared editor](../lab/pair_credit.py) sees the single-effect errors,
covariances with the residual over the independent tapes at each time,
topology and local activation summaries, never the proposed joint
outcome. Accumulate the time evidence in a 64-dimensional GRU, attend
across 32 alternatives and update twice with shared weights. Predict
each individual gain and a symmetric interaction beyond the sum of gains.
The interaction sees the sum and product of two latent vectors, local
connectivity and the cost of adding the two predicted *effects*.
There are 448 legal cross-destination pairs. No joint program is run
to produce these inputs.

On training clones only, resolve the base, each single and each pair
across the same 16 subsequent paid tapes. Utility is negative mean
squared prediction error divided by at least one and otherwise the
base mean squared error on those tapes. The interaction target is
U(AB)−U(A)−U(B)+U(base). Train single, interaction and total predictions
with smooth L1 and a listwise term on total gain. Matched shuffled
training rotates returns by one example in each minibatch. Score
the realized choice, the conditional prediction and its additive
ablation. A positive interaction target alone earns no credit.

## Before learning

For four independent histories use 100 then 1,000 practice episodes,
two to five altered receiving zones, zero or one delayed link and
equal probabilities of both instrument conditions. No topology or
future utility as an input. Use fixed random episode streams, batch 20,
AdamW at 0.002, gradient norm 1 and ten epochs at each checkpoint,
refitting from the same initial weights on each cumulative prefix.
Measure actual generation and optimization separately. Include
untrained, shuffled and analytical rankings. Run a restart parity
test, hash the state at each checkpoint and store raw branch and
optimization data locally. Evaluate on untouched larger topologies
with all eight zones altered, including the withheld three-link
delay composition, and 16 new paid measurements for calibration of
the predicted gains. Do not claim a locked promotion from a diagnostic
or count tapes as independent environments. Retain a 10,000-episode
checkpoint for scale diagnosis if the smaller comparison warrants it.

The new ranking must select actual edits and the search must compile
them. Compare fresh endpoint utility on independent commands, analytical
superposition, exhaustive paid-pair scoring and the best conventional
solutions separately. Only further work on an unsaturated problem can
support a superiority claim. This training does not change the old
pilot, relax either meter condition or advance D09.
