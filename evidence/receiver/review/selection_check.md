# Independent eight-program replay

From the evidence root supply the four saved `buy` and `construct`
directories together with the five training runs, including their locks,
step ledgers and referenced snapshots. The replay uses the same
single-thread CPU PyTorch build. No native solver library is needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest receiver.review.test_selection_check
python -B -m receiver.review.selection_check receiver/.cache
```

The reader checks the source keys and snapshot hashes, decodes the
commissioning sign and each canonical action, and takes exactly the
specified 16 or 32 prefix. Identical prefixes must reproduce identical
results. With the independent practice reader's truth tables, linear
parameters and projection formulas, it replays three-clause inference,
the full 8,448-action reply and contrast forecast hashes, and the 225
scores after nearest-even quantization. Equal and fixed random scores
are regenerated. Route and zero-change evidence have separate branches.

Each of the 28 six-feature choices has 15 matchings and 64 orientations
of its six literals. The reader enumerates and sorts all 26,880 guards.
The approval search first vetoes incompatible direct answers and fork
answers determined by approval alone. For every surviving approval, the
remaining forks require a specific eligibility outcome on initial denial
with later approval. For Latch that outcome is D at denial. For Recheck
it is the conjunction of D at denial and at retry. Intersecting the
per-fork satisfying sets gives all legal eligibility choices for each
approval and mode. Equal constraint histories share the computation.
An additional pass reconstructs native split, merge, visit, insertion
and comparison counts. Those counts do not affect the selected programs.

For each mode and **every** surviving approval the reader retains the
nine highest-scoring legal eligibility guards in stable lexical order.
For a fixed mode and approval each later guard has nine predecessors
with greater score or an earlier tie position. Thus the first nine of
the union are exact in decreasing total score, then mode, approval and
eligibility order. The ninth diagnoses a tied cutoff. Each retained
program must reproduce every paid non-opening reply directly. The top
program is recompiled and its bytes, node count, cells and size checked
against the recorded graph. Tests include exhaustive Cartesian rankings
on small slates, extreme weights, ties, incompatible answers, unsigned
reversal and the blind control.

The [receipt](selection_check.json) records the number of ties between
positions 1 and 2 and between 8 and 9 across constructed decisions.
Bypasses return just the assigned control. Structural coverage is
reported after selection across both laws, 32 cases per buyer per
deadline. The syntax counts use exact reference identity. Two different
programs can have equal observable behavior. Ranking counters sum the
recorded procedure, including every repeated decision.

This check accepts the supplied paid transcripts and trained checkpoint
weights. Other checks cover practice and acquisitions. It reuses the
independent practice, preflight and grade readers and the production
D01 compiler. It does not call the production neural proposer, native
search or evaluator. It tests the graph committed at construction.
It does not establish execution during grading, authenticate timing
or isolation, or assess held-out scores.

All 6,400 recorded decisions on 320 acquisitions match. Of these,
3,840 follow commissioning and control logic and 2,560 involve ranking.
The latter retain 14,350 total candidates. Live has eight tied first
scores and three tied eighth/ninth scores. At 16 no structural reference
syntax appears among the retained candidates of any method. At 32 all
structural supports on the adaptive buyers fit within the slate, with
a maximum of five, four and two compatible programs on Seek, Toggle and
Entropy. Live selects the reference in 24, 25 and 25 of the 32 cases
respectively. Fixed still has at least 2,426 compatible programs at 32
and no retained reference syntax.
