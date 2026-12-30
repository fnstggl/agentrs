# Test a merge against the edits that can follow it

G2 mechanism check only. The priority-routing pilot is
[retired](../lanes/decision.md). Conventional inversion saturates it.
No new campaign seeds or hidden pilot rows were used here. Keep the
independent solver. This small portable implementation has a narrower
scope than the general learning objective.

A learner can lose its correct future explanation **even if it compares
two programs on every possible input before merging them**. Two sorting
stages on the same pair suffice. The first stage may put smaller values
first or last. The second sorts them, so both compositions always agree.
Now delay just the second stage's decision. An all-zero previous wave
leaves the switch open. The previous invisible distinction becomes visible.

The closed-program test in distinguish.cjs independently implements the
two-wave threshold argument also given in [equivalence](../lanes/equivalence.md).
The additional test in extend.cjs decides what to discard **before editing**.
The interface permits switching each of the four terminal comparisons
to read its previous decision. Slots are sorted by smaller endpoint.

1. Preserve the closed behavior. For each slot with a nonempty trigger,
   preserve its output positions, the two pre-comparison threshold functions
   and the trigger on binary previous waves. Omit a dormant slot's detail.
2. Equal keys imply identical results after any subset of these edits.
   Each slot can change only its own disjoint outputs. On a prior wave
   the test fires exactly when a threshold separates the incoming values
   in the relevant order. On the current wave each input value is the sum
   of its seven threshold bits. Equal fields therefore give equal outputs
   including ties, for arbitrary combinations. No safety claim for edits
   that change input wiring after compression or introduce deeper delays.
3. After editing, deduplicate closed behaviors. Construct legal binary
   witnesses, record every rival's forecast and split on the smallest
   sum of squared reply group sizes. Refuse to claim identification outside
   this explicitly searched neighborhood.

The unit example starts from a supplied two-stage graph. Generate all single
endpoint transpositions within a stage. On eight identical-wave requests,
seven parents fit. Ordinary deduplication keeps two and loses the delayed
target. The edit-aware method keeps six, producing the same nine behaviors
as expanding all seven. After two additional calls ordinary search is
unanimous and wrong. Both alternatives are unanimous and right. On 24
additional code checks the retained set spans all 5778 per-fixture behaviors
seen under uncompressed expansion. The 510 versus 666 parents do not count
signature cost. No speed or statistical claim.

Run from this directory with a modern CommonJS runtime:

    node -e "console.log(JSON.stringify(require('./checks.cjs').run()))"

trial.txt is the V8 execution record. 18432 scalar comparisons check
the bit-parallel implementation. Of 1024 pairs, 786 had a separating
witness checked by a separate scalar simulator. The remaining keys agreed.
No language transfer, end-to-end D01 deployment, learned acquisition
or human comparison is implied. This identifies an invalid pruning rule.
It does not beat exhaustive search or by itself solve G2.
