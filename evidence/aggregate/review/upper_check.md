# Independent one-term hindsight check

This is an assessment-side audit of [upper.json](../upper.json).
It uses the live graphs already chosen at 16 on integrated tapes.
Neither selected replacements nor assessment labels are returned to
any training or acquisition process.

From the evidence directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest aggregate.review.test_upper_check
python -B -m aggregate.review.upper_check aggregate/.cache | cmp - aggregate/review/upper_check.json
```

## Method

The reader regenerates the public mechanisms and goals, checks the
paid transcript commitments and each original graph, and packs its
16 predicate bits into integer cell addresses. Within a cell any
deterministic function of these bits gives one answer. Subtracting
the largest target multiplicity from the cell size counts exactly
the errors forced even if that function sees the outcomes in advance.
The sums are per instance. The 16 select graphs have 3,854 occupied
cells and 48 forced errors. The 16 store graphs have 3,413 occupied
cells and 370 forced errors. Each class has 4,096 targets. This
empirical bound gives no accuracy guarantee on other words.

For every eligible substitution the reader forms a fresh dense
17-by-17 system for the sixteen weights and a sum constraint.
It solves the full system without a shared inverse or a rank update.
The ridge center is a constant vector, so its linear contribution
can be absorbed in the multiplier. The reader uses the same
10-decimal stabilization and clipping, rounds half up, and applies
the reporting inversion last.

Each position has 2,652 candidates minus the 15 predicates retained
elsewhere. Thus a table has 42,192 valid substitution events.
Choosing the existing term at its own index repeats the original
graph once at each of sixteen positions. There are 42,177 distinct
ordered lists including the original once, before considering
functional aliases. The reader reconstructs all 64 complete score
matrix digests, including the invalid entries, the first winner in
row-major order, its serialized digest and all tie and improvement
counts. The merged file agrees byte for byte. The compact digest
omits the file's final newline.

The independent [panel reader](panel.md) supplies the input and
dictionary reconstruction. The [indicator reader](indicator_check.md)
supplies a separate D01 serializer, integer elimination and rational
readout. Every incumbent and all 95 maximizing substitutions were
verified against reloaded D01 bit vectors on paid and assessment
words. Exact rational weights reproduced the scores. Nonwinning
edits were checked by dense binary64 solves. No training or original
feature selection was repeated.

## Finite results

| Law | Cold head rows | Incumbent | Maximum | Better events | Maximizing events | Instances with tied maxima |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Select | 16 | 1,400 | 1,796 | 163,888 | 21 | 4 |
| Select | 32 | 1,497 | 1,933 | 223,202 | 20 | 4 |
| Store | 16 | 1,431 | 1,730 | 235,691 | 26 | 5 |
| Store | 32 | 1,463 | 1,804 | 254,829 | 28 | 7 |

Every maximum strictly improves its incumbent, so the repeated
unchanged choices do not affect these ties. Each row sums separate
per-instance maxima over 16 groups. The two budgets allow different
winning edits. The numbers bound this single-edit neighborhood with
this fixed calibration rule. An editor seeing only purchased evidence
cannot assume it knows which edit wins. Larger edits, different starting
graphs and learning effects are outside this check.
