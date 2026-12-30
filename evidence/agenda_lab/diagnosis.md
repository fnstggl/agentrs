# Missing intermediate computations

Run 6dda2d2. Practice only. The archive sample00.txt decodes via base64
then gzip to prep.jsonl. Run python -B count.py prep.jsonl. The model
trained for 15.56 CPU seconds using 512,000 generated scalar observations
including counterfactual supervision, plus 32,000 validation observations.
It predicts intervention effects with correlation .294 and MSE .0648
versus .0707 for the constant training mean. CPU totals below exclude
the validation observer. They do include generating proposals and scoring.

| Procedure | Correct /9216 | Perfect /72 | Intermediate retained /264 | CPU s |
|---|---:|---:|---:|---:|
| Random | 4317 | 5 | 4 | .74 |
| Lowest absolute error | 4318 | 8 | 23 | .63 |
| Best exact training agreement | 4367 | 10 | 27 | .70 |
| Learned | 4851 | 14 | 33 | 1.85 |
| Learned continued at 8, 12, 16 | 5097 | 15 | 34 | 5.18 |
| Wider fresh 16 | 5076 | 16 | 46 | 3.52 |
| Wider fresh 32 | 5529 | 18 | 49 | 4.36 |

The common-width first four procedures attempted 8,275,968 element
operations each. Retention is measured by matching the hidden subexpression
on 160 rows including the 128 held rows. This comparison runs outside
the search. It cannot establish equality for every input. Trivial and
reducible targets count. Perfect terminal accuracy and generation of a
functionally matching terminal agree in count for every arm. On programs
with six operations only 1/24 is perfect for learned, continued or wider
restart. A new output ranking cannot select an absent program.

A learned priority helps retain some useful subexpressions, but it also
costs more time and sees only local evidence. In particular a missing
sibling can be far from the desired terminal output. Before a prospective
study add exact inverse completion under a partial parent. For a given
left child and operator, seek all possible right-child values consistent
with each observation, including entire intervals at saturating boundaries.
Keep every compatible syntax available as evidence arrives. Compare with
an efficient information-equivalent index rebuilt from all measurements.
No G2 credit.
