# Veto after exact completion

Frozen code 536e6cc. This is the predeclared subset of eighteen previous
practice computations, the final diagnostic on this source. All scores
use 128 new input tuples per program. Ninety selected programs were
executed in clean processes and all 11,520 readings matched direct
evaluation. Run python -B summarize.py with prep.jsonl restored from
sample00.txt and inv.jsonl as archived.

| Method | Exact readings /2304 | Perfect /18 | CPU s |
|---|---:|---:|---:|
| Earlier partial retention, same subset |1208|2|1.31|
| Inverse on fixed grammar only |1612|9|6.54|
| Inverse with continued agenda |1676|9|14.46|
| Fresh 16 with wider agenda |1678|9|9.95|
| Fresh 32 with wider agenda |1764|10|12.93|
| Untrained absolute-error agenda at 16 |1622|9|10.00|

The earlier experiment's partial-program priority was a limited positive
result. The large improvement here is explained by the engineered inverse
solver. That solver considers 13,916 possible children of up to two
operations. Its fixed part is a complete search for a root with two such
children. Every three-operation tree is covered, including unbalanced
ones. The exact inverse rule passed all 458,752 primitive assignments,
the complete term matrix passed 13,916 direct comparisons, and masked
sibling searches matched 1,266,356 direct membership decisions.

Thirteen cases admitted an interpolating candidate in live search.
All thirteen selected exactly the same graph as the shallow solver.
The learned agenda made a difference only when no completion existed in
the examined candidates and the solver resorted to an approximate answer.
A fixed-procedure projection fallback is weak. Preserve the much stronger
pooled rival, which beat live at both sizes. No all-in work comparison.
Fourteen of eighteen live and fresh-16 selections were the same.

Do not enlarge this practice comparison or spend an independent panel.
What is missing is conditional composition. A child useful under one
specific outer operation can be useless as a standalone estimate. Pass
the full permitted set at each input down through successive unknown
contexts, and teach search which contexts have a plausible completion.
Test actual routing of the selected unfinished computations before
crediting learned program generation. Keep the fixed inverse competitor.
No promotion or changes to the original G2 criteria.
