# An induced operation transfers to new wiring. Pooled reconstruction ties.

[Study freeze](https://github.com/fnstggl/agentrs/commit/4e0d0d5a0a2e85f32a204b7f26e266c9b4653183) · [All results](report.json) · [Solver](../lab/cofactors.py) · [Independent scoring](audit.py)

G2 fails. Retire this proxy after two studies. Keep the same-memory staged solver. No later gate changes.

Eight paired wirings per row. Each of 16 or 32 observations is a count over 31 synthetic records. Evaluation excludes every record in all 32 batches. Mean percentages at 16 and 32 with the identical graph and freshly fitted binary heads.

| Case | Old closure | Live | Same-memory cold | Broad frozen | Severed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parity | 56.15 / 62.30 | 100 / 100 | 100 / 100 | 100 / 100 | 87.54 / 87.54 |
| New wiring, previous gate available | 51.67 / 52.77 | 100 / 100 | 100 / 100 | 100 / 100 | 56.15 / 56.15 |
| Majority with another input | 50.20 / 50.01 | 50.20 / 50.01 | 50.20 / 50.01 | 50.20 / 50.01 | 49.72 / 49.69 |
| Reversed order | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 78.84 / 78.84 |
| Keep, relabel | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | about 50 / 50 |

All eight parity problems produced the response [0,1,1,0] (XOR) in their executable graph after the original gates failed. Only gate truth vectors transferred. Every exchange problem recovered exact behavior on a fresh wiring of a new combination, with no broadening step. Removing one operand of a new gate costs 43.85 points [25.18,56.55] on exchange and 12.46 [12.33,12.60] on parity. Restoration recovered the bytes and scores. The cut leaves some benefit over the old closure. These intervals condition on one shared practice library. Negative control harm is zero. The generic search and the pooled search attain the same predictions. Exact filtering forces the same live and staged choice at 16. Pooled 32 also ties. All lower bounds on live advantage over restart are zero.

The measured search on exchange averages 0.311 process CPU seconds live vs 3.267 exhaustive and 0.273 for the simpler staged restart. The first comparison alone would be misleading. The whole evaluation took about 330 seconds summed across tasks, before audit. The logs include search counts and partial costs, not all-in efficiency. The original search on parity covered 17,059,680 branch signatures on expansion. Its six trillion implied pairings are the size of the space, not executed pairs. Each graph uses at most four input bits per side, each once. The supplied search primitive tries every essential binary truth vector. This is constrained synthesis and recovery of a reusable operation, with no evidence of autonomous expansion of the grammar.

All eight majority problems had zero compatible candidates, even before selection, and returned to the donor. A majority of three cannot be compressed by substituting a single bit for any two inputs in a read-once tree. Zero, one or two asserted inputs yield three different residual functions. A pair including the fourth toggling argument also has more than two residuals. More data cannot change this local representational limit.

Run python -m counts2.audit from evidence. It reconstructs the 1,536 counts using direct Boolean semantics independent of SQLite, checks the chosen question indices against saved disagreement scores, checks the four fitted maps and scores with the original VM, the emitted gate lists, the single-edge difference and restoration. 720 fresh process deployments, 112 distinct graph bytes summed within tasks. The audit shares the compiler, uses a second evaluator for intact partitions and checks the saved graph hashes. It does not independently enumerate the full solution space or verify runtime provenance.
