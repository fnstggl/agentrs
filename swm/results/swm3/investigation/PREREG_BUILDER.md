# Preregistration: does experience make a better judge of new computations than the tuned conventional criterion?

Written 2026-12-27 07:52 UTC. Known: development seed 0 on examination 0. Mean log independent loss relative to the start, learned judge / best tuned conventional method per cell: new pairs 16, 32, 64 rows -0.24 / +0.06, -0.48 / -0.45, -1.50 / -1.29; deeper -0.03 / +0.18, -0.41 / -0.23, -1.09 / -0.72. Confirmatory: seeds 1-6 with examinations 1001-1006, none generated yet.

**Object.** A program grows node by node; every possible next node is computed and refitted in closed form. The conventional method takes the best leave-one-out error and stops below a threshold. `builder.Judge` starts as exactly this method (tested) and can differ only by what 1000 practice worlds taught it: it reads the rows of every candidate, the residual and summary numbers. Its labels are gains on independent rows of practice worlds.

**Unseen in the examination:** nestings of two operations that never occur in practice (`newpairs`), and three nested operations where practice has at most two (`deeper`); 16, 32 and 64 labelled rows, 48 problems per cell, six cells.

**Opponents:** leave-one-out greedy with its threshold tuned on practice problems, the same with the default threshold, fit greedy with a tuned number of nodes; the best of the three in every seed counts. **Controls trained equally:** `wrong` (gains shuffled among the candidates), `summary` (no rows, only summary numbers).

**Test.** Unit: training seed (6). Mean over the six cells, other minus learned, 95% t interval. SUPPORTED if above 0 and at least 0.05; UNSUPPORTED if the upper end is below 0.05; else INCONCLUSIVE. Code: `evidence.claim_judge`.

**Expectation.** Against the conventional method SUPPORTED (0.1 to 0.2); against `wrong` SUPPORTED; against `summary` open. If `summary` is as good, the judge has learned a better formula from summary numbers and not to read behaviour; this is then said so.

**Not claimed.** Operations, reader, candidate enumeration and the starting criterion are human-made. The privileged choice (by independent rows) reaches about -1.6 and -1.1 at 32 rows, so a positive result would close a small part of the gap.
