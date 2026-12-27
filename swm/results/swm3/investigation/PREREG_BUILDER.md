# Preregistration: does experience make a better judge of new computations than the tuned conventional criterion?

Written 2026-12-27 07:52 UTC. Known: development seed 0 on examination 0. Mean log independent loss relative to the start, learned judge / best tuned conventional method per cell: new pairs 16, 32, 64 rows -0.24 / +0.06, -0.48 / -0.45, -1.50 / -1.29; deeper -0.03 / +0.18, -0.41 / -0.23, -1.09 / -0.72. Confirmatory: seeds 1-6 with examinations 1001-1006, none generated yet.

**Object.** A program grows node by node; every possible next node is computed and refitted in closed form. The conventional method takes the best leave-one-out error and stops below a threshold. `builder.Judge` starts as exactly this method (tested) and can differ only by what 1000 practice worlds taught it: it reads the rows of every candidate, the residual and summary numbers. Its labels are gains on independent rows of practice worlds.

**Unseen in the examination:** nestings of two operations that never occur in practice (`newpairs`), and three nested operations where practice has at most two (`deeper`); 16, 32 and 64 labelled rows, 48 problems per cell, six cells.

**Opponents:** leave-one-out greedy with its threshold tuned on practice problems, the same with the default threshold, fit greedy with a tuned number of nodes; the best of the three in every seed counts. **Controls trained equally:** `wrong` (gains shuffled among the candidates), `summary` (no rows, only summary numbers).

**Test.** Unit: training seed (6). Mean over the six cells, other minus learned, 95% t interval. SUPPORTED if above 0 and at least 0.05; UNSUPPORTED if the upper end is below 0.05; else INCONCLUSIVE. Code: `evidence.claim_judge`.

**Expectation.** Against the conventional method SUPPORTED (0.1 to 0.2); against `wrong` SUPPORTED; against `summary` open. If `summary` is as good, the judge has learned a better formula from summary numbers and not to read behaviour; this is then said so.

**Not claimed.** Operations, reader, candidate enumeration and the starting criterion are human-made. The privileged choice (by independent rows) reaches about -1.6 and -1.1 at 32 rows, so a positive result would close a small part of the gap.

## Amendment 1 (2026-12-27 08:46 UTC, before any examination 1001-1006 was generated)

An independent check (`VERIFICATION.md`, V1/B3) showed that the opponents were too weak: a greedy search over all computations of one **and** two operations, with the same leave-one-out rule, is better than the judge and all its former opponents. **The comparison above is withdrawn and will not be run.** New comparison:

- **Opponent `two-step loo`:** at every step all candidates of one or two operations (about 5 thousand per problem in the first turn), best leave-one-out error, threshold tuned on practice problems (0.05 to 0.5), four turns.
- **Judge:** the same search; the 32 candidates with the best leave-one-out error go to the judge, which reads their rows and chooses one or stops. It starts as the conventional rule and is trained on 300 practice worlds of its seed (2000 updates; a tenth of the states is kept out and decides when to stop).
- **Controls** with the same bank: `wrong` (gains exchanged among the candidates of a problem), `summary` (no rows).
- **Ceiling:** `best of 32`, chosen by independent rows.
- Cells, problems, unit, margin and test as above. Code: `building.store`, `building.second`, `building.strong`, `evidence.claim_judge`.

**Expectation:** open. If seed 0 shows no lead, the seeds are still run once, and the result is reported as it is.
