# Preregistration: does experience with functions that never come back make a learner that discovers what its ancestor cannot?

Written 2026-12-27 23:38 UTC. Revised 2026-12-28 00:12 UTC when the last development domain was complete (only expectations and development numbers changed). Known: development seed 0 of four domains (ledger V34). Confirmatory: seeds 1001 to 1006 of each domain; no hidden function, youth or task of them has been generated for this experiment. (The *domains* of seeds 1001 to 1012, their traits, are also drawn in `PREREG_EXPECT.md`; its results have not been read.)

**Why.** `PREREG_EXPECT.md` asks whether experience changes how single unfamiliar functions are learned. Here the changed learner is put to work: it lives through an unsorted pool and makes its own operations (the learner of `PREREG_FORMS.md`), with few rows. The question is whether learning how to learn makes a better *discoverer*.

**Problem (`growing.py`).** A domain (`waves`, `rings`, `plaids`, `stripes`) with a trait of its own. Youth: 256 tasks of 32 rows, every one with a function that never returns. Then a pool of 108 tasks of 32 rows with twelve hidden returning functions of the same domain in three levels (level 2 acts on values of level 1, level 3 on level 2), at most five days. Nobody tells the level of a task.

**Arms, same pool, code, budget and thresholds.** Only the expectation about unknown functions differs: `given` (written by Claude: the ancestor); `second` (learned from the own youth, read twice); `chosen` (the most likely of 31 usual kernels for the same youth; the list holds the right one for `waves`); `other` (youth in another domain, read twice); `exchanged` (own youth, answers dealt to other rows).

| Claim | Comparison per seed, mean of four domains | Decision | Development (seed 0) | Expectation |
|---|---|---|---|---|
| finds what its ancestor cannot | share of the 12 hidden functions found (correlation above 0.9 on the last evening): `second` minus `given` | mean at least 0.15, 95% interval above 0 | 0.125 (5, 4, 4, 5 against 0, 3, 5, 4 functions) | more likely INCONCLUSIVE than not: development lies below the margin |
| solves new tasks its ancestor cannot | loss on new tasks of all levels, 32 and 64 rows: `given` minus `second` | at least 0.3, same | 0.40 (stripes 1.08, waves 0.32, rings -0.02, plaids 0.21) | uncertain, carried by one domain |
| experience in another domain does not do it | functions found: `second` minus `other` | at least 0.15, same | 0.21 | uncertain |
| experience with false answers does not do it | `second` minus `exchanged` | at least 0.15, same | 0.15 | uncertain |
| it finds more than with the best usual kernel | `second` minus `chosen` | at least 0.05, same | -0.08 | **UNSUPPORTED** |

Unit: seed (6), averaged over its four domains. UNSUPPORTED if the upper end is below the margin, else INCONCLUSIVE. Code: `evidence.claim_grow`. Refused: other rows, youth or days, one learner under two names, missing arms, one domain under two numbers, mixed code. The margins were written when only `stripes` had been seen; the other domains lowered the expectations, not the margins.

**Knowledge given by a person (Claude):** basis, model and estimation of the expectation; the way operations are found, pooled, merged, composed and revised. **Learned:** the expectation (7381 numbers), the operations.

**Reported without a test:** every domain by itself, tasks explained per evening, computation of youth and life, loss with the true operations.

**What a positive result would mean, and what not.** Learning how functions of a domain look would let the learner discover operations that no stored part of its past contains. If `chosen` is as good, the same could be had by picking a kernel from a list; the learned expectation is then a replacement for that list, not an advance over it.

## Development, seed 0 (four domains, complete)

Functions found of 12, and mean loss on new tasks (log units relative to a linear start, lower is better):

| Arm | stripes | waves | rings | plaids | share found | loss |
|---|---|---|---|---|---|---|
| given (ancestor) | 0, 0.00 | 3, -0.63 | 5, -1.05 | 4, -1.21 | 0.25 | -0.72 |
| second (learned) | 5, -1.08 | 4, -0.95 | 4, -1.03 | 5, -1.42 | 0.38 | -1.12 |
| chosen (usual kernel) | 4, -0.87 | 5, -1.10 | 5, -0.99 | 8, -1.49 | 0.46 | -1.11 |
| other domain | 1, -0.32 | 2, -0.62 | 3, -0.93 | 2, -0.51 | 0.17 | -0.60 |
| exchanged answers | 2, -0.34 | 3, -0.77 | 2, -0.82 | 4, -1.16 | 0.23 | -0.77 |
| true covariance (ceiling) | 4, -1.05 | 6, -1.26 | 6, -1.20 | 9, -1.73 | 0.52 | -1.31 |
| all true operations given | -2.02 | -2.08 | -2.18 | -2.31 | 1 | -2.15 |

Even the true covariance finds only half: at 32 rows the search is limited by more than the expectation.

## Freeze (2026-12-28 00:12 UTC, before the first confirmatory run)

Code: export `2aa156b9ab9b`, queue `queue_grow.txt`, worker 15; it starts when the last run of `queue_edits.txt` has ended (four cores, six other workers).
