# Preregistration: does experience with functions that never come back make a learner that discovers what its ancestor cannot?

Written 2026-12-27 23:38 UTC. Known: development seed 0 of four domains (ledger V34; `plaids` nearly complete). Confirmatory: seeds 1001 to 1006 of each domain; no hidden function, youth or task of them has been generated for this experiment. (The *domains* of seeds 1001 to 1012, their traits, are also drawn in `PREREG_EXPECT.md`; its results have not been read.)

**Why.** `PREREG_EXPECT.md` asks whether experience changes how single unfamiliar functions are learned. Here the changed learner is put to work: it lives through an unsorted pool and makes its own operations (the learner of `PREREG_FORMS.md`), with few rows. The question is whether learning how to learn makes a better *discoverer*.

**Problem (`growing.py`).** A domain (`waves`, `rings`, `plaids`, `stripes`) with a trait of its own. Youth: 256 tasks of 32 rows, every one with a function that never returns. Then a pool of 108 tasks of 32 rows with twelve hidden returning functions of the same domain in three levels (level 2 acts on values of level 1, level 3 on level 2), at most five days. Nobody tells the level of a task.

**Arms, same pool, code, budget and thresholds.** Only the expectation about unknown functions differs: `given` (written by Claude: the ancestor); `second` (learned from the own youth, read twice); `chosen` (the most likely of 31 usual kernels for the same youth; the list holds the right one for `waves`); `other` (youth in another domain, read twice); `exchanged` (own youth, answers dealt to other rows).

| Claim | Comparison per seed, mean of four domains | Decision | Development (seed 0) | Expectation |
|---|---|---|---|---|
| finds what its ancestor cannot | share of the 12 hidden functions found (correlation above 0.9 on the last evening): `second` minus `given` | mean at least 0.15, 95% interval above 0 | 0.14 in three domains (5, 4, 4 against 0, 3, 5 functions) | uncertain |
| solves new tasks its ancestor cannot | loss on new tasks of all levels, 32 and 64 rows: `given` minus `second` | at least 0.3, same | 0.40 (stripes 1.08, waves 0.32, rings -0.02, plaids 0.22) | uncertain, carried by one domain |
| experience in another domain does not do it | functions found: `second` minus `other` | at least 0.15, same | 0.19 | uncertain |
| experience with false answers does not do it | `second` minus `exchanged` | at least 0.15, same | 0.17 | uncertain |
| it finds more than with the best usual kernel | `second` minus `chosen` | at least 0.05, same | -0.03 | **UNSUPPORTED** |

Unit: seed (6), averaged over its four domains. UNSUPPORTED if the upper end is below the margin, else INCONCLUSIVE. Code: `evidence.claim_grow`. Refused: other rows, youth or days, one learner under two names, missing arms, one domain under two numbers, mixed code. The margins were written when only `stripes` had been seen; the other domains lowered the expectations, not the margins.

**Knowledge given by a person (Claude):** basis, model and estimation of the expectation; the way operations are found, pooled, merged, composed and revised. **Learned:** the expectation (7381 numbers), the operations.

**Reported without a test:** every domain by itself, tasks explained per evening, computation of youth and life, loss with the true operations.

**What a positive result would mean, and what not.** Learning how functions of a domain look would let the learner discover operations that no stored part of its past contains. If `chosen` is as good, the same could be had by picking a kernel from a list; the learned expectation is then a replacement for that list, not an advance over it.
