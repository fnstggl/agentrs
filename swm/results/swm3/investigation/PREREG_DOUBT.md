# Preregistration: can the learner reject knowledge that does not apply?

Draft of 2026-12-27 09:09 UTC, completed 2026-12-27 09:58 UTC and registered with this commit. Known: a small trial on world 0 (ledger V16) and development worlds 0 and 1 in full (table below). Confirmatory: ladder worlds 1001 to 1008 with the memories that the registered ladder runs make there; none exists yet.

**Setting.** A memory of 20 computations is offered: `right` (made in this world), `wrong` (made by the same procedure in the next world; for 1008 it is 1001), or none. The learner is not told which. 16 fresh tasks per level (2 to 4), 48 rows.

| Rule for believing the best hypothesis of a class | Experience used |
|---|---|
| fixed: promised gain above 0.2 | none (used in all searches so far) |
| null: excess over the best of 19 searches on exchanged residuals above 0.05 | none |
| tuned N: one threshold per class, best on N rehearsals | N tasks of this world |
| trust N: regression of the gain that came true on the promise and on the scrambled promise, per class | the same N tasks |
| .. moved | 16 rehearsals in the other world, where this memory had the opposite value |
| .. broad | 16 rehearsals there, half with the right and half with the wrong memory |

**Unit.** World (8). Mean log independent loss over levels 2 to 4, 95% t interval. Code: `evidence.claim_doubt`, `claim_trust`.

| Claim | Difference | Decision | Expectation |
|---|---|---|---|
| a memory from another world harms the usual rule | wrong fixed minus none fixed | above 0, mean at least 0.1 | SUPPORTED |
| scrambled search rejects it without experience | wrong null minus none null | whole interval below 0.1 | SUPPORTED |
| scrambled search still uses the right memory | none null minus right null | above 0, mean at least 0.3 | SUPPORTED |
| thresholds tuned on experience elsewhere reject it as well | wrong tuned broad minus none null | whole interval below 0.1 | SUPPORTED: the simple rival |
| learned trust is lost after a move | wrong, trust moved minus the worse for it of trust broad and null | above 0, mean at least 0.1 | open: two small trials disagreed |
| learned trust beats tuned thresholds and scrambled search | better of the two minus trust broad, over right and wrong memory | above 0, mean at least 0.1 | **UNSUPPORTED** |

**Not claimed.** The scrambled search is the known permutation test of the maximum statistic; it was put in by Claude. If the last claim is unsupported, the learner's own experience adds nothing to this known test here, and that is the conclusion for the learned part.

**Development, mean log loss over levels 2 to 4 (world 0 / world 1).**

| Rule | right memory | wrong memory | no memory |
|---|---|---|---|
| fixed | -2.76 / -2.83 | +0.24 / +0.24 | +0.03 / +0.07 |
| scrambled search | -3.11 / -3.14 | -0.07 / -0.01 | -0.09 / -0.05 |
| tuned, 16 rehearsals here | -3.19 / -3.26 | -0.12 / -0.05 | |
| tuned, 16 rehearsals elsewhere (broad) | -3.19 / -3.26 | -0.11 / -0.05 | |
| trust, 16 rehearsals here | -3.10 / -3.16 | -0.08 / -0.05 | |
| trust, elsewhere (broad) | -3.17 / -3.20 | -0.08 / -0.03 | |

Reading: the harm of a wrong memory comes from believing too small gains, not from the memory as such. A higher threshold, learned from about 16 rehearsals or taken over from another world, removes it; so does the permutation test without any experience. The more flexible learned rule adds nothing to either.
