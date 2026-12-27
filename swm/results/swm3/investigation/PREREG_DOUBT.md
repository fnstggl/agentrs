# Preregistration (DRAFT until doubting.0 and doubting.1 have run in full): can the learner reject knowledge that does not apply?

Draft of 2026-12-27 09:09 UTC. Known: a small trial on world 0 (8 tasks per level, 4 rehearsals), ledger V16. Confirmatory: ladder worlds 1001 to 1008 with the memories that the registered ladder runs make there; none exists yet.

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
| learned trust is lost after a move | wrong, trust moved minus the worse for it of trust broad and null | above 0, mean at least 0.1 | open: two small trials disagreed |
| learned trust beats tuned thresholds and scrambled search | better of the two minus trust broad, over right and wrong memory | above 0, mean at least 0.1 | **UNSUPPORTED** |

**Not claimed.** The scrambled search is the known permutation test of the maximum statistic; it was put in by Claude. If the last claim is unsupported, the learner's own experience adds nothing to this known test here, and that is the conclusion for the learned part.
