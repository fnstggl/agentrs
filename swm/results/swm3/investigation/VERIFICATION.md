# Independent verification

Read-only checks by an agent that did not write the code, with its own scripts. "Independent" means: another context and other code; it is still a model run by the same worker, not another laboratory. External reviews of the supervisor are answered in `coordination/CPU_STATUS.json`.

## V1. Memory and judge, implementation (2026-12-27, code of commit 73cb9502a plus the edits present at 08:00 UTC)

| Question | Result | How |
|---|---|---|
| Can a choice depend on rows kept for the score, or on the truth? | no, for nine arms; stored contents unchanged too | rows and truth scrambled, programs compared |
| Is the leave-one-out error right, intercept included? | yes: 1e-13 for `fit`, `outcomes`, `worth`; 2e-4 for the pair search (4 of 200 candidates differ, by at most 0.012, all with clipped values) | brute-force refits |
| Does experience leak into the targets other than through stored computations? | no | shared columns and streams searched |
| Is the learning rule of the judge right? | gradient equal to finite differences to 1e-13; it is the gain of one step, not of later ones | finite differences |
| Is the untrained judge the conventional method? | yes, with threshold 0.02, not with the tuned one of 0.2 | same programs in 9 cells |

**Findings and what was done, all before a confirmatory world or examination was generated:**

| Finding | Severity | Done |
|---|---|---|
| B1 `direct` solved other problems than the other arms | blocks | repaired; every arm sees the same problems; a record that does not name its problems is refused |
| B2 the strongest search without memory was called infeasible; it runs in 28 CPU seconds and is as good as memory on nested tasks | blocks | added as opponent; claim changed from better quality to less computation (`PREREG_MEMORY.md`, amendment 1) |
| B3 the judge was compared with one-step searches only; a two-step search is better than all of them (mean -1.10 against -0.62 for the judge) | blocks | judge rebuilt on top of the two-step search (`building.second`); the old comparison is restricted to one-step candidates |
| S1 "experience accumulates" measured the rule "found twice" | should fix | small memory may use what it found once |
| S2 pairs were tried too late | should fix | pairs compete on every turn (also found independently in V14) |
| S3 selection was mixed up with lookahead | should fix | tested on sums without lookahead on both sides |
| S4 the shared network learned nothing, also in two stronger versions of the checker | should fix | reported, supports no claim |
| S5 five kinds of wrong records passed the claim functions | should fix | each one is now a test that must be refused |

**Not checked by V1:** joint pair search for sums at 24 rows, the privileged arms, CPU seconds, trained judges other than seed 0.

## V2. Ladder and self-editing experiments, read before registration (2026-12-27 09:51 UTC)

An independent reader (separate context, read-only, own scripts, about 6 CPU minutes) checked `PREREG_LADDER.md`, `PREREG_PROCEDURE.md` and their code before any registered world was run.

| Finding | Weight | What was done |
|---|---|---|
| The gap between `recursive` and `frozen` comes from accumulating edits, not from edited editing (toy landscape: 0.50 with, 0.46 without) | high | claim renamed "accumulating edits"; the text no longer calls it a test of recursion |
| Selection cannot act on "how far an edit goes": copies differing only there tie with the parent | high | the two settings are removed; an edit now always changes something |
| "Beat all others on levels 3 and 4" could be SUPPORTED while level 3 is lost (development world 1: -0.09 there, +2.73 on level 4) | high | claims concern level 4 only; the decision code counts the worst level |
| Price of the earlier lives not counted, and first-generation claims were capped by the cost of later generations | medium to high | cost counted up to the examined generation; earlier lives declared as price; rival `heir` added, which inherits the last procedure without knowing the outcomes |
| `first` and `unrelated` had less computation than `recursive` | medium | equal computation for both |
| Text said "12 newest"; the code keeps those with the largest gain | medium | text corrected |
| Units share tables and laws | medium to low | stated |
| The auditor did not check that an arm is what its name says | low | it does now, with two new damage tests |

**Found in order:** no way for independent rows, hidden mechanisms or examination tasks to reach the search (checked by destroying all independent rows: identical candidates and memories); no colliding seeds; no trivial computation passes as a level 3 or 4 mechanism (100 mechanisms per level against all 89,888 computations of four operations: none; all 30 development discoveries match with correlation 1.0000); equal computation of the ancestor; direction, margins and intervals of the decision code apart from the points above.

## V3. Transfer and self-editing decisions, read while the runs were going on and before any result (2026-12-27 11:38 UTC)

An independent reader (separate context, read-only, own scripts, development records only) checked the decision code and its meaning. Details and numbers: ledger V21.

| Finding | Weight | What was done |
|---|---|---|
| "Worth as much as practice on tables" compared two arms after so much further practice that first practice of any kind no longer matters | verdict could be wrong | the yardstick must beat its own absence, else INCONCLUSIVE (amendment 1 of `PREREG_TRANSFER.md`) |
| The rule for equal computation would have refuted the claim about experience instead of leaving it open | verdict could be wrong | the rule can stop a claim, not refute it (amendment 1 of `PREREG_PROCEDURE.md`) |
| One table carries 87% of the gain on real tables | meaning | reported per table |
| Predictions of edits are beaten by "closer to where an earlier life ended" | meaning | new claim against that rule |

Both amendments were entered before any confirmatory result was read. Every repair has a test.
