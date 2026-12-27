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
