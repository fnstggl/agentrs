# Practice pilot rerun `20261210r`: go/no-go (PREREG_neo_ab_practice §4, amendment P2)

Evaluated 2026-12-11 about 00:35 UTC from the build's artifacts ($0; `gonogo_check.py` on a copy of the library;
output `gonogo_check.json`). Snapshot `neo_a3/r2_5c9586a49701`, run 10:29:54 to 12:16:08 UTC on 2026-12-10, rc 0.

| criterion | required | observed | |
|---|---|---|---|
| tasks completed | 10 of 10 | 10 of 10 (`complete: true`) | pass |
| natural practice episodes | at least 1 | 26 pool episodes (`practice/natural_pool.jsonl`) | pass |
| reserved or `test_dev` tasks touched | 0 | 0 of 53 instances touched (all in the 10 pilot learning tasks or the practice pool; 0 excluded, 0 off the dev list) | pass |
| admitted records pass `verify_provenance` | all | 6 of 6 (kind `llm`) | pass |
| cost per learning task | at most $0.12 | $0.0576 (manifest $0.5761; ledger rows of the `20261210r` run id agree) | pass |

**Decision: GO** for the full build, with `practice_synthetic` 2 as registered (no amendment P1).

Descriptive (not a criterion, not evidence): after 10 tasks the library held 6 admitted records, one of them at L2
(`s-mark-gmail-message-read-v2`, L2 instances `sales.docusign_contract_send` and `sales.format_ambiguity`, both
natural learning-stream instances), 5 at L1, 143 candidates and 30 retired. Cost split: executor $0.077, learner
L1/L2 $0.038, practice builder $0.197, practice executor $0.264.

The failed first attempt (`20261210q`, crash fixed in 7147da9) is in `results/p2_dev/neo_ab_practice_pilot/`.
