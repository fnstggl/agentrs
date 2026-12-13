# NEO pilot go/no-go (PREREG_neo_ab_dev §9), decided by the lead at 05:16 UTC, 2026-12-10

| rule | observed | pass |
|---|---|---|
| fewer than 10% of units errored | 0 of 50 test units; both builds complete (10 of 10 tasks) | yes |
| every snapshot stayed read-only | `snapshot_read_only` before and after = true for both builds in all 5 shards | yes |
| each build has ≥ 1 knowledge entry and a map with ≥ 1 service | `swm_pro_1x`: 65 entries, map of 11 services and 58 routes. `swm_flash_1x`: entries present, map of 14 services and 54 routes | yes |
| executor cost per ds-flash episode ≤ 1.5 × $0.0124 = $0.0186 | $0.0060–$0.0076 mean per variant | yes |
| learning cost per task ≤ 1.5 × high (`swm_pro_1x` $0.141; `swm_flash_1x` $0.033) | $0.0501 and $0.0100 | yes |

**Decision: go.** Pilot spend was $0.9394 (learn pro $0.5011, learn flash $0.1002, tests $0.3381), against a $2.00 total cap. Under
amendment 1 §2, main learning starts now and is stopped at 05:55 if it is still running.

Pilot outcomes are mechanics only, not evidence (10 sales tasks, 1 repetition). Successes out of 10 by variant:
- `swm_pro_1x:all` 6
- `:kn+skills` 4
- `:kn` 4
- `:kn+map` 3
- `swm_flash_1x:all` 4

No build had a skill, so `all` and `kn+map` have the same configuration, and so do `kn+skills` and `kn`. The spread between
identical configurations (6 vs 3 successes) shows the per-run variance that 10 tasks give. No skill calls were made, and
every episode ended with a final answer, none at the 50-turn cap.
