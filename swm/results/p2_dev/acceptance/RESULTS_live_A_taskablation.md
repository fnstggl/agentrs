# Results: A task-score ablation, live (AB dev sales), learned vs fresh system

Pre-registration: `PREREG_live_A_taskablation.md` (committed 065d7be before any call). Run id `p2acc_live_Aabl_20261210`. Plan sha256 `c4e31d30347fa513702b823407fc406f90ce9f52f282d3563f9f382ff6422077`. This is a separate analysis; criterion A's verdict (FAIL) is unchanged.

## Result

| measure | learned − fresh, mean [CI95] | reading |
|---|---|---|
| **primary: score** (cluster bootstrap over tasks) | +0.1748 [+0.0813, +0.2736] | what A acquired raises task scores on unseen in-scope tasks |
| secondary: success (cluster) | +0.1524 [+0.0381, +0.2857] | what A acquired raises task scores on unseen in-scope tasks |
| sensitivity: score, pair bootstrap | +0.1748 [+0.0891, +0.2584] | not primary |

- Mean score: learned 0.6194, fresh 0.4446. Mean success: learned 0.3714, fresh 0.219.
- Complete pairs 105 of 105 planned, over 35 tasks; repetitions complete: [1, 2, 3]. Not truncated.
- Runs: 210 ok, 0 error, 0 stopped by the cap. Invalid rule (> 20% API-error episodes): 0 episodes (0.0), invalid = False.
- Flagged tasks (unsatisfiable Slack check): none of the 4 is in `S[52:87]`.

## Spend

- Ledger, run id `p2acc_live_Aabl_20261210`: **$1.300949** over 3688 calls; peak-hour calls 0; first call 2026-12-10T04:01:02+00:00, last 2026-12-10T04:24:19+00:00. Cap $1.40.

## Exploratory (pre-registered as descriptive, non-causal)

- Tasks where the learned arm pulled knowledge (`wm` tool) in any repetition: 35. Score difference on those tasks +0.1748 [+0.0813, +0.2736]; on the others n/a.
- Per-arm means (learned / fresh): knowledge pulls 4.5429 / 2.5905; `wm_predict` calls 0.0571 / 0.2762; L0 notes 2.3048 / 1.9429; briefing tokens 1465.8857 / 364.0; actions 29.2476 / 30.0476.

## Protocol note (R2.0, added 2026-12-10 as instructed; descriptive)

- This run used the round-1 executor budget (20 turns, 40 actions), under which A's repository was learned. AutomationBench's own protocol is 50 turns with no action cap (`automationbench/scripts/eval.py`). Probe episodes that hit the 20-turn or 40-action cap: learned 52 of 105, fresh 59 of 105 (stop reasons: learned {'final': 59, 'max_turns': 46}, fresh {'max_turns': 54, 'final': 51}). The estimate holds for the 20-turn budget only; Round 2 re-runs A under R2.0.

## Launch log

```
2026-12-10T01:07:53Z scheduled: start at 2026-12-10 04:00:30 UTC; runner sha256 49009df8e734a3844fe58308b555ed78a874a1efb521a3c3e31637ca29befcbc
2026-12-10T04:00:54Z start: 5 shards, run id p2acc_live_Aabl_20261210, cap 1.40
2026-12-10T04:24:21Z shards finished
2026-12-10T04:24:21Z analysis written (rc 0)
```

Files: `A_taskablation/summary.json` (per-task scores), `rows_shard*.jsonl`, `shard*.log`, `traces/`, `analyze.stdout`.
