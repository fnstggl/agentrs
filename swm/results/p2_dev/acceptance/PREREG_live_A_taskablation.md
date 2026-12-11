# Pre-registration: criterion-A task-score ablation on AutomationBench dev

Written 2026-12-10, about 01:05 UTC, before any paid call of this analysis. Paid calls are scheduled to start at
04:00:30 UTC.

This is a **new, separately pre-registered analysis**. It does not repair or re-decide criterion A. A stays **FAIL**
under its own pre-registration (`PREREG_live_E_A_H.md`; result in `RESULTS_live_A.md`). The coordinator approved this
analysis on 2026-12-10.

## Question

Does what criterion A's live run acquired (its knowledge repository and world model) raise executor task scores on
unseen development tasks, compared with a system that has acquired nothing?

## Code freeze

| item | value |
|---|---|
| system code | frozen snapshot `/home/user/swm_ext/p2_snapshots/dd21e40cc8b527daff2975e036957452ce25b606/src`, the code that produced A's system |
| snapshot tree hash | `tree_sha256` e6b3d159e359c8fb37109b7b740b724b99fe4d5b9bb77e88ce28fdbfced6f124, recomputed 2026-12-10 01:04 UTC and unchanged |
| runner | `<snapshot>/experiments/p2_ablation/a_task_ablation.py`, sha256 `49009df8e734a3844fe58308b555ed78a874a1efb521a3c3e31637ca29befcbc`. Same bytes as the working-tree copy `experiments/p2/a_task_ablation.py` |
| launcher | `experiments/p2/a_task_ablation_launch.sh`, sha256 listed at the end of this file |
| environment | AutomationBench venv; `SWM_SRC` and `PYTHONPATH` set to the snapshot `src`; `SWM_COST_LEDGER=/home/user/agentrs/swm/results/cost_ledger.jsonl`. The runner refuses paid calls with any other ledger or with a run id not shaped `p2acc_live_Aabl_<date>` (both refusals were tested) |
| dry run | the full pipeline ran with the scripted (fake) executor on 4 pairs in 2 shards, plus analysis, at $0 |

## Arms (the coordinator's decision of 2026-12-10)

- **learned**: criterion A's final system, copied from `A/ab_live/system`. It has its knowledge repository (head
  `73f8f3279156a774c724fe7d1f3ff752d6fd46b4`, 197 entries, all scoped `ab/sales`) and its world model, at logical time
  t=52.
- **fresh**: a new `SWMv2`, with an empty knowledge repository and a fresh world model. State t is set to 52, the same
  as the learned arm.

Both arms:
- use A's stored `SWMConfig` (engine E4, max 20 executor turns, 40 actions, briefing budget 1,500 tokens, knowledge
  plugin and world-model plugin with the `wm_predict` tool);
- have the **learner frozen**: `l1=False`, `l2=False`, `l3_every=0`, no learner LLM, `step(..., learn=False)`;
- keep L0 in-task observation and the L0 notes from the system's own world model (no LLM);
- have an empty skills slot;
- start **every probe from a fresh copy** of the starting state. Nothing written during a probe (L0 episode entries,
  world-model updates) carries into another probe; the per-probe system directory is deleted after its trace is saved;
- use the same executor: **ds-flash**, thinking off, provider-default sampling, through `swm.llm.LLMClient`;
- get scalar feedback only (upstream `partial_credit` and `task_completed_correctly`).

## Probes and order (seeded rule)

- Let `S` be the AB development task names of domain `sales` (`swm2.envs.ab.dev_task_names()`, 87 names), shuffled with
  `random.Random(0)`. This is the order every live acceptance run used.
- A used `S[0:40]` as its learning stream and `S[40:52]` as its earlier probes. These are excluded.
- **Probes = `S[52:87]`: all 35 sales development tasks that A never saw.** H's recall and score probes (`S[55:72]`) are
  among them; they ran only in H's own copies, so A's repository has not seen them.
- **3 repetitions per arm per task: 105 pairs and 210 executor runs.**
- Order is repetition-major: all of repetition 1, then 2, then 3.
  - Within repetition r, the task order is `random.Random(20261210 + r).shuffle`.
  - The same generator then decides which arm runs first in each pair.
  - Plan sha256: `c4e31d30347fa513702b823407fc406f90ce9f52f282d3563f9f382ff6422077` (`a_task_ablation.py plan`).
- Execution: 5 worker processes, pairs assigned round-robin by pair index. A pair's two runs are consecutive in one
  worker.

## Deviation from the coordinator's first specification (n = 100 distinct probes)

The coordinator first asked for 100 distinct unseen AB_DEV probes. That was changed to 35 tasks × 3 repetitions, at the
coordinator's decision, for this reason (verified at $0 before writing this file):
- Every entry of A's repository is scoped `ab/sales`.
- For **all 357 non-sales AB development tasks**, A's push package is empty: 0 catalog lines, 0 open questions, no
  briefing, 363 to 365 tokens of framing and reach text. That is the package an empty repository gives. (The pull tool
  `wm` accepts any scope, so a non-sales task could still reach sales entries by pulling, but nothing pushes them.)
- Only 35 sales development tasks are unseen by A.

So 100 distinct probes would have made about two thirds of the pairs near-null by construction.

**Observation for the architecture (not a defect of this ablation).** What the system learned on one AB app does not
reach other apps: every entry is scoped `ab/sales` only. Cross-scope transfer is untested.

## Outcomes and analysis

- **Primary outcome: the score difference**, learned − fresh, in upstream `partial_credit` (0 to 1).
  - Per task, average the learned − fresh differences over its completed pairs.
  - Estimate = the mean of these per-task means.
  - **CI95 by cluster (task) bootstrap**: 2,000 resamples of tasks, seed 0, percentile interval.
- **Secondary outcome: the success difference**, using binary `task_completed_correctly`, analysed the same way.
- **Reading, fixed in advance.** This analysis has no pass threshold; it is an estimate.
  - CI lower bound > 0: "what A acquired raises task scores on unseen in-scope tasks".
  - CI includes 0: "no detectable effect at this precision". Report the CI half-width.
  - CI upper bound < 0: "it lowers task scores".
  - Expected precision: about ±0.08 if executor noise dominates. Per-run paired SD in live E was 0.42; averaging 3
    repetitions over 35 tasks gives about 0.42/√3/√35 × 1.96 ≈ 0.08.
- **Sensitivity (reported, not primary)**: a bootstrap over the 105 pairs that ignores clustering.
- **Exploratory secondary: does the repository or the world model carry the effect?** This is pre-registered as
  descriptive and non-causal; there is no third paid arm.
  - (a) The primary difference split by whether the learned arm used the knowledge pull tool (`wm`) on that task in
    any repetition, with a cluster CI for each subset.
  - (b) Per-arm means of knowledge pulls, `wm_predict` calls, L0 notes injected from the world model, briefing tokens
    and actions.
- Everything is reported, including per-task scores (`summary.json`), traces (`A_taskablation/traces/`) and the shard
  logs.

## Budget and stopping rules

- **Run id `p2acc_live_Aabl_20261210`. Cap $1.40**, as ledger spend of this run id over all worker processes. It is
  checked before every executor call, and `LLMClient(run_cap_usd=1.40)` checks it too.
- Expected spend is about $1.25 off-peak. Live A averaged $0.0063 executor spend per AB task; the fresh arm's prompts
  are about 1,100 tokens shorter.
- **Start at or after 04:00 UTC.** DeepSeek's weekday peak pricing (01:00 to 04:00 and 06:00 to 10:00 UTC,
  `swm.llm._deepseek_is_peak`) is avoided: before every call a worker that finds itself in peak hours waits until
  off-peak and then continues. So a run still going at 06:00 pauses until 10:00. Peak-hour calls, if any, are counted
  and reported.
- **Cap reached**: the worker stops. A run interrupted mid-episode is discarded, and its pair counts as incomplete.
  Analysis uses complete pairs only. Because of the repetition-major order, a cap stop drops repetitions from the end,
  not whole tasks. The run is reported as truncated, with the number of complete pairs.
- **No early stopping on results.**
- **Invalid**: if more than 20% of episodes end with an API error, the analysis is reported as invalid.
- **Bug blocking a run**: stop, report it, fix it without touching outcomes or analysis, and label the re-run "rerun".
  A worker can resume its shard (it skips runs already recorded as ok).

## Data hygiene

- AB development tasks only (`AB_DEV` plus amendment 1, via `swm2.envs.ab.ABDev`, which refuses reserved names).
- No held-out data and no grader change.
- The learner never sees the rubric or world state, and in this analysis no learner runs at all.

## Files

- Rows: `A_taskablation/rows_shard*.jsonl`
- Logs: `A_taskablation/shard*.log`, `A_taskablation/launch.log`
- Summary: `A_taskablation/summary.json`
- Results: `RESULTS_live_A_taskablation.md`

## Hashes of the launch files

- launcher `experiments/p2/a_task_ablation_launch.sh`: sha256 `74fc02e3be47adeea4baae4dbfce5e5b99bbc2298896089196f36dfbe1b0ca02`
- runner (frozen copy in the snapshot): sha256 `49009df8e734a3844fe58308b555ed78a874a1efb521a3c3e31637ca29befcbc`
- The launcher was started as a detached background job at 01:07:53 UTC. It sleeps until 04:00:30 UTC and makes no
  call before then.
