# PREREG — SWM3 development comparison D2 (three-component SWM vs plain, notes, fresh; AutomationBench dev)

Registered 2026-12-12 ~03:45 UTC, before any paid call of run ids `p3x_dev_d2*_20261212`. Code: frozen snapshot
worktree `agentrs-swm3-run` at commit 764581e92 (branch swm3/main), run inside the Colima VM (skill backend nsbox).
Runner: `experiments/swm3/dev.py`. Development data only. Executor and learner: ds-flash, thinking off.
A one-task live smoke (`p3x_dev_smoke_20261212`, $0.013, stream task 1 only) was run first to check the pipeline;
its output was inspected for mechanics (learner writes, experience record), not for probe performance.

Status of the code: unit/integration suites green; audit round 1 repaired; audit round 2 (contracts, controller,
consolidation, VM sandbox) is IN PROGRESS and has not reported. This is a development comparison, not acceptance.

## Design
Learning (learning on, sales stream S[0:40], S = sorted sales dev names shuffled by Random(0)):
- `r2sys`: preset R2 (structural map learned online + knowledge repository incl. deterministic experiences +
  skills; controller + online context; no predictor shown) with the SWM3 learning overrides (engine E4, learner
  variant `swm3`, write policy enforce, consolidation v2 every 10 tasks, L2 20 tool calls / 8 writes). Cap $1.30.
- `notes_sys`: preset R1 (plain agent + one free-text notes call per task; notes file in the prompt). Cap $0.70.
Prepared at $0: `r1ctl_base` = the earlier round-1 store (52 learning tasks S[0:52], old learner) + its
deterministically backfilled experiences (extraction v2) + a structural map built offline from its own traces.

Probes: S[52:87] (35 tasks, disjoint from every learning stream above), 2 repetitions, each probe on a pristine
copy, frozen (L1/L2/L3 off, learn=False), AB protocol budget (50 turns). Arms:
`plain`=R0, `notes`=R1 on notes_sys, `fresh2`=R2 with empty stores, `r2`=R2 on r2sys, `r1ctl`=R2 on r1ctl_base.
Cap $3.30 (estimate $2.8). Reused reference arms from diagnostic D1/D1b (same seed, tasks and repetitions, old
serving path, pristine copies): `fresh50` (0.704) and `r1_p50` (earlier store with the old static package, 0.788).

## Hypotheses (score difference, cluster bootstrap over tasks, CI95)
- H1 learned > fresh: r2 − fresh2 > 0.
- H2 learned > plain: r2 − plain > 0.
- H3 SWM > conventional notes: r2 − notes > 0.
- H4 harness harmless: fresh2 − plain has CI lower bound > −0.05.
- H5 serving: r1ctl − fresh2 > 0, and r1ctl − r1_p50 (controller vs old static package on the same store;
  descriptive, cross-run) is reported with its CI.
A hypothesis is SUPPORTED when the CI lower bound is > 0, NOT SUPPORTED when the CI includes 0 with a point estimate
< +0.05, otherwise INCONCLUSIVE. Secondary, descriptive: success rate, prompt tokens and cost per task, api_search
calls, errors, items shown / followed by the controller, skill invocations, learning cost per task.

## Decision rule (fixed now)
Proceed to the frozen 100-learn / 100-test reproduction on untouched dev tasks only if r2 − fresh2 and r2 − plain
both have point estimates >= +0.05 and at least one of them is SUPPORTED. Otherwise diagnose from the per-item
utilization logs before any larger run. No arm, task or repetition is dropped; units incomplete in an arm are
excluded from that arm's paired comparisons and counted. No rerun of this design after seeing results.

## Amendment 1 (2026-12-12 ~03:45 UTC, registered while the two learning streams are at task 3 of 40 and before
## any probe) — additional arm: Opus as the builder
The user approved a cheap, partial test of a stronger builder model (NeoCognition's public figures indicate their
world model was built by Opus and then used by smaller models). Added:
- Learning `r2opus_sys`: preset R2 with the same overrides and stream S[0:40], executor ds-flash, post-task learner
  (L2) = claude-opus-5-5 through the Anthropic SDK (adaptive thinking, default effort, prompt caching), skill
  synthesis on ds-flash. Run id `p3x_dev_d2opus_20261212`; caps: anthropic $8.00, deepseek $0.60. If the anthropic
  cap is reached before task 40, learning stops there and the partial store is probed; the number of learned
  tasks is reported with the result. Code: snapshot worktree `agentrs-swm3-run2` (commit recorded in the log) =
  the D2 snapshot + `src/swm2/llm_anthropic.py` and the `--learner` option of the runner; nothing else differs.
- Probe arm `r2opus` = R2 on r2opus_sys, same units (seed, tasks, repetitions), executor ds-flash, added to the
  probe run (cap raised by $0.70 to $4.00).
- H6 (teacher-built store): r2opus − fresh2 > 0; and r2opus − r2 is reported with its CI (builder effect at equal
  experience when all 40 tasks are learned; otherwise descriptive only). Kept separate from the same-model claim:
  H1–H3 remain about the ds-flash-built store.

## Amendment 2 (2026-12-12 ~03:55 UTC, before any probe) — the first Opus-builder run is INVALID; rerun
Run `p3x_dev_d2opus_20261212` is discarded. Cause: a bug in my runner. The DeepSeek-side cost guard summed ledger
spend by run id across providers, so once the Opus learner's spend under the same run id passed $0.60 (during
task 6) the executor was refused on every later task; the runtime recorded each refusal as an agent error with
zero actions, and the Opus learner went on being called on 35 empty episodes. Tasks 1–5 were genuine; the store
is contaminated by the rest and is not probed. Cost of the invalid run: $2.78 Anthropic, $0.03 DeepSeek.
Fix: the guard counts DeepSeek spend only, and a cap refusal inside a task now stops the stream.
Rerun from scratch: `r2opus2_sys`, run id `p3x_dev_d2opus2_20261212`, same design, code snapshot
`agentrs-swm3-run3`. Anthropic cap for the rerun $5.20, so that total Anthropic spend on this arm stays within the
$8.00 stated to the user (observed cost on the 5 valid tasks: about $0.13 per task). If the cap is reached before
task 40 the partial store is probed and the number of learned tasks reported, as registered. The probe arm is
`r2opus` on `r2opus2_sys`.

## Amendment 3 (2026-12-12 ~05:10 UTC, probes in progress; interim arm means for plain / notes / fresh2 / r2 had
## been seen when this was written) — arm r1ctl failed to load; corrected rerun of that arm only
Every `r1ctl` probe ended in a load error before any model call: the earlier round-1 store was created without the
enforced write policy and the runner asked for `enforce` (my runner's error; no score was produced or seen for this
arm). Fix: a frozen probe loads a base store under the write policy it was created with (probes never write
knowledge). The `r1ctl` arm is rerun on the same units with the corrected runner (snapshot `agentrs-swm3-run4`),
same run id and cap; all other arms' rows are kept as they are. Nothing else changes.
