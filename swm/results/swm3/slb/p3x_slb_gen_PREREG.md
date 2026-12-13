# Pre-registration: generalisation of the frozen `p3x_slb_full` configuration to `banking_l2` and `retail_l1` (`p3x_slb_gen_*`)

Written 2026-12-12 (about 20:05 UTC), before any paid call on `banking_l2` or `retail_l1` by this configuration.
Worktree `agentrs-swm3/swm`, branch `swm3/main`, HEAD f90e481db, working tree clean except the new launcher directory
`experiments/swm3/gen/`. Nothing is committed by this task.

## Question

The checked rulebook + thick skills configuration (R2BS) was developed on ServeLearnBench `banking_l1` and passed its
pre-registered test there (`p3x_slb_full_PREREG.md`, `p3x_slb_full_m1/full_report.txt`: R2BS 100.0 / 100.0, own
actions 1.23 vs 6.42, K1-K4 passed). Does the SAME configuration, with no tuning and no source change, meet the same
four criteria on each of the two other permitted scenarios, on which it has never been run?

The held-out scenarios (`banking_l3`, `retail_l2`, `retail_l3`, `pitch_*`) are not opened or run; `SLBDev` refuses
them before anything of them is imported.

## Frozen code

`results/swm3/slb/p3x_slb_gen_code/` (`experiments/swm3/full/snapshot.sh`, 279 files; `GIT_HEAD` f90e481db).
sha256 of its `SHA256SUMS`: `2c6b3c624846f4d3d27387bc52489a80448a71572965161f21bc422262565660`.
Its `SHA256SUMS` is the `SHA256SUMS` of the banking_l1 measurement snapshot `p3x_slb_full_code` (sums sha256
`6d95ce57...4ca0`, 275 files) plus exactly four new lines -- every file under `src/` and every pre-existing file
under `experiments/swm3/` is byte-identical to what produced `p3x_slb_full_m1/m2/m3`:

| new file | sha256 prefix | what |
|---|---|---|
| `experiments/swm3/gen/run.sh` | 60bdde04a9b1f834 | launcher (below) |
| `experiments/swm3/gen/all.sh` | 1d6e8b3e700af1a0 | the sequence banking_l2 -> retail_l1, analysis call |
| `experiments/swm3/gen/retail_caps.py` | 6c56e3d0296d8d9d | retail caps from the remaining budget (rule below) |
| `experiments/swm3/gen/fake.sh` | 3654306f9a516eed | `run.py --fake` from a snapshot, no key, no API |

Unchanged files that matter (prefixes as in the full prereg): `src/swm2/learner/rulecheck.py` e9c710f1bb87a935,
`src/swm2/learner/block.py` 285f9d5899cf2b79, `src/swm2/core/system.py` 8aac11ccf4967e71,
`src/swm2/skills/plugin.py` c206c1dd4a886450, `src/swm2/core/fakes.py` d35d343ec7486bb5,
`experiments/swm3/slb/run.py` ccdd11a3554e48ca, `experiments/swm3/full/live.sh` b66113e6d087c1b0,
`experiments/swm3/full/analyze.py` 4fdcaeda768153ec.
`live.sh` checks the snapshot's `SHA256SUMS` before every invocation; the measured runs execute the snapshot's
`run.py` with the snapshot's `src` first on the path.

### Launcher differences from `experiments/swm3/full/run.sh` (runner plumbing; none reaches a system)

1. the scenario is an argument (`full/run.sh` has `banking_l1` written in); only `banking_l2` and `retail_l1` are
   accepted;
2. `--windows` is not passed: `run.py` then takes every window of the scenario in the official order;
3. a budget gate before anything starts (ledger total of `p3x_slb_gen_*` plus what this run's ids may still spend
   under their caps must be <= 6.95 USD), and per-arm learning caps;
4. a learning stream stopped by its CAP does not cancel the test phase (the tests of the windows whose snapshots
   exist are run; the script exits 3);
5. VM disk only: a marker `<out>/LEARN_DONE` after the learning phase (a later call skips the phase) and, with
   `GEN_DROP_SYSTEMS=1`, removal of the live system roots `<work>/systems/` after the learning phase (they are needed
   only to resume a stream; the last window snapshot is a copy of them; their evidence is exported to `<out>` by
   `run.py`). Between the two scenarios the banking_l2 work directory on the VM may be removed after `run.py archive`
   has stored the final snapshots in `<out>/systems/`. The number of test shards (6 for banking_l2; 2-6 for
   retail_l1, chosen from the measured snapshot sizes so that the VM's root disk keeps >= 1.5 GB free) changes run
   ids and caps per shard, nothing else: every test task runs on its own pristine copy of its window snapshot.

Arm definitions, model flags, resume rule and the double test pass that re-runs `error` rows are copied unchanged.
No source change was needed to run either scenario (check below).

## What is known about the two scenarios before the paid runs

- `run.py plan` (fake mode, no API): `banking_l2` has 5 windows, 100 serving tasks each (500), test sets
  74 / 77 / 76 / 80 / 80 (387); `retail_l1` has 6 windows, serving 79 / 140 / 140 / 120 / 120 / 121 (720), test sets
  44 / 64 / 64 / 64 / 64 / 84 (384). (banking_l1: 336 serving, 178 test.)
- Fake-mode dry run (`p3x_slb_gen_fake_{retail_l1,banking_l2}_dry`: windows 0-1, 14 serving + 4 test tasks per
  window, all four arms, scripted executor and learners, no API call, no ledger row): learn, snapshot, frozen test
  and analyze all exit 0 on both scenarios; every episode ends with an accepted `finish` and a verifier score. On
  banking_l2 the scripted skill path runs (84 skill-run actions in the R2BS stream). On retail_l1 the scripted
  executor finds no usable identifiers (its lookups return "not found"), so NO skill was mined, compiled or admitted
  and no rule was written there: the dry run shows that the runner, the retail tools, `finish` and the verifier work
  under our loop, and nothing about skills or rules on retail. (The dry run ran on an earlier take of this snapshot
  whose `src/` and `run.py` sums are identical; only the launcher files were edited before the final take.)
- This configuration (block learner, rulecheck, thick skills, guard) has never made a model call on either scenario.
  Older SWM versions (v1 / v2 block adapter, P2 world-model data) were run on banking_l2 and retail_l1 earlier in
  the project (`src/swm2/slb/push.py`, `src/swm2/wm/extract_slb.py` name such runs);
  none of their results or traces was read for this task, and no file of these scenarios was read by me beyond the
  dry-run outputs (tool names and the first observations of two fake test traces).
- Not adapted to these scenarios: the learner instructions, rule conditions, skill compiler, guard, admission
  thresholds, block size 12, rulebook token budget, all limits. banking_l2 has 5 windows and retail_l1 has 6; retail
  has different tools and no "case decision" call of the banking kind. Whether the rule check (decision call +
  looked-up fields) and the gather/act skill compilation apply to retail at all is part of what is tested.

## Measured runs

Model ds-flash, executor thinking off (4096 output tokens per call), block learner `--learner-thinking
--learner-max-tokens 32000` (effort high), other learner jobs on the plain client -- as in the full prereg.
All windows, official order, tests per window on that window's frozen snapshot. One fresh learning stream per
learning arm per scenario.

| run | scenario | learning streams | tested arms |
|---|---|---|---|
| `p3x_slb_gen_banking_l2_m1` | banking_l2, windows 0-4 | R1, R2B, R2BS (stream s1) | R0, R1, R2B, R2BS |
| `p3x_slb_gen_retail_l1_m1` | retail_l1, windows 0-5 | R1, R2B, R2BS (stream s1) | R0, R1, R2B, R2BS (R0 may be dropped by the budget rule) |
| `p3x_slb_gen_banking_l2_m2`, `p3x_slb_gen_retail_l1_m2` | same | R2B, R2BS (stream s2) | R2B, R2BS -- ONLY under the second-stream rule below |

Arms exactly as in the full prereg (`B = R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+control.kinds=[constraint,pitfall,map_route,fact,prediction,source_hint,skill]`):

| arm | spec |
|---|---|
| R0 | preset R0: plain agent, nothing learned |
| R1 | preset R1: notes file, one learner call per task |
| R2B | `B+skills=none` |
| R2BS | `B+skills_auto=true+skills_thick=true+rules_guard=true` (its own stream) |

The secondary control R2BSn of the full run (R2BS's snapshots with skills off) is not run: it is in no criterion and
the budget does not cover it.

No development run with paid calls is made on these scenarios. Nothing is changed and re-measured after these runs.

## Budget (task cap 7.00 USD DeepSeek, ledger run ids `p3x_slb_gen_*`; no Anthropic spend; `PROVIDER_CAPS` untouched)

Rates from the banking_l1 ledger (`p3x_slb_full_m1`, `_m2`; whole run id / tasks): learning per serving task R1
0.000923, R2B 0.001317 (0.4267 and 0.4584 per 336), R2BS 0.001135 (0.3892, 0.3736); a test task 0.000638 (R0),
0.000563 (R1), 0.000420 (R2B), 0.000305 (R2BS) = 0.001926 for the four arms.

| | R1 stream | R2B stream | R2BS stream | tests, 4 arms | total |
|---|---|---|---|---|---|
| banking_l2 (500 serving, 387 test) | 0.46 | 0.66 | 0.57 | 0.75 | 2.43 |
| retail_l1 (720 serving, 384 test) | 0.66 | 0.95 | 0.82 | 0.74 | 3.17 |

Sum 5.60 of 7.00 if both scenarios cost per task what banking_l1 did; that is not known (banking_l2 is a harder
level, retail has other tools and episode lengths). Therefore:

- **Order: banking_l2 first, then retail_l1 with what remains.** They are not run concurrently.
- banking_l2 caps (about 1.5 x the estimate): learning R1 0.70, R2B 1.00, R2BS 0.86; tests 6 shards x 0.19. Sum 3.70.
- retail_l1 caps are computed by `experiments/swm3/gen/retail_caps.py` when banking_l2 has ended:
  remaining = 6.95 - ledger total of `p3x_slb_gen_*`; h = remaining / (retail estimate above); if h < 1.15 with four
  test arms, R0 is dropped from the retail TEST arms (it has no stream and is in no criterion) and h is recomputed
  on 2.93; every cap = its estimate x min(h, 2), rounded down to a cent. The result is written to
  `results/swm3/slb/p3x_slb_gen_retail_l1_caps.json` before the retail run starts.
- 6.95 instead of 7.00 because a run id's cap is checked every 10 calls.
- A stream stopped by its cap is NOT restarted or topped up. The scenario is then incomplete: the windows that
  exist are tested and reported, and the scenario's criteria are reported as not evaluable on the whole scenario
  (not as passed).
- **Second stream rule.** Only if both scenarios are complete: let N(s) = the ledger cost of scenario s's R2B and
  R2BS learning run ids plus the cost of its R2B and R2BS test rows. If remaining >= 1.25 x N(banking_l2),
  `p3x_slb_gen_banking_l2_m2` is run (caps 1.25 x the observed cost of each id); if what then remains is
  >= 1.25 x N(retail_l1), `p3x_slb_gen_retail_l1_m2` is run likewise. With the estimates above (remaining about 1.35,
  N about 1.5 and 2.0) neither is expected to fit. With two streams, an arm's value on a test task is the mean over
  its streams, as in the full prereg.

## Re-run rule

An episode whose executor call failed (status `error`) is re-run by the runner's resume; a stream stopped by an
executor / infrastructure failure (API error, VM or ssh failure, disk) is resumed from its checkpoint; a block
session that ends with a model error is retried once inside the system. Nothing else is re-run.

## Reported quantities

`experiments/swm3/full/analyze.py` of the snapshot (unchanged), called once per scenario with that scenario's result
directory (and the second stream's if it exists): per arm and window and over all test tasks of the scenario --
Hidden, Fully Specified, own actions, executor turns, executor prompt tokens, executor cost per test task; serving
curves by block of 12 per window; learner cost in total and per serving task; rule counts by class, automatic
demotions, guard fire counts; paired differences on the same test tasks, percentile bootstrap 95% CI over tasks,
10,000 resamples, seed 20261212, overall and per window. (Its "w0" scope, made for the three banking_l1 streams, is
ignored.) Descriptive additions computed from the exported files by scripts written after the runs (they are not in
the snapshot and enter no criterion): number of skills admitted and their kind (gather / act, the tools they wrap),
skill use per window, rule counts by class per window.

## Criteria -- per scenario, on the whole scenario, same as the full prereg

- K1: R2BS minus R2B, score over all test tasks: lower bound of the 95% CI >= -5 points.
- K2: own actions per test task of R2BS at least 50% lower than R2B (point estimate of mean(R2BS)/mean(R2B) - 1
  <= -0.50; CI reported).
- K3: R2BS Hidden >= 85 over all windows.
- K4: R2BS minus R1, score over all test tasks > 0 with the 95% CI excluding 0.

A scenario passes when all four hold. The two scenarios are reported separately; there is no pooled criterion.
Reported without a criterion: everything per window, R2B vs R0 / R1, executor tokens and cost.

A miss is reported as a miss and diagnosed from the stored traces, rulebooks and skill records only: no change, no
re-run, no second attempt.
