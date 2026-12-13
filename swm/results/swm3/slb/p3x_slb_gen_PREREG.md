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

## Deviations (added after the start of the measured runs; everything above is as written before them)

### D1, 2026-12-13 about 02:55 UTC -- banking_l2: caps raised, streams resumed; retail_l1 dropped or shrunk

What happened. The banking_l2 streams of R2B and R2BS were stopped in window 3 by their per-run caps (R2B at
serving position 325 of 500 with 1.0167 of 1.00 USD, R2BS at 326 with 0.8855 of 0.86; R1 finished all 500 for
0.578). `run.py` reports a cap that is reached inside an episode as "executor error" (exit 5), so the launcher
resumed each stream 8 times (no paid call: the cap refuses before the call) and stopped. Cause of the cost: the block
learner's session cost about 0.025 USD instead of the 0.010 of banking_l1 -- in 29 of 30 (R2B) and 26 of 31 (R2BS)
sessions the learner's reasoning used the whole 32,000-token output limit and the session ended without a tool
call. Following the rule above ("not restarted or topped up") I wrote `LEARN_DONE` by hand and started the tests of
windows 0-2.

Instruction received from the coordinating agent at that point (after the serving scores of the stopped streams
were visible to me and to it): a cap stop is a budget stop; raise the caps of these two run ids and resume the
streams from their checkpoints so that banking_l2 is complete (all 5 windows, all arms), within the 7.00 USD total;
if the total cannot also cover retail_l1, drop or shrink retail_l1 and say so. This replaces the "not restarted or
topped up" rule and the "retail_l1 with what remains, caps by retail_caps.py" rule above.

What is done (`experiments/swm3/gen/finish_b2.sh`, not in the snapshot; same snapshot code, same arm specs, same
plan sha):
- learning caps raised: R2B 1.00 -> 1.75, R2BS 0.86 -> 1.55; the streams resume at the checkpointed position (no
  served task is re-run). Test caps per shard raised 0.19 -> 0.32 (a test row costs about 0.00074 USD here, so the
  387 x 4 rows need about 0.19 per shard). Worst case for banking_l2 under the new caps: 5.80 USD.
- the test shards (still 6, same unit assignment) run at most 3 at a time and the live system roots are removed
  after learning (VM disk: 2.2 GB free during the window-2 tests).
- Resume artifacts that cannot be undone and are reported: on every resume `run.py` walks the windows from 0 and
  flushes the pending partial block, so the block learner ran on partial blocks in mid-window (R2B: blocks of 1 and
  11 instead of 12 in window 3; R2BS: 5, 1, 10 in window 2 and 1 in window 3), and two of those R2BS sessions ended
  with an error (one network `IncompleteRead` during a host sleep, one cap refusal), so their 5 + 1 episodes had no
  learner session (they remain in the machine check's episode table).
- The four criteria for banking_l2 are evaluated on the completed scenario as written; the deviation (streams
  interrupted by a cap and resumed) is reported with them.

retail_l1. After banking_l2 is complete about 2.3 USD is expected to remain. At the banking_l2 rates
(R1 0.00116, R2B 0.0031, R2BS 0.0027 USD per serving task, 0.003 per test task for four arms) the whole retail_l1
scenario needs about 6.2 USD: it cannot be run. What is done with retail_l1 is decided and written here (D2) when
banking_l2 has ended and the exact remainder is known, before any paid retail call.

### D2, 2026-12-13 about 03:15 UTC -- retail_l1 reduced to two arms (written before any paid retail_l1 call)

Instruction relayed by the coordinating agent as coming from the user: fewer arms, faster information. banking_l2
is finished as in D1 (all 5 windows, the four arms already started, no second stream). retail_l1 is run with ONLY
two arms, R1 (notes) and R2BS (the full system), one stream each: no R0, no R2B, no second streams.
Reason: the user asked for faster, less redundant tests. Consequences, stated plainly:
- on retail_l1 the contribution of skills (R2BS vs R2B) and the plain-agent floor (R0) are NOT measured;
- criteria K1 and K2 (both against R2B) cannot be evaluated on retail_l1 and are reported as "not measured", not
  as passed. K3 (R2BS Hidden >= 85 over all windows) and K4 (R2BS - R1 > 0, CI excluding 0) are evaluated as
  written. Own actions, turns, tokens and cost of R2BS are reported against R1 only.
- the second-stream rule and `retail_caps.py` / `all.sh retail_l1` above are not used.

Run `p3x_slb_gen_retail_l1_m1`: `--scenario retail_l1`, all 6 windows, `--arms R1 R2BS=<B+skills_auto=true+
skills_thick=true+rules_guard=true>`, same model flags; launcher `experiments/swm3/gen/retail2.sh` (not in the
snapshot; same snapshot code through `full/live.sh`).

Budget (total cap unchanged: 6.95 of 7.00 in the gate). Ledger now: 2.96 USD plus the calls of the last minutes.
banking_l2 can still spend up to 5.80 under its D1 caps (expected about 4.8). Expected retail cost at the
banking_l2 rates: R1 720 x 0.00116 = 0.83; R2BS 720 x 0.0027 = 1.96 if the block learner again exhausts its output
limit in most sessions, about 0.85 if it behaves as on banking_l1; tests 384 x 2 rows x 0.00074 = 0.57. So
retail_l1 fits completely only in the cheaper case; this is known before the run.
- The R1 stream starts now, in parallel with the rest of banking_l2, cap 1.00 (5.80 + 1.00 <= 6.95).
- The R2BS stream starts when banking_l2 has completely ended (streams, tests, analysis), with
  cap = 6.95 - ledger total of `p3x_slb_gen_*` - (1.00 - R1 spend, if R1 is still running) - 0.60 (test reserve),
  rounded down to a cent. Test shards: 4 (at most 2-3 at a time, VM disk), cap per shard = what then remains / 4.
- There is nothing left to top up with: if the R2BS stream is stopped by its cap, the windows completed by BOTH
  arms are tested and reported, retail_l1 is reported as incomplete and K3 / K4 as not evaluable on the whole
  scenario.

### D3, 2026-12-13 about 11:25 UTC -- retail_l1 R2BS: cap and test scope (written before the first paid retail_l1 R2BS call)

State. banking_l2 is complete (all 5 windows, 387 x 4 test rows, analysis in
`p3x_slb_gen_banking_l2_m1/gen_report.txt`); it cost 4.86 USD (R1 0.58, R2B 1.66, R2BS 1.46, tests 1.17). The
retail_l1 R1 stream is complete (720 serving tasks, 0.98 USD; its serving scores are known to me: Hidden 0-9% per
window, Fully Specified 89-100%). Ledger total of `p3x_slb_gen_*`: 5.8455; left under the 6.95 gate: 1.10 USD.
The whole retail_l1 R2BS stream (0.85-1.96 expected) plus 768 test rows does not fit. retail_l1 will be INCOMPLETE;
K3 and K4 will be reported as not evaluable on the whole scenario, whatever the windows that exist show.

Change to D2: D2 reserved 0.60 for tests, sized for all 384 test tasks of both arms. With an incomplete R2BS stream
most of that would be spent on R1 test rows of windows R2BS never reaches. Instead:
- R2BS stream cap 0.80 (one run, no resume with a higher cap). It will be stopped by the cap inside some window.
- Tests only for the windows 0..k whose serving stream BOTH arms completed, selected with `run.py test --limit`
  (units are in window order; 44 / 108 / 172 test tasks for k = 0 / 1 / 2, i.e. 11 / 27 / 43 units per shard with 4
  shards); both arms on the same tasks; total test cap 0.30 (0.075 per shard), lowered if less remains.
- Reported for retail_l1: per window and over the tested windows -- Hidden, Fully Specified, own actions, turns,
  tokens, cost for R1 and R2BS, the paired difference R2BS - R1 with bootstrap CI (descriptive, on the tested
  windows only), serving curves, skills admitted, rule counts. No criterion is declared passed or failed on a
  partial scenario.
