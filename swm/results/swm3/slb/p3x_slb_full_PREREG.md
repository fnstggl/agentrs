# Pre-registration: checked rulebook + thick skills over the whole banking_l1 scenario (`p3x_slb_full_*`)

Written 2026-12-12, before the measured runs `p3x_slb_full_m1`, `_m2`, `_m3`. Worktree `agentrs-swm3/swm`, branch
`swm3/main` (HEAD a5dc77644 when the snapshot was taken; this task started at ce6885bbf and commits nothing) plus
the uncommitted changes of this task. The measured runs do not execute the working
tree: they execute the frozen copy `results/swm3/slb/p3x_slb_full_code/` (`experiments/swm3/full/snapshot.sh`;
`src/` and `experiments/swm3/`, SHA256SUMS over every file, checked before every invocation by
`experiments/swm3/full/live.sh`). Its identity is in the section "Frozen code" at the end, filled in when the
snapshot is taken, before the first measured call.

## Question

Is there ONE configuration that is both better and cheaper than the plain and the notes baselines and does not pay
for its cheapness with score: the block reasoning learner with thick skills (R2BS) against the same learner without
skills (R2B), across independent learning streams and across the whole scenario (4 windows, 336 serving tasks in
the official order, 178 frozen test tasks: 41 / 47 / 42 / 48, with hidden-policy changes between windows)?

Earlier measured result (`p3x_slb_block_m1`, window 0 only, one stream per arm): R2B 93.75 / 100.0 (Hidden / Fully
Specified), own actions 6.29 per test task; R2BS 81.25 / 92.0, own actions 1.00; the same R2BS snapshot with skills
off 81.25 / 88.0. The score gap was in that stream's rulebook, not in skill execution.

## What changed since `p3x_slb_block_m1` (all of it before this document)

1. **Machine-checked rules** (`src/swm2/learner/rulecheck.py`, `block.py`). A rule now carries its situation also as
   conditions over looked-up fields (`when`: field, op, value) and the decision call it prescribes. Its class is
   computed from the table of ALL graded episodes: *settled* = at least 2 episodes inside `when` took the decision
   and scored 100 and none contradicts; *tentative* = no contradiction, fewer supports; *contradicted* = an episode
   inside `when` took the decision and scored below 100, or took another decision and scored 100. A write is refused
   when it is contradicted at write time, when `when` matches no graded episode, when an `in` list mixes values that
   have their own 100 with values that have none, or when a numeric bound has no graded contrast on its other side.
   `since_t` (a claimed policy change) limits the check to episodes from that position on.
2. **Recheck after every graded episode**: a rule that a new episode contradicts is demoted immediately; the
   executor sees it marked with the contradicting case, the learner sees it flagged in the next block.
3. **Tentative rules at test time: shown, marked** (decision from existing traces, below).
4. **Settled rule as a checked precondition of act skills** (`rules_guard`, R2BS only): a decision write through a
   compiled act skill is refused once when a settled rule covers the facts looked up in the episode, prescribes
   another decision, and no live rule agrees with the call. Admission (`record.L2_MIN_INSTANCES`), sandbox, evidence
   classes and the knowledge write policy are untouched; the skill's parameters are unchanged (no default reason).
5. Learner limits: `l2_block_max_turns` 5 -> 8, `l2_block_max_tool_calls` 24 -> 30 (refused writes need a second
   attempt); three instruction paragraphs (the machine check; `since_t`; "a 0 from a decision the documents do not
   prescribe needs no rule").

The learner still sees only what the agent saw plus the score (request text, actions, observations, score): no
grader output, task category, task id or rule file. `PROVIDER_CAPS` untouched.

## Evidence used for design decisions (offline, no model call; `experiments/swm3/full/retro.py`)

From the existing window-0 runs `p3x_slb_block_m1` (R2B, R2BS), `_dev2` (R2B), `_dev3` (R2BS), with the final
rulebooks' situations transcribed by hand into conditions:

- *Do skill-run episodes give the learner the same facts?* Yes, and more: in the R2BS stream every episode has a
  visible decision call with its reason (84/84; deny/escalate with a reason 100%), and every outbound transfer has
  the payee and account lookups (24/24), while in the R2B stream 4-5 of 24 transfers lack them (the agent skipped
  the lookups). No fix was needed.
- *What the check would have refused in those rulebooks:* the roster rules that listed a payee without its own 100
  (PAY-223 in m1 R2BS, PAY-210 in dev3 R2BS; the tentative PAY-221 rule of dev2 stays a separate tentative rule) --
  the mixed lists caused 3 of the 5 Fully Specified failures of those arms, the tentative PAY-221 rule one more; amount bounds without a graded contrast (the
  "above ~$517 / $500 / $600" bounds of the basic gift_cards rules -- the Hidden failures at $402.02 and $412.10 in
  all four runs lie below those bounds; the lower bound "$500" of the electronics rules). Rules with one support
  that were "settled" before are now tentative (m1 R2BS R5, R6, R7; dev2 R1; dev3 R5).
- *Tentative rules at test time:* in the four runs, 7 Hidden test tasks were covered only by a tentative rule; the
  executor followed it in 7/7 and all 7 scored 100 (the documented decision scores 0 there by construction of a
  tentative rule). 1 Fully Specified task was covered by a tentative rule, followed, and scored 0. Shown-and-marked
  is kept (withholding would have cost 7 tasks and saved 1).
- *Did the executor disobey a matching settled rule?* 0 of 61 covered test tasks in those runs. The guard (item 4)
  is therefore a safety net whose effect on score cannot be estimated from existing traces; it is reported by its
  fire count.

## Development runs of this task (listed, not counted; all banking_l1, ds-flash)

| run | what | result |
|---|---|---|
| `p3x_slb_full_dev1b` | R2B, window 0 (84 serving + 41 test), code `p3x_slb_full_code_dev1` | test Hidden 100.0 / FS 100.0 (41 tasks), own actions 7.22; serving Hidden by block 0, 0, 0, .75, .75, 1, .67; 6 rules (4 settled, 2 tentative), 5 automatic demotions during the stream; learner 0.061 USD |
| `p3x_slb_full_dev1` | R2BS (guard on), windows 0 and 1 (168 serving + 88 test), same code | test window 0: 100.0 / 100.0, window 1: 100.0 / 100.0 (88 tasks), own actions 1.03, turns 4.08; serving Hidden window 0: 0.455, window 1: 0.969 (31/32); a new window-1 rule was written with `since_t` and settled after two 100s; 10 automatic demotions (all of over-general tentative rules in window 0; no previously settled rule was contradicted in window 1); guard fired 0 times; learner 0.122 USD |

No code change after these two runs: the measured snapshot `p3x_slb_full_code` is byte-identical to
`p3x_slb_full_code_dev1` (same SHA256SUMS). Demotion of a previously SETTLED rule by a policy change has so far been
verified only on scripted streams (`tests/swm2/learner/test_rulecheck.py`), not live: window 1 added a rule and
changed none of window 0's. Whether windows 2-3 do is not known to this task.

The frozen test sets of windows 0 and 1 have therefore been seen by development runs of this configuration
(window 0 also by the development and measured runs of `p3x_slb_block_*`). Windows 2 and 3 have not been run by
this task or by any block-learner run. Every measured stream is a fresh learning stream; nothing is carried over.

## Measured runs

Scenario banking_l1 only, model ds-flash, executor thinking off (4096 output tokens per call), block learner
`--learner-thinking --learner-max-tokens 32000` (effort high), all other learner jobs on the plain client.
Launcher `experiments/swm3/full/run.sh <code> <name> <windows> <shards> <learn arms> <test arms>`.

| run | windows | learning streams | tested arms | role |
|---|---|---|---|---|
| `p3x_slb_full_m1` | 0,1,2,3 (official order; tests per window on that window's frozen snapshot) | R1, R2B, R2BS (stream s1) | R0, R1, R2B, R2BS, R2BSn | (b) whole scenario, 1 repetition |
| `p3x_slb_full_m2` | 0,1,2,3 | R2B, R2BS (stream s2) | R2B, R2BS | (b) second repetition of the two block arms; window 0 is repetition 2 of (a) |
| `p3x_slb_full_m3` | 0 | R2B, R2BS (stream s3) | R2B, R2BS | (a) repetition 3 |

(a) = window 0 of s1, s2, s3 (three fresh streams per block arm). (b) = m1, plus m2 for the block arms.

Arms (`run.sh`; B = `R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+control.kinds=[constraint,pitfall,map_route,fact,prediction,source_hint,skill]`):

| arm | spec |
|---|---|
| R0 | preset R0: plain agent, nothing learned |
| R1 | preset R1: notes file, one learner call per task |
| R2B | `B+skills=none` |
| R2BS | `B+skills_auto=true+skills_thick=true+rules_guard=true` (its own stream) |
| R2BSn | secondary control, m1 only: R2BS's snapshots loaded with the skills component off |

Budget rule fixed here: from the development runs one full-scenario stream costs about 0.30 (R1), 0.45 (R2B), 0.40 (R2BS) USD
and a test task 0.0003-0.0006 USD per arm, so m1 is about 1.6, m2 about 1.0, m3 about 0.25 USD; with 0.34 spent on
development the total is about 3.2 of 5.00, so (a) and (b) both fit, with two repetitions of the block arms in (b)
and one of R0 / R1. The three runs are started together. Caps per run id: 0.90 per learning stream, 0.25 per test
shard. If the ledger total of `p3x_slb_full_*` reaches 4.70 USD, m2 is stopped first, then m3, and what is missing
is reported as missing.

An episode whose executor call failed (status `error`) is re-run by the runner's resume; a stream stopped by an
executor / infrastructure failure is resumed from its checkpoint; a block session that ends with a model error is
retried once inside the system. Nothing else is re-run, and nothing is changed and re-measured after these runs.

## Reported quantities (`experiments/swm3/full/analyze.py`)

Per arm and stream: Hidden and Fully Specified score (100 x mean reward) per window and over all 178 test tasks;
own actions, executor turns, executor prompt tokens and executor cost per test task; serving curves by block of 12
per window (Hidden, Fully Specified, own actions); learner cost in total and per serving task; rule counts by class,
automatic demotions, guard fire counts. Paired differences on the same test tasks (an arm's value on a task = the
mean over its full-scenario streams), percentile bootstrap 95% CI over tasks, 10,000 resamples, seed 20261212:
overall, per category, per window. Between-stream spread: per-stream values, min, max, sd (window 0: three
streams; overall: the full streams).

## Criteria (on the whole scenario, full streams pooled as above)

- K1: R2BS minus R2B, score over all test tasks: lower bound of the 95% CI >= -5 points.
- K2: own actions per test task of R2BS at least 50% lower than R2B (point estimate of mean(R2BS)/mean(R2B) - 1
  <= -0.50; CI reported).
- K3: R2BS Hidden >= 85 over all windows.
- K4: R2BS minus R1, score over all test tasks > 0 with the 95% CI excluding 0.

Reported without a criterion: everything per window (in particular windows 1-3, where a policy change must be
followed), R2B vs R0 / R1, R2BS vs R2BSn, executor tokens and cost, the window-0 spread over three streams.
A miss is reported as a miss.

## Spend

Task cap 5.00 USD DeepSeek including development runs (ledger run ids `p3x_slb_full_*`). Spent before the
measured runs: 0.342 USD (`p3x_slb_full_dev1` 0.211, `p3x_slb_full_dev1b` 0.131).

## Frozen code

`results/swm3/slb/p3x_slb_full_code/` (275 files). sha256 of its SHA256SUMS:
`6d95ce57bc1ee68231f117b06a282d864eeaf72f00e8b4fc5bd6c036e1954ca0`. sha256 prefixes of the files that matter:
`src/swm2/learner/rulecheck.py` e9c710f1bb87a935, `src/swm2/learner/block.py` 285f9d5899cf2b79,
`src/swm2/core/system.py` 8aac11ccf4967e71, `src/swm2/skills/plugin.py` c206c1dd4a886450,
`src/swm2/core/fakes.py` d35d343ec7486bb5, `experiments/swm3/slb/run.py` ccdd11a3554e48ca,
`experiments/swm3/full/run.sh` cd068374cfd9be61, `experiments/swm3/full/live.sh` b66113e6d087c1b0,
`experiments/swm3/full/analyze.py` 4fdcaeda768153ec. The snapshot includes the other agent's `src/swm2/policy` as
it was at that moment; `policy_learning` is off in every arm.
Tests at the freeze (VM, slb venv): 153 passed, 1 skipped on the targeted set before the guard integration test was
added; that file then 4 passed. The full targeted set is run again after the measured runs and reported.
