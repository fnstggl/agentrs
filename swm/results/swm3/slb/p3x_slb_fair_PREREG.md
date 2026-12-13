# Pre-registration: fair comparison of the repaired code on `banking_l1` (`p3x_slb_fair_*`)

Written 2026-12-12 (about 21:05 UTC), before any paid call of this task. Worktree `agentrs-swm3/swm`, branch
`swm3/main`, HEAD e09654871; `src/` and `tests/` unchanged by this task (measurement only). New files: the launcher
and analysis scripts in `experiments/swm3/fair/` and this document. Nothing is committed.

## What this is and what it is not

A measurement of four arms that differ only in (a) the form of what the block learner writes and (b) whether thick
skills are on, on ServeLearnBench `banking_l1`, all 4 windows (336 serving tasks in the official order; 178 frozen
test tasks: 41 / 47 / 42 / 48), two fresh learning streams per arm. No other scenario is opened.

It is NOT a test on unseen data, and it is not comparable with the official leaderboard (audit-3 F5: extra tools,
skills, executor reasoning off).

### Honest status of the test sets and of the code

- **All four windows' test sets have been seen by earlier runs of predecessors of this code.** `p3x_slb_full_m1` and
  `_m2` ran R2B / R2BS (and m1 also R0, R1, R2BSn) on the test sets of windows 0-3; windows 0-1 were additionally
  seen by `p3x_slb_full_dev1` / `dev1b`, window 0 by `p3x_slb_full_m3`, `p3x_slb_block_*`, `p3x_slb_thick_*`,
  `p3x_slb_skills_*`, `p3x_slb_policy_*`. The design of the rulebook, the rule check, the guard and the learner
  instructions was made with those results in view.
- **The repairs were developed against banking_l1 results.** Audit round 3 (`results/swm3/audit3/FINDINGS.md`)
  examined `p3x_slb_full_m1/m2/m3`, found the rows genuine (no grader leakage, no test contamination, statistics
  reproduce) and made three corrections: F1 the notes baseline R1 was not a fair comparator (one episode per call,
  non-reasoning learner, 400 output tokens, executor shown the tail of a 230k-character file) -- "structured beats
  notes" was unsupported; F2 wrong rules were classed settled in both R2B streams (`recheck` never re-applied the
  write requirements: m1 R9, test task w3t024 scored 0; `since_t` erased contradicting evidence: m2 R7, threshold
  7800 vs true 8000), so R2BS - R2B was partly stream luck; F3 "own actions" is neither executor effort nor
  environment load (executor tool calls -49%, environment actions +93%). Further: F4 scenario-shaped learner
  instructions, F6d-h weaknesses of the check and the guard, F7 test-phase feedback isolation. Commit e09654871
  repairs these (rule check, `since_t`, guard, test-phase isolation, neutral learner instructions, the effort
  columns `exec_tool_calls` / `env_actions` / `env_steps`) and adds the fair notes arms R1B / R1BS. The repairs were
  written knowing which banking_l1 rules and test tasks had failed. I did not review the repair diff or re-run the
  test suite for this task; the commit message reports "VM targeted suite: 193 passed, 1 skipped, 2 xfailed".
- **A development smoke run of exactly this code exists**: `p3x_slb_fix_smoke_w0` (code `p3x_slb_fix_code`,
  byte-identical in `src/` and all pre-existing `experiments/swm3/` files to the snapshot measured here), window 0
  only, one stream each of R1B and R2BS, 84 serving + 41 test tasks, 0.243 USD. Its numbers (not a result):
  R1B 68.75 / 92.0 (Hidden / FS), R2BS 100 / 100; executor tool calls 4.44 vs 3.12, environment actions 4.44 vs
  11.90, executor cost per test task 0.00029 vs 0.00030 USD, learner cost 0.067 vs 0.078 USD. No code was changed
  after the smoke run. R1BS and the repaired R2B have never made a model call; R1B and R2BS have never run windows
  1-3 in the repaired code.
- A fake-mode dry run of this task (`p3x_slb_fair_fake_dry`: scripted executor and learners, no key, no API call, no
  ledger row; windows 0-1, 14 serving + 4 test tasks per window) showed that all four arm specifications learn,
  snapshot and test with exit 0 from the frozen snapshot (32 ok test rows; skill calls only in R1BS and R2BS).

Every measured stream is a fresh learning stream; nothing is carried over from any earlier run.

## Arms (definitions copied unchanged from `experiments/swm3/full/run.sh`)

B = `R2+l2_block=12+l2_block_max_turns=8+l2_block_max_tool_calls=30+procedures=false+control.kinds=[constraint,pitfall,map_route,fact,prediction,source_hint,skill]`

| arm | spec | what |
|---|---|---|
| R1B | `B+l2_block_mode=notes+skills=none` | fair notes: the SAME reasoning learner, model, settings, blocks of 12 and material; one tool `notes_write(text)` replacing one free-text document (<= 900 tokens) shown at turn 0 under the same header; no machine check, no recheck, no guard |
| R1BS | `B+l2_block_mode=notes+skills_auto=true+skills_thick=true` | R1B + thick skills, no guard |
| R2B | `B+skills=none` | machine-checked rulebook |
| R2BS | `B+skills_auto=true+skills_thick=true+rules_guard=true` | R2B + thick skills + rule guard |

Model `ds-flash`; executor thinking off (4096 output tokens per call); block learner `--learner-thinking
--learner-max-tokens 32000`. R0 (plain agent) is NOT re-run: cited from `p3x_slb_full_m1/full_report.txt`
(R0 Hidden 1.19, FS 92.55, all 49.44, one pass, predecessor runner columns).

Note on confounds that are part of the arm definitions and not removed here: R2BS differs from R2B by skills AND the
guard; R1BS differs from R1B by skills only (no guard exists for notes). Each arm has its OWN learning streams, so
every between-arm difference contains between-stream variation of the learner.

## Runs

| run id | stream | learning arms | tested arms |
|---|---|---|---|
| `p3x_slb_fair_s1` | s1 | R1B, R2B, R1BS, R2BS (windows 0,1,2,3, official order) | the same four, per window on that window's frozen snapshot |
| `p3x_slb_fair_s2` | s2 | the same | the same |

Launcher `experiments/swm3/fair/all.sh <code> s1|s2|report` -> `fair/run.sh` -> `full/live.sh` (key from the
credentials note, exported, never on a command line or printed; snapshot SHA256SUMS checked before every
invocation). Differences from `full/run.sh` are runner plumbing only: at most two `run.py` processes at a time (the
VM, 4 CPU / 4 GB, is shared with another agent's `p3x_slb_gen_*` runs): learning streams in pairs (R1B + R2B, then
R1BS + R2BS), tests in 2 shards; per-arm caps and a budget gate; VM memory / disk gates before each phase
(>= 1000 MB available memory; >= 2600 MB free disk before a learning pair, >= 1200 MB before tests; waits up to
3 h); a stream stopped by its cap does not cancel the tests of the windows whose snapshots exist; after the learning
phase the live system roots on the VM are removed, and when all 712 test rows of a stream directory are `ok` the
final snapshots are archived (`run.py archive` -> `<out>/systems/`) and the VM work directory removed (disk). s1
runs to the end (tests included) before s2 starts.

## Re-run rule

Infrastructure failures only: an episode whose executor call failed (row status `error`) is re-run by the runner's
resume (serving: the stream stops at that task and resumes from its checkpoint, up to 8 launches; tests: the second
pass re-runs `error` rows, up to 4 double passes); a block session that ends with a model error is retried once
inside the system (existing behaviour). A stage interrupted by the VM, the network or the host is resumed by the
same command. NOTHING else is re-run. If a write-refusal loop, a rulebook / notes token-budget overflow, a learner
that stops writing, a guard loop, a cap that stops a stream, or anything similar makes a stream degenerate, it is
reported as a result with its evidence; nothing is patched and nothing is re-measured.

## Metrics

Per test task (rows of `run.py`): score (x100; Hidden, Fully Specified, all), executor tool calls
(`exec_tool_calls`; a skill call counts once), environment actions (`env_actions`; all of them, also inside skills
and probes), executor turns, executor prompt tokens, executor cost (USD). Per stream: learner cost per serving
task = all `learner*` usage of the stream's serving rows (+ block flushes) / number of served tasks (ledger rows of
the learn run id with purpose other than `act` as a cross-check). TOTAL cost per task = executor cost of the test
task + the stream's learner cost per serving task (learner amortised over the serving tasks; a deployed system
would pay the learner once per served task). Also reported: serving-phase executor + learner cost per served task.

Pooling: an arm's value on a test task = the mean over its two streams. Paired differences per test task,
percentile bootstrap 95% CI over tasks, 10,000 resamples, seed 20261212; relative changes as ratio of means - 1 with
the same bootstrap. **Only 2 streams per arm**: the bootstrap resamples tasks, not streams, so the intervals do NOT
contain between-stream variance; a two-stream sample cannot estimate it. Every interval is therefore reported next
to the per-stream values: the arm means per stream and the four single-stream contrasts (s1-s1, s1-s2, s2-s1,
s2-s2; stream labels are arbitrary). A conclusion whose sign differs among the four single-stream contrasts is
reported as not established, whatever the task-bootstrap interval says. For total cost the learner term is a
per-stream constant: its task-bootstrap interval carries only the executor part.

## Questions and directional hypotheses

No pass / fail thresholds. The estimates are reported whatever they are; a hypothesis that fails is reported as
failed. What I know when writing them: the predecessor results (R2B 98.0, R2BS 100.0 pooled, before the repairs and
with the audit's caveats) and the one-stream window-0 smoke above.

- **Q1 - does the machine-checked rulebook beat fair notes?** R2B - R1B, score (all, Hidden, FS).
  H1: positive (driven by Hidden). Basis: smoke R1B Hidden 68.75 in window 0; no R1B data exist for windows 1-3,
  where a policy change must be followed -- direction there unknown.
- **Q2 - do skills make it cheaper without hurting?** R2BS - R2B and R1BS - R1B: score, executor tool calls,
  executor turns, executor prompt tokens, executor cost, environment actions.
  H2a: executor tool calls, turns, prompt tokens and executor cost LOWER with skills in both pairs.
  H2b: environment actions HIGHER with skills in both pairs (audit F3: about +93% in the predecessor).
  H2c: score difference not negative (R2BS - R2B >= 0 expected, because of the guard and F2's history; R1BS - R1B
  about 0, no data). "Hurting" is read from the estimate, its interval and the per-stream contrasts.
  Caution stated now: the smoke showed executor COST about equal (0.00030 vs 0.00029 per test task, R2BS vs R1B),
  so the cost part of H2a is the weakest.
- **Q3 - does the full system beat fair notes?** R2BS - R1B: score and total cost per task.
  H3a: score positive. H3b: total cost per task NOT lower for R2BS -- expected about equal or somewhat higher
  (smoke: learner cost per served task 0.00093 vs 0.00080 USD, executor cost equal); no directional claim of a
  saving is made.

Also reported, without hypotheses: everything per window (Hidden / FS per arm, pooled and per stream; score
contrasts per window), per-stream rulebook classes (settled / tentative / contradicted), refused writes by class
(check refusals, `since_t` refusals, token budget, session write budget), `since_t` requests / acceptances /
refusals and erased requests, automatic demotions (also of settled rules), guard fires and overrides (serving and
test), sessions without a write / retried / not ending `final`, served-task and test-task `finished` rates and stop
reasons, skill library state, row status counts, ledger spend per run id.

## Budget

Task cap 4.00 USD DeepSeek (ledger `/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl`, run ids
`p3x_slb_fair_*`); gate at 3.97 (caps are checked every 10 calls). No Anthropic spend. `PROVIDER_CAPS` untouched.
Expected from the predecessor and the smoke: a full stream about 0.37-0.46 USD (R2B 0.43-0.46, R2BS 0.37-0.39; R1B
and R1BS unknown, guessed 0.42 and 0.37), tests about 0.25 per stream directory: about 1.9 per stage, 3.8 in
total. This is tight; the budget may not cover everything.

- s1 caps (fixed): learning R1B 0.52, R2B 0.54, R1BS 0.48, R2BS 0.48; tests 0.17 per shard x 2.
- s2 caps (`experiments/swm3/fair/caps.py`, computed once from the ledger after s1): remaining = 3.97 - spent;
  test reserve = 1.25 x s1's test spend; learning pool = remaining - reserve. If pool >= 1.03 x s1's learning
  total, each arm gets pool x (its s1 cost / s1 learning total). Otherwise arms are funded in the order R1B, R2B,
  R2BS, R1BS (Q1 first, then Q3, then the rest of Q2) at 1.06 x their s1 cost while the pool lasts; an arm that
  cannot get 1.0 x its s1 cost is not started in s2 and is reported as missing (its questions then rest on one
  stream for that arm).
- A stream stopped by its cap is a result (re-run rule above): its completed windows are tested and reported, the
  rest is reported as missing; pooled contrasts then use, per task, the streams that have the task.

## Frozen code

`results/swm3/slb/p3x_slb_fair_code/` (`experiments/swm3/full/snapshot.sh`; 285 files; `GIT_HEAD` e09654871).
sha256 of its `SHA256SUMS`: `50ea883232f4a891c62cc9e02a7ce7eb379be888f8116bbdb1b3c3aad742b8b3`.
Its `SHA256SUMS` minus the four `experiments/swm3/fair/` lines is identical to the `SHA256SUMS` of
`p3x_slb_fix_code` (the smoke run's code). sha256 prefixes:

| file | sha256 prefix |
|---|---|
| `experiments/swm3/fair/run.sh` | b2d9a6a43003f4e2 |
| `experiments/swm3/fair/all.sh` | 1921b85f079aff8c |
| `experiments/swm3/fair/caps.py` | 0896ff02d8c4a719 |
| `experiments/swm3/fair/analyze.py` | dec1b72b6a4e302d |
| `experiments/swm3/slb/run.py` | c83e5fdbdcc73c78 |
| `experiments/swm3/full/live.sh` | b66113e6d087c1b0 |
| `experiments/swm3/full/run.sh` | d1a77a2efc1475b2 |
| `src/swm2/learner/rulecheck.py` | 0fcab08916ec3a6a |
| `src/swm2/learner/block.py` | 8339ad9e29ab79fd |
| `src/swm2/learner/notes_block.py` | 78be5f1e5b444ddc |
| `src/swm2/core/system.py` | a97cbaf9802311de |
| `src/swm2/skills/plugin.py` | c206c1dd4a886450 |

The measured runs execute the snapshot's `run.py` with the snapshot's `src` first on the path; `fair/run.sh` and
`fair/all.sh` refuse to start if the working-tree launcher files differ from the snapshot's copies. The analysis is
the snapshot's `experiments/swm3/fair/analyze.py` (checked on the smoke rows before the freeze: it reproduces the
smoke summary's R2BS - R1B score difference 17.07 [7.32, 29.27]). If the analysis script turns out to have a defect,
the fix is made in the working tree, described under deviations, and the frozen script's output is kept.

## Deviations (appended after the freeze; the text above is unchanged, sha256 af40e909022bc548 at launch)

### D1 - scope cut to ONE stream per arm (2026-12-13T02:55:29Z, during s1's learning phase: R1B and R2B streams finished, R1BS and R2BS in window 3; no test row existed)

Instruction relayed by the coordinating agent as coming from the user: finish stream s1 (all four arms: learning,
tests, analysis) and stop; stream s2 is NOT started. Reason given: faster, less redundant tests. No result of this
task had been looked at when the cut was made (s1 had no test row; of the serving logs only the first rows and the last
line of each stream had been read, to confirm start and progress). Consequences:
- one fresh learning stream per arm; there is NO between-stream spread and no single-stream contrasts to compare;
- the paired bootstrap intervals over tasks remain the only uncertainty statement, and they do not contain learner
  / stream variance: every contrast is one draw of each arm's learning stream (audit-3 F2 showed that a single
  stream's rulebook can differ by luck); the rule "sign differs among single-stream contrasts -> not established"
  cannot be applied, so no contrast can be called established across streams;
- the s2 cap rule (`caps.py`) is unused; expected spend about 1.9 USD of the 4.00 cap.
Everything else (arms, metrics, questions, hypotheses, re-run rule, frozen code) is unchanged.

### D2 - observations recorded after the run (2026-12-13, no re-run, nothing patched)

- Runner behaviour on resume (not anticipated in the text above): when a stream is resumed after an executor API
  error, `run.py learn` passes the already-finished windows again and calls `flush_block()` there, so the pending
  partial block is given to the learner out of schedule. R2B (2 executor errors, window 3, positions 40 and 65):
  extra sessions over 3 and over 1 episodes, 30 sessions instead of 28; in addition its block 24 (window 3) ended
  with a model error after the in-system retry (`IncompleteRead`) and wrote nothing. R1BS (1 executor error, window
  3, position 77): one extra session over 4 episodes, 29 sessions. The snapshots of windows 0-2 were not affected
  (digests unchanged in the logs); the window-3 snapshots of R2B and R1BS come from streams whose last window had
  irregular blocks. R1B and R2BS had no resume. Reported as a property of this measurement.
- The task-bootstrap of the frozen `analyze.py` took several minutes; its output is
  `p3x_slb_fair_report.txt` / `.json`, unchanged. `caps.py` and the s2 branch of `all.sh` were never executed.
- `run.py archive` wrote 592 MB of final-snapshot archives to `p3x_slb_fair_s1/systems/` (untracked).
