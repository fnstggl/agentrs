# p3x_slb_synth: live arm R3P (policy-program ensemble, decisions in code) -- pre-registration

Written 2026-12-14 (UTC) on branch `swm3/synth`, BEFORE any paid executor call of this round. Run ids
`p3x_slb_synth_*`. Background: `results/swm3/synth/RESULTS.md` (offline study on recorded streams: GO).

## What is disclosed up front

* The window-0 test sets of `banking_l2`, `retail_l1` and `banking_l1` were seen in development (rounds 1-5 of
  `p3x_slb_fix*`), and the offline study scored its programs on THESE SAME test requests. The gate constants below
  (40 / 20 cases, 5 programs, re-synthesis every 10 cases) were chosen from that study's learning curve, i.e. with
  knowledge of these test sets. Nothing here is a held-out result. The reserved scenarios (`banking_l3`,
  `retail_l2`, `retail_l3`, `pitch_*`) are not opened or run.
* Executor and proposer are `claude-haiku-5-5`; published leaderboard rows used other models and a method interface
  without tools / skills / code execution: any side-by-side is labelled not comparable.

## The arm (code: `src/swm2/synth/live.py`, wiring in `core/system.py`, launcher `experiments/swm3/synth/run_live.sh`)

`R3P = R2 + l2=false + l3_every=0 + procedures=false + experience_pipeline=false + control.kinds=["skill"] +
skills_auto=true + skills_thick=true + synth=true`: the frozen arm's runtime (controller, automatic skills with
unchanged admission, sandbox and evidence classes) with the rule learner, its guard and its exploration REPLACED by:

1. Suite: every graded serving episode becomes a case (`rulecheck.case_of` via `synth.data._case`: request text
   without the timestamp line, the lookups before the first decision, the decision calls, the score). No category,
   no task id, nothing of the verifier.
2. Synthesis: K = 5 programs (`decide(request) -> decision`), different case orders, proposer = the run's model with
   reasoning on; first at 10 cases, then every 10 graded cases, and earlier (after >= 3 new cases) when fewer than 3
   programs survive or when 3 of the newest cases each refute most programs. Warm start: a member's previous
   program is re-checked (no model call if still consistent) and otherwise repaired from its failing cases (3
   proposals; a cold rewrite, 5 proposals, after two failed repairs). Execution only in `swm2.sandbox`
   (`synth.execbox`). Mechanical rejections: an identifier that occurs in one request only; more than 4 entity
   identifiers (roster / special-case bound; the offline programs name 0-3, the time-blind two-window ones 3-6).
3. Decision, at the executor's first decision call (also when a compiled act skill is about to write):
   the system first completes the facts (every `<x>_id` value in a lookup answer is looked up with the read tool
   whose single required parameter is `<x>_id`; at most 12 calls), then runs the SURVIVING programs (those
   consistent with every graded case so far; at least 3 needed):
   * unanimous, >= 40 graded cases, and the decision's signature (tool + arguments that are not ids / numbers of
     this request) has a full score in the suite -> the system executes the decision, the executor only closes
     (`program-unanimous`). Unanimous but unsupported: executed in serving as the experiment
     (`program-unanimous-trial`), left to the executor at test. Fewer than 40 cases: the executor decides.
     Why 40: offline, single programs give Hidden 72 / FS 86-97 at 40 cases and 93-98 at 70, but 26-66 / 77-89 at
     10-20, below the documents; unanimity of five is the additional filter (99.8 % right when unanimous offline).
   * split -> serving: from 20 cases on, one of the decisions the surviving programs propose is executed -- before
     40 cases the executor's own decision if a program proposes it, otherwise (and always from 40 on) the one
     whose outcome refutes most programs in expectation (n_d x (n - n_d), ties to the plurality); a surviving
     program by construction never proposes a decision that failed on a case it treats alike. Test: plurality,
     row marked `low_conf` (from 40 cases on).
   * fewer than 3 surviving programs, program errors, or the system's call is rejected -> the executor decides.
   The system executes directly (`system:lookup`, `system:decision`), as the frozen arm's guard does; skills are
   neither required nor bypassed (a compiled act skill's write goes through the same guard).
4. Policy change: every new case is checked against all programs; if after a re-synthesis fewer than 3 members are
   consistent (not repairable on the whole segment within the bound) and the segment has >= 30 cases, each member's
   last consistent program P_old is repaired on the cases from its first failure on (P_new) and the split scan
   "P_old before tau, P_new from tau" is evaluated; a zero-failure split in which P_new does not fit the earlier
   part, found by >= 3 members, closes the segment (programs kept in the state) and P_new decides from then on.
5. Rows: `synth.{source, why, final, agreement, n_alive, suite_n, segment_n, support, low_conf, sys_lookups,
   model_agrees, cost_usd, round}`.

## Measurements, in this order

a. Zero-cost loop (`MODE=fakeexec`: scripted `ObedientSLBExecutor` with a fixed default decision, real environment
   and verifier, real proposer): window 0 of banking_l2 and retail_l1, 3 shuffles of the serving order each
   (`p3x_slb_synth_fx_<scenario>_s<seed>`). Question: does test Hidden reach the offline level (97 / 99) when the
   system generates its own experience? Result: see the progress note below (written before the live runs).
b. Live: window 0 of banking_l2, retail_l1, banking_l1; THREE fresh R3P streams per scenario
   (`p3x_slb_synth_<scenario>_w0`), frozen test per stream. Baselines: the frozen rule-based system
   (`p3x_slb_fix6b_code`, R2BS + exploration), NOT re-run: test Hidden banking_l2 71.4 / 42.9 / 74.3, retail_l1
   70.0 / 100.0 / 85.0, banking_l1 50.0; and the plain agent on the same model, one stream per scenario
   (`p3x_slb_synth_r0_<scenario>_w0`; arm P0 = preset R1 with notes off = the configuration of R0, run as a stream
   so that its serving rows exist for the early-window comparison).
   Headline: test Hidden / FS per stream with MIN and mean; decisions by source with scores; knowledge-action gap
   (system chose a program decision that is not the final decision; target 0); serving Hidden by block of 12;
   early window (serving requests 1-36): R3P vs plain, expectation "not worse" (stated as a check, 3 vs 1 streams).
c. Only if ALL three streams reach >= 90 test Hidden on BOTH banking_l2 and retail_l1: the same snapshots continue
   through all remaining windows of the two scenarios (as far as the budget allows; fewer streams are stated).
   Reported per window and overall next to the published rows (banking_l2 Hidden best published 70.4, retail_l1
   80.0), labelled not comparable.

One re-run after a code change is allowed only for an implementation defect that the zero-cost loop or the first
live set exposes; every set is reported. Caps: 1.50 USD per learning stream, 0.30 per test shard; Anthropic total
for this round 25 USD; no DeepSeek call. A refusal is retried in the run (3 attempts per proposer call, resume of
the stream by the launcher); no rewording, no other model.

Later DeepSeek-flash confirmation (not run):
`PROVIDER=deepseek MODEL=ds-flash experiments/swm3/synth/run_live.sh banking_l2 p3x_slb_synth_ds_banking_l2_w0 3 1.00 0.30`

## Progress note 1 (2026-12-14 about 08:55 UTC; before the first live R3P executor call)

Zero-cost loop, results so far (`synth_report.json` in each run directory; proposer cost 0.16-0.30 USD per stream):

| run | serving order | test Hidden | test FS | test decisions `program-unanimous`: n, right | other test decisions |
|---|---|---|---|---|---|
| fx_banking_l2_s1 | shuffle 1 | 91.4 (35) | 94.9 (39) | 69, 100 % | 5 left to the scripted executor (unanimous, unsupported signature): 0 right |
| fx_retail_l1_s1 | shuffle 1 | 100.0 (20) | 87.5 (24) | 41, 100 % | 2 scripted executor: 0; 1 split (plurality): 0 |
| fx_retail_l1_s2 | shuffle 2 | 100.0 (20) | 91.7 (24) | 41, 100 % | 2 scripted executor: 0; 1 split: 1 |
| fx_retail_l1_s3 | shuffle 3 | 100.0 (20) | 87.5 (24) | 38, 100 % | 3 scripted executor: 0; 3 split: 3 |

Serving Hidden by block of 12 reaches 89-100 from the fifth block on in all four streams (blocks 1-4: 0-100, the
scripted default). So with self-generated experience the programs reach the offline level on what they decide
(189 of 189 unanimous test decisions right); what is lost is what the gate hands to the scripted executor, which
knows nothing of the documents -- in the live arm those requests go to the model.

Implementation defect exposed by the loop and fixed before any live call (commit "tool schemas shown to the
proposer ..."): on `fx_banking_l2_s2` / `_s3` (shuffles 2, 3; stopped, rows kept, not counted) the programs wrote a
reason argument under a wrong NAME (`reason_code`), because the scripted executor had never made such a call and the
proposer saw no example; the environment rejected 34-39 of the system's calls per stream and those requests fell to
the scripted default. Change: the proposer is given the environment's own decision-tool schemas (argument names,
enumerations -- what the executor is given too), a program output that does not fit them counts as an error of the
program, and a decision the environment rejected is recorded as a known-wrong decision of that case. The three
retail streams and `fx_banking_l2_s1` ran BEFORE this change (they had no rejected call / none of this kind); banking_l2
is re-run after it with shuffles 2, 3, 4 (`fx2_banking_l2_s*`), reported in the next note.
The live retail_l1 set is started now; banking_l2 and banking_l1 follow when the banking re-run is in.

## Progress note 2 (2026-12-14 about 09:15 UTC): the live arm runs WITHOUT the skills component

The first live attempt (`p3x_slb_synth_retail_l1_w0`, three streams, arm as registered) was stopped by me after 5, 4
and 5 served requests (no synthesis round yet, nothing decided by a program; rows kept, not counted; about 0.03 USD):
on the shared VM (load average above 20, about 1 GB of memory free, other agents' measurements running) the
automatic skill acquisition took up to 6 minutes per served request. Change, made before any counted result: all
live R3P runs use `--no-skills` (run names end in `ns`): arm = R2 runtime without skills + `synth`. Nothing in the
decision path of R3P used a skill (the system's lookups and decision calls are executed directly); what is given
up is the executor's use of gather / act skills for its own calls, which affected effort, not decisions, in the
earlier rounds. The plain baseline has no skills either, so R3P - plain now differs by the program ensemble only.
Admission, sandbox and evidence classes of the skills component are untouched in the code.

## Progress note 3 (2026-12-14 about 09:50 UTC; no live R3P test task has run yet, the live streams are at 40-60 of 79 / 100 served requests)

Zero-cost loop, banking_l2 after the fix (`fx2_banking_l2_s{2,3,4}`, complete): test Hidden 82.9 / 91.4 / 82.9
(MIN 82.9, mean 85.7; with the pre-fix `fx_banking_l2_s1` 91.4: four streams 82.9-91.4), FS 100.0 / 94.9 / 100.0;
`program-unanimous` test decisions 68 + 69 + 64, all right; no rejected system call. Every Hidden miss (6, 3, 6) is
a request on which the ensemble was unanimous but the decision's signature had no full score in the suite, so the
registered gate left it to the scripted executor. In SERVING the same situation is executed as the experiment
(`program-unanimous-trial`): 9 of 9, 7 of 7, 4 of 4 (and 8 of 8 in s1) scored 100 on banking_l2; 1 of 2, 1 of 3 on
retail_l1 (s1, s2; none in s3). Answer to (a): with self-generated experience the programs' unanimous decisions are
as good as offline (390 of 390 right over the seven streams); test Hidden is 100 on retail_l1 and 83-91 on
banking_l2, where the shortfall is the support condition of the gate, not the programs.

Plain agent on the same model (arm P0, one stream): banking_l1 test Hidden 0.0 (16) / FS 92.0 (25); retail_l1 test
Hidden 5.0 (20) / FS 100.0 (24); banking_l2 serving Hidden 8.6 / FS 92.3, its test running.

Registered now, BEFORE any live test result, as a SECONDARY test-only arm (the headline stays the registered gate):
`R3Pb` = the same frozen window-0 snapshots of every live stream, tested with `synth_support_min=0`, i.e. a unanimous
ensemble decides at test whether or not the signature has a full score (`experiments/swm3/synth/retest_live.sh`,
run names `p3x_slb_synth_<scenario>_w0ns_b`). Reason: the loop above, where a request the gate hands back goes
to an executor that follows the documents and Hidden requests are exactly those the documents get wrong (plain
Hidden 0-9). Expected: banking_l2 Hidden up, retail_l1 FS possibly down (serving trials 2 of 5). The continuation
rule (c) is evaluated on the registered arm R3P; if only R3Pb meets it, that is stated and (c) is run with
`synth_support_min=0` as a labelled exploratory continuation, budget permitting.

## Added 2026-12-14 about 10:15 UTC, before its paid calls: FAST LIVE CHECK (development measurement)

At the coordinator's request, a test-only measurement inserted now: the 5-program Haiku ensembles the OFFLINE study
synthesised from the recorded serving cases of the three `fix6` streams of banking_l2 and retail_l1 decide the
window-0 TEST tasks live (real environment and verifier, executor claude-haiku-5-5, each task on a private copy of
a frozen snapshot, learning off): the system completes the lookups, unanimous -> the system carries the decision
out, split -> plurality (row marked low-confidence), program error / no output -> the model decides; no case-count
or support gate (`synth_support_min=0`, n_min 0). Run names `p3x_slb_synth_fast_<scenario>_w0`; snapshots built by
`experiments/swm3/synth/fast_build.py` (an empty R3P system of the scenario holding that stream's five programs --
not the `fix6` snapshot itself, whose rule-learner state would otherwise brief the executor). This is a DEVELOPMENT
measurement on test sets seen before; the programs were scored offline on these very test requests. Reported per
stream: graded Hidden / FS next to the offline prediction and the rule-based system's live score, decisions by
source, and every test task the offline oracle counted right that the environment graded 0. Cap 0.30 USD per shard.

## Progress note 4 (2026-12-14 about 11:50 UTC): defect exposed by the first live set; the one allowed re-run

`p3x_slb_synth_banking_l1_w0ns` (first live set, reported as it is): test Hidden 100.0 / 0.0 / 0.0, FS 100.0 / 92.0 /
92.0. In streams 2 and 3 the LAST served request (position 84 of 84) refuted 5 and 3 of the programs, no
re-synthesis was due before the snapshot, and the frozen system went into the test with 0 and 2 surviving programs:
all 41 test tasks were decided by the model (`no_ensemble`), i.e. the plain agent's score. The block learner has an
end-of-window flush for the same reason; the synthesis arm lacked it. Change (commit "end-of-window synth flush"):
before a window's snapshot, refuted programs are repaired (`live.flush`; no call when all survive). Of the nine live
snapshots only these two had fewer than 3 survivors (banking_l2 5 / 5 / 5, retail_l1 4 / 5 / 5, banking_l1 5 / 0 / 2),
so the re-run is made for banking_l1 only: `p3x_slb_synth_banking_l1_w0nsf` = the three finished systems copied,
flush, new snapshots, frozen test (stream 1 is unchanged by the flush and gives a second test sample). Both sets
are reported. Also found by the fast check and NOT re-run: after a decision the system carried out, the executor's
own closing `finish` is graded too and in 2 of 132 retail tasks contradicted the decision (a refusal payload after
a return the system had made); an option `synth_close` (the system makes the closing call; off in every run of this
round) is in the code for a later measurement.

Infrastructure note (2026-12-14 about 11:50 UTC): commit fa6751709 from `swm3/main` cherry-picked (`AnthropicChat.spend`
reads the cost ledger incrementally instead of re-reading 137 MB per model call; semantics unchanged, no behavioural
effect). Processes started after this point use it (the test phase of `banking_l1_w0nsf`, `banking_l2_w0ns_b`);
runs already under way were not restarted.

## Progress note 5 (2026-12-14 about 12:15 UTC): outcome

Registered headline (R3P, no skills, window 0): banking_l2 test Hidden 94.3 / 88.6 / 94.3, retail_l1 95.0 / 80.0 /
100.0, banking_l1 100.0 / 0.0 / 0.0 (first set) and 100.0 / 100.0 / 93.8 (re-run with the flush). The continuation
bar is NOT met (88.6, 80.0): (c) is not run. R3Pb on banking_l2: 100.0 / 94.3 / 100.0. Fast check: 353 of 354 test
tasks graded as the offline oracle predicted. Two false change points were accepted inside window 0 (retail_l1
stream 2, banking_l1 stream 2); not fixed, not re-run. Full tables: `results/swm3/synth/RESULTS.md`, sections L0-L6.
Spend 8.31 USD.

---

# p3x_slb_synth2: hardened R3P through ALL windows -- pre-registration (2026-12-14, written before any `p3x_slb_synth2_*` call)

New engineer, same branch. Between note 5 and this section the code changed (commits b3a55d240 .. HEAD of this
commit); every development run made for those changes is listed in `results/swm3/synth/RESULTS.md` section L7 with its
numbers, including the abandoned ones. All of them are on window 0 of the three development scenarios or on recorded
streams; nothing of a later window of any scenario was run or opened by me before this section, EXCEPT that the plain
agent's all-window rows of another engineer (`p3x_slb_whole_r0_*`, arm R0) were read for the baseline table
(scores per window only).

## What changed since the registered arm (each with a unit test in `tests/swm2/learner/test_synth_live.py`, 16 tests)

1. Closing call (`synth_close=true`): after a decision the system carried out it makes the closing call itself,
   with the graded payload full-score cases were closed with after a decision; when the executor's own decision went
   through, a closing call whose graded payload differs is held back once.
2. Change points: a split needs, per voting member, an old program consistent before the split, a repair of it
   consistent after the split that does NOT fit the earlier part, a new segment of >= 8 cases and >= 3 failures of
   the old program in it; >= 3 members voting for positions within 8 cases; and no member holding a no-split program
   that adds no more conditions + named entities to its old program than the split programs add. "Old program" =
   the member's anchor = the program the last SNAPSHOT was taken with; for a member without a consistent program
   and without an anchor, its last consistent program (the only case in window 0).
   A change with < 6 old-program failures or < 16 new cases is provisional: confirmed when those are
   reached, reverted when the next 15 cases all fit the old programs (after a revert only the firm evidence --
   6 failures, 16 cases -- is accepted, and that change is final). The change point is considered at every synthesis round (no model call while the evidence is thin), not
   only when fewer than three programs survive.
3. Test decisions: `synth_support_min=0` (unanimity decides without the support condition, the former R3Pb);
   before a window's snapshot `synth_folds=3`: three further candidates, each synthesised without a third of the
   segment's cases and scored on it; the five programs with the best held-out score are kept (a member's score:
   the cases graded since its program was written); a split at test is decided by the vote weighted with these
   scores.
4. Early window: `synth_first=1` (five programs are compiled from the documents after the first served request)
   and `synth_serve_min=10` (in serving a unanimous ensemble decides from 10 graded cases on instead of 40; below 10
   the executor decides as the plain agent does; exploration on splits from 20 cases as before).
5. Skills component ON (the registered arm; `--no-skills` dropped), after the re-check in L7.
6. Proposer budget `synth_budget_case=0.003`: 0.15 USD + 0.003 USD per graded case per stream; beyond it only the
   regular rounds run (one repair attempt per refuted program, only while fewer than three survive) and the
   selection is skipped. Introduced because a replay of the recorded two-window stream spent 0.31 USD in the 19 cases after
   the policy change; it bounds the run inside the 30 USD budget. It can cost accuracy in later windows; where a stream
   was over the budget is reported (`round.lean`).

## The measurement

Arm (launcher `experiments/swm3/synth/run_live.sh`, `SYNTH_EXTRA="+synth_close=true+synth_support_min=0+synth_folds=3+
synth_first=1+synth_serve_min=10+synth_budget_case=0.003"`): `R3P = R2 + l2=false + l3_every=0 + procedures=false +
experience_pipeline=false + control.kinds=["skill"] + skills_auto=true + skills_thick=true + synth=true` + the above.
Executor and proposer `claude-haiku-5-5`.

* `p3x_slb_synth2_banking_l2`: windows 0-4, THREE fresh streams (500 served requests each), then the test set of
  every window on a private copy of that window's snapshot (387 test tasks per stream).
* `p3x_slb_synth2_retail_l1`: windows 0-5, THREE fresh streams (720 served requests each), 384 test tasks per stream.
Order: banking_l2 learning (3 streams), its tests (4 shards), retail_l1 learning, its tests (launcher `experiments/swm3/synth/run_synth2.sh`). No code change after the
first call; an API failure resumes the stream from its checkpoint (launcher, 5 attempts) or the test shard (rows
already written are kept); nothing else is re-run. Caps: 3.00 USD per banking stream, 3.70 per retail stream, 0.75 /
0.55 per test shard (4 shards). A stream that reaches its cap stops there; the windows it completed are tested and reported,
the missing ones are stated. Every abandoned run is listed.

Reported (script `experiments/swm3/synth/report_synth2.py`, written before the run), per window and overall:
* test Hidden / FS per stream with MIN and mean. OVERALL = the benchmark's setting score (docs/protocol.md): mean
  reward x 100 over ALL test tasks of the scenario of one category, i.e. windows pooled by task, per stream.
* test decisions by source (program-unanimous / program-split / model with the reason) and their accuracy;
* change points accepted: stream position of the split against the true window boundaries (banking_l2 after 100,
  200, 300, 400; retail_l1 from the rows), provisional / confirmed / reverted;
* serving curve (Hidden / FS by block of 20 and by window; first 36 requests of each window);
* cost per task from the cost ledger, split executor (+ skills) / proposer.
Next to it: plain Haiku on all windows (`p3x_slb_whole_r0_banking_l2`, `_retail_l1`, arm R0, one stream, reused, not
re-run) and the published leaderboard rows (best learning method per model; the rows named in the task: DeepSeek V4.1
Flash + Prime, banking_l2 Hidden 70.4, retail_l1 80.0; the highest published non-Oracle rows are banking_l2 89.2 and
retail_l1 100.0, GLM-5.3 + CH) -- labelled NOT comparable: other models, and our system executes code and tools the
official method interface does not allow.
Check registered with it (item 4): served requests 1-36 of window 0, R3P per stream against the plain stream of
`p3x_slb_synth_r0_<scenario>_w0` (arm P0); expectation "not below"; one plain stream, so differences of one or two
requests are not separated from noise.

## What is disclosed

* Window-0 test sets of both scenarios were seen in development, and all constants (8 / 3 / 6 / 16 / 15 cases,
  3 folds, serve_min 10) were chosen on window-0 data and on ONE recorded two-window banking_l2 stream of another
  system (DeepSeek executor). Windows 1+ of banking_l2 as a LIVE R3P stream and windows 1-5 of retail_l1 in any form
  are new to this system; their test sets are new to me. Nothing here is a held-out scenario.
* Anchors are set when the runner takes a snapshot, and the runner takes snapshots at the end of each window's
  serving stream (before that window's test). The system is never told a boundary position and finds the split by
  the scan, but "measure change from the last snapshot" is a prior that coincides with the benchmark's window
  structure. A method under the official interface can observe the same moment (its test episodes); still, this is
  help from the protocol, not from the data.
* The change-point rule has been exercised on exactly one real change (the recorded replay, L7) and has never been
  run live across a boundary. The parsimony measure (count of `if` / `elif` lines + named entity ids) is crude.
* The budget rule (item 6) and the skills component (30 + 79 served requests with it) are the least tested parts.

Launch note (2026-12-14 13:36 UTC): the first invocation of `run_synth2.sh` (at 0e9e664a1) stopped in the launcher's
own name check (`run_live.sh` accepted only `p3x_slb_synth_*`) before any plan, system or model call (0 USD, no
file written). The check now also accepts `p3x_slb_synth2_*`; nothing else changed. Relaunched from the commit
carrying this note.

Progress note (2026-12-14 13:45 UTC): `run_synth2.sh` running since 13:37 UTC at 7b9e2fb28 (banking_l2 streams at
request 8 of 500; retail_l1 follows). Development spend of this round before the launch: 3.65 USD (RESULTS.md L7).
If the session that started it ends: re-invoke `experiments/swm3/synth/run_synth2.sh` (it resumes streams from their
checkpoints and keeps written test rows; work dirs `_runs/p3x_slb_synth2_*`), then
`python experiments/swm3/synth/report_synth2.py banking_l2 results/swm3/slb/p3x_slb_synth2_banking_l2 --plain
/Users/beckettzahedi/Projects/agentrs-swm3-slbfix/swm/results/swm3/slb/p3x_slb_whole_r0_banking_l2 --p0
results/swm3/slb/p3x_slb_synth_r0_banking_l2_w0` (same for retail_l1) and write section L8 of RESULTS.md. No code
change is allowed in between.

Outcome note (2026-12-14 about 19:00 UTC): the run ended INCOMPLETE. banking_l2: streams 2 and 3 complete (pooled
test Hidden 100.0 / 99.5, FS 100 / 100); stream 1 stopped at request 321 of 500 on a refusal that persisted through
5 restarts (windows 0-2 tested: Hidden 94.3 / 100 / 8.3). retail_l1: all three streams stopped at the 3.70 USD cap
after 248 / 368 / 161 of 720 requests; the budget rule of item 6 did not bound the spend. No code was changed after
the launch, nothing was re-run; stream 1 of banking_l2 was resumed once more by re-invoking the launcher. Two
defects found and not fixed: flush re-runs on resume (resets anchors); see RESULTS.md L8. Round spend 24.55 USD.

---

# p3x_slb_synth3: re-measurement after the fixes of RESULTS.md L9 -- pre-registration (2026-12-14 about 22:10 UTC, written before any paid call of `p3x_slb_synth3_retail_l1_*` / `p3x_slb_synth3_banking_l2_*`)

Fourth engineer, same branch. I launch and report; I did not write the fixes. Code: commit af24b1f2a (= 4a0ea2b3a,
the L9 code, plus a launcher-only change: `run_live.sh` can run from a frozen snapshot and logs resumes; `src/` and
`tests/` are identical to 4a0ea2b3a). Frozen snapshot `results/swm3/slb/p3x_slb_synth3_code` (355 files, made by
`experiments/swm3/full/snapshot.sh`; sha256 of its `SHA256SUMS`:
87f8ac2c460193b6401e8c465d739b840d661bd511f2ba324b3a2be673afc7a9); `run.py` and `src` are taken from it and the sums
are checked before every invocation. No code change after the first paid call.

Paid calls under run ids beginning `p3x_slb_synth3_` already exist: the offline replays of L9 (`p3x_slb_synth3_rep_*`,
`p3x_slb_synth3_stream_*`, 5.11 USD, proposer only, recorded cases). They are not part of this measurement and share
no ledger cap with it. One zero-cost plumbing run was made from the snapshot before this note (`MODE=fake`, no model:
`p3x_slb_synth3_fakedry`, retail_l1 window 0, one stream; 79 served, 44 test rows, scores meaningless).

## Scope

* `p3x_slb_synth3_retail_l1`: windows 0-5, THREE fresh streams (720 served requests each), then each window's test
  set on a private copy of that window's snapshot (384 test tasks per stream).
* `p3x_slb_synth3_banking_l2`: windows 0-4, ONE fresh stream (500 served requests), then its window tests (387 tasks).
* Only these two scenarios. Held-out scenarios are neither opened nor run.

Arm: the registered arm of `p3x_slb_synth2` (`R3P = R2 + l2=false + l3_every=0 + procedures=false +
experience_pipeline=false + control.kinds=["skill"] + skills_auto=true + skills_thick=true + synth=true`) with
`+synth_close=true+synth_support_min=0+synth_folds=3+synth_first=1+synth_serve_min=10+synth_budget_case=0.003+synth_show_chars=150000+synth_budget_window=0.50`
exactly as in `experiments/swm3/synth/run_synth3.sh`. Executor and proposer `claude-haiku-5-5`. No threshold is tuned
to a known number of this run; none is changed after launch.

Order (launcher): retail_l1 learning (3 streams at once), its tests (4 shards), banking_l2 learning (1 stream), its
tests (4 shards). At most 3 learning streams or 4 test processes at once; memory watchdog of `run_live.sh` on.

API failures: a stream resumes from its checkpoint (launcher, 5 attempts per invocation; a re-invocation of the
launcher resumes again); test shards keep written rows. This is the FIRST live exercise of the resume fix (L9.1):
every resume is logged (`/tmp/<run>/RESUMES`, the per-attempt `.out` files, copied into the run directory) and
reported with the stream position. A refusal that persists through restarts is recorded and NOT worked around (no
rewording, no model fallback). Nothing else is re-run.

Caps (launcher, unchanged; checked before launch against the L9.5 estimate and the ledger of `p3x_slb_synth2`):
* retail stream 4.20 USD: proposer expected 2.3-2.8, bound 6 x 0.50 = 3.00 by the window budget; executor in serving
  0.0010 USD per request in the earlier run (0.252 / 248, 0.358 / 368, 0.143 / 161) x 720 = about 0.72; skills about
  0.002. Expected 3.0-3.5, 3.7 at the budget bound: the cap is not clearly too tight; kept.
* banking stream 3.00 USD: proposer expected 1.1-1.8 (bound 5 x 0.50 = 2.50), executor about 0.35 (0.324-0.346 per
  500 requests earlier). Expected 1.5-2.2; 2.85 only if the window budget is exhausted in every window. Kept.
* test shards 4 x 0.55 (retail) and 4 x 0.75 (banking); earlier use: 0.07 and 0.19 per shard for three streams.
* Sum of the caps 20.8 USD; task limit 22 USD (Anthropic). Expected 12-14.
A stream that reaches its cap stops there and is reported as a result (how far it got; its completed windows are
tested); caps are NOT raised mid-run.

## Disclosed

(a) The four fixes (safe resume; repair prompts with failing cases + bounded sample, and the per-window budget; the
    change-vote rule; stale-ensemble voting at test) were fitted and checked on recorded streams of these SAME two
    scenarios (`p3x_slb_synth2_*`, L9); the change-vote rule has been changed five times on those streams, and
    `synth_show_chars=150000` and `synth_budget_window=0.50` were chosen after seeing replay rows on them. The run
    measures them on fresh streams of the same scenarios, not on new scenarios.
(b) The window test sets of both scenarios have been seen by earlier runs of predecessors of this code: window 0 of
    both in development (L1-L7), banking_l2 windows 0-4 and retail_l1 windows 0-2 by `p3x_slb_synth2`. retail_l1
    windows 3-5 have not been run by any R3P system; only their plain-agent scores per window were read.
    Nothing here is held out.
(c) The per-window proposer budget can REFUSE repair calls (then the last consistent ensemble of the segment keeps
    deciding, rows marked stale, or the model decides). What that costs in accuracy has never been measured; it is
    one of the things this run measures. Refused calls are counted per window and stream.
(d) Still true from the earlier section: anchors are set at the runner's snapshots, i.e. at window ends (a prior
    from the protocol); the system executes code and tools the official method interface does not allow.
(e) Not exercised before: the stale ensemble at test (unit test only), dispersed votes with a common position (unit
    test only), a live resume, window 0 under the present code with a proposer, retail windows 2-5 in any form.

## Read-outs (primary first)

1. Per stream: pooled Hidden and FS over ALL test tasks of the scenario (the benchmark's setting score), with MIN
   and mean over streams (retail_l1: three streams; banking_l2: this one stream, and next to it, labelled as a
   different code version, the two complete `p3x_slb_synth2` streams). A stream without all windows has no setting
   score; its windows are reported and it counts as incomplete.
2. Per window Hidden / FS per stream.
3. Test decisions by source (program-unanimous / program-split / stale ensemble / model, with the reason) and
   their accuracy.
4. Change points accepted against the true window boundaries (delay in cases, split position), false splits
   (accepted with no boundary within the evidence), provisional / confirmed / reverted.
5. Repair calls refused by the window budget, per stream and window; decisions served while stale.
6. Resumes: stream, position, and whether the decisions and change points around them look consistent (no second
   flush of a finished window, anchors unchanged, no jump in old-program failure counts).
7. Serving curve (Hidden / FS by window, first 36 requests of each window, blocks of 20).
8. Cost per task from the ledger, split executor + skills / proposer; total USD.
Script: `experiments/swm3/synth/report_synth2.py` (unchanged) for 1-4, 7, 8; a supplement for the stale / refused /
resume read-outs and the comparison table is written AFTER the run (it reads row files, logs and the ledger only,
and is not part of the measured code); everything is recomputable from the row files.

Next to it, none re-run: plain Haiku on all windows (`p3x_slb_whole_r0_banking_l2`, `_retail_l1`, arm R0, one
stream, another engineer's rows: pooled banking_l2 Hidden 15.1); the `p3x_slb_synth2` streams; published leaderboard
rows (`ext/ServeLearnBench/docs/leaderboard.csv`): the best published non-Oracle row per scenario (banking_l2 Hidden
89.2, retail_l1 Hidden 100.0) and the DeepSeek V4.1 Flash rows (best 70.4 and 80.0) -- NOT comparable: other
models, and our system executes code and tools the official method interface does not allow.

No success threshold is registered. What would count against the fixes: a stream that loses a window after a
resume; a retail stream stopped by its cap; a boundary never accepted or a split accepted inside a window; stale or
budget-refused decisions with accuracy clearly below the program-unanimous ones.

Launch note (p3x_slb_synth3): the section above was committed as c4f4469d0 at 22:05 UTC (the "about 22:10" in its
title is a few minutes late; the commit time is the record) and `experiments/swm3/synth/run_synth3.sh` was started
at 2026-12-14 22:05:55 UTC from that commit with `SWM_CODE=results/swm3/slb/p3x_slb_synth3_code`; first paid call
22:07 UTC (three retail_l1 streams, `resumed=False`). If the session that started it ends: re-invoke
`experiments/swm3/synth/run_synth3.sh` (streams resume from their checkpoints, written test rows are kept; work dirs
`_runs/p3x_slb_synth3_*`; logs `/tmp/p3x_slb_synth3_*`, resumes in `/tmp/<run>/RESUMES`), then
`python experiments/swm3/synth/report_synth2.py retail_l1 results/swm3/slb/p3x_slb_synth3_retail_l1 --plain
/Users/beckettzahedi/Projects/agentrs-swm3-slbfix/swm/results/swm3/slb/p3x_slb_whole_r0_retail_l1 --p0
results/swm3/slb/p3x_slb_synth_r0_retail_l1_w0` (same for banking_l2). No code change in between; caps are not raised.
