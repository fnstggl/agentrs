# Pre-registration: fast test of the block-learner fix (`p3x_slb_fix2_*`)

Written 2026-12-13 about 14:30 UTC, before any paid executor call of this configuration (worktree
`agentrs-swm3-slbfix`, branch `swm3/slbfix`; the learner had made paid calls only in the offline replay
`p3x_slb_fix2_replay_*`, whose banking_l2 run was still in progress and whose report had not been read).

One paragraph. Question: with the fix (no silent empty session: an exhausted reply is logged and repeated as a forced
continuation; one bounded sub-session per request type with a mechanical pre-analysis; derived `a+b`/`a-b` and
request-referenced nested facts in the rule check; a contradicted rule withheld from the executor and repaired or
retired in the next session; in learning runs one untried decision named for situations in which everything scored
0), does the small model learn on the two scenarios on which the frozen configuration did not
(`p3x_slb_gen_*`: banking_l2 Hidden 20-28, retail_l1 Hidden 0)? Runs: window 0 ONLY of `banking_l2` (100 serving,
74 test tasks) and of `retail_l1` (79 serving, 44 test tasks), ds-flash, executor thinking off, block learner
thinking on (effort high) with 16,000 tokens per call, block 12, rulebook / notes budget 1,400 tokens; arms
`R2BS` = `R2+l2_block=12+...+l2_block_focus=true+l2_block_tokens=1400+skills_auto+skills_thick+rules_guard` and
`R1B` = the same sessions, material, pre-analysis and exhausted-reply handling writing free-text notes
(`l2_block_mode=notes`, no skills, no machine check, no repair/retire, no exploration lines); one learning stream
per arm per scenario, then the frozen window-0 test of both arms on the same tasks (the exploration lines are not
shown at test). Launcher `experiments/swm3/slbfix/run.sh`, code snapshot `results/swm3/slb/p3x_slb_fix2_code`.
Reported: Hidden / Fully Specified at test per arm, serving Hidden by block of 12, sessions (exhausted, forced,
writing), rule classes, executor tool calls, cost. Reference target: Hidden >= 85 at test (the K3 bar of the
generalisation prereg) with Fully Specified not below R1B; with one window and one stream per arm this is a
development measurement, not a confirmation -- a pass would have to be repeated on all windows before it is
claimed. A miss is diagnosed from the session records (is the reasoning still exhausted, are the right
features available, was the situation explored, was a right rule written but not followed); the diagnosis is the
deliverable. One rerun of a scenario after a code change is allowed if the first run exposes a defect of the
implementation (stated with the result); nothing is tuned on test tasks. Caps: learning 0.55 USD per arm
(banking_l2) / 0.45 (retail_l1), tests 0.15 / 0.12; total for this task 3.00 USD DeepSeek including the replay.
Only banking_l1, banking_l2, retail_l1 are touched; `SLBDev` refuses the held-out scenarios.

## Second iteration on retail_l1 (written 2026-12-13 after reading both window-0 results, before the rerun)

Results of the first runs: banking_l2 R2BS Hidden 82.9 / FS 100 (R1B 54.3 / 92.3); retail_l1 R2BS Hidden 20.0 /
FS 100 (R1B 20.0 / 87.5). On retail the 16 failing hidden test tasks are one situation (item swap on a pending
order with a split payment): the executor repeated the documented decision 14 of 17 times in serving and the
exploration list offered only a decision that had scored elsewhere and was not applicable (cancel), twice (a
duplicate line). This is a DESIGN change, not a defect repair, and is reported as a second development iteration:
(a) exploration candidates also come from the documents -- the unused codes of the list a decision argument's
known values belong to; (b) a suggestion shown in its situation and not taken twice is skipped; (c) no duplicate
lines; (d) the briefing explains the nested field names. Rerun: retail_l1 window 0 only, same arms, same caps,
name `p3x_slb_fix2_retail_l1_w0b`, snapshot `p3x_slb_fix2b_code`. The same test tasks are used again, so the
rerun's test score is a development number (the change was made knowing which situation failed, not from test
task contents beyond the request type). banking_l2 is not rerun.

## Round 2 (`p3x_slb_fix3_*`), written 2026-12-13 before the first measured Haiku call (after a 26-task smoke run)

Model change: executor and learner are `claude-haiku-5-5` through `swm2.llm_anthropic` (`run.py --provider
anthropic`; executor thinking disabled, block learner adaptive thinking at effort high, 16,000 tokens per call);
no DeepSeek call. These are Haiku numbers and are not compared with the DeepSeek numbers above. Code changes in
this round (snapshot `p3x_slb_fix3_code`): exploration lines are stated as the decision to take, the suggestion /
taken / score of every served request in an unsolved situation is exported (`rules_explore`), the notes arm gets
the same exploration lines, a tentative rule is stated as to be applied. NOT in this snapshot: per-part application
of single-request rules to composite requests, and request typing by intent. Runs: window 0 of banking_l2 and
retail_l1 with TWO fresh streams per arm (R2BS, R1B), banking_l1 with one (regression check of focus mode); frozen
window-0 tests per stream. Reported per stream: test Hidden / FS, serving Hidden by 12, exploration suggested /
taken / scored 100, refused writes, residual misses by cause, refusal count (stop_reason refusal = an executor
error row; retried by the runner, no rewording, no fallback model). Window 1 only if both streams of R2BS reach
>= 90 Hidden on both harder scenarios. Caps: 1.00 USD per learning stream, 0.60 per test phase; Anthropic total for
this round 12.00 USD.

## Round 3 (`p3x_slb_fix4_*`), written 2026-12-13 before its first paid call

Of the four requested changes only B is in this snapshot (`p3x_slb_fix4_code`): the guard now also holds the
agent's OWN decision calls (before, only writes of compiled act skills), binds on a matching rule that is settled
or tentative with at least one full score of its own, in serving and at test, and in serving makes a matching
open experiment binding once. A (per-part rules and a checked combination rule for composite requests), C (free-text
section, mechanical removal of accidental conditions) and D (intent typing) are NOT implemented. Runs: window 0,
R2BS only, two fresh streams on banking_l2 and retail_l1, one on banking_l1; claude-haiku-5-5 as in round 2; R1B is
not re-run. This measures B alone. Caps 1.00 USD per stream, 0.60 per test phase.

## Round 4 (`p3x_slb_fix5_*`), written 2026-12-13 before its first paid call

Snapshot `p3x_slb_fix5_code`. In it: (A) multi-part requests -- a case keeps every lookup answer and the parts of
its first answer, each part gets ITS OWN facts (shared lookups + the part's fields under the single-request names +
the lookups whose argument is a value of that part), the single-request rules of the parts' type are applied per
part, a COMBINATION rule per multi-part type (`combine_set`: first_pass / each) is written by the learner and
machine-checked on the recorded multi-part cases, the executor gets "PARTS OF THIS REQUEST" (part -> rule ->
decision -> combination) after its lookups, and the guard holds a decision that contradicts what binding per-part
rules give; verified offline on the 80 recorded multi-part episodes of the only surviving banking_l2 store
(`p3x_slb_fix5_replay_parts`: no guard firing on a recorded 100, 6 on recorded failures) before this paragraph.
(C) a bounded plain-language section per request type (`note_set`, after two refused writes in the session or with
a stated reason; shown as unchecked) and mechanical removal of conditions / list values whose removal lets in no
graded request the rule gets wrong (only for rules with a full score of their own). (D) request types by intent
(decision tool attempted, predicted from the request wording) where the requests name the tools' verbs, else as
before. (4) exploration suggestions are text only (no binding); the rule guard is kept. Runs: one 40-task smoke
stream on banking_l2 (plumbing; reported, not counted), then window 0 of banking_l2 and retail_l1, arm R2BS only,
THREE fresh streams each run concurrently, frozen window-0 test per stream; claude-haiku-5-5 executor and learner
as in rounds 2-3; R1B numbers are those of round 2. Reported per stream: test Hidden / FS, mean and range; misses
by cause (multi-part / a rule existed and was not followed / no rule / other); refused writes; plain-language
notes; conditions dropped; guard fires with their scores. Continuation: only if mean test Hidden >= 90 on BOTH
scenarios are the three snapshots continued into window 1. With three streams the range is reported next to every
mean and no difference inside the range of the earlier rounds (17-69, 35-100) is called an effect. Caps: 1.00 USD
per learning stream, 0.80 per test phase; Anthropic total for this round 15.00 USD; no DeepSeek call.

Addendum after the smoke stream (`p3x_slb_fix5_smoke`, snapshot `p3x_slb_fix5_code`, 40 serving + 14 test tasks,
not counted), written before the first counted call. The smoke showed three defects of the implementation, changed
in snapshot `p3x_slb_fix5b_code`, on which all counted runs are made: (1) the removal of conditions as first
written ("drop unless a graded request speaks against it") removed documented conditions while nothing outside
them had been graded (a payee-age bound, a category); a condition is now dropped only when dropping it lets in at
least one graded request that took the rule's decision and scored 100 and none the rule gets wrong; (2) a numeric
bound without a graded contrast no longer refuses the write in focus mode -- the rule is written and stays
tentative for that reason (the class computation is unchanged); (3) no multi-part type got a session (none failed
in a block), so no combination rule was written: a multi-part type without a valid combination is now due for a
session (at most 5 sub-sessions per block instead of 4). Also the learner is told that `a+b` / `a-b` are
expressible. Nothing else changes in the plan above.

Second addendum, written 2026-12-13 about 19:40 UTC while the first counted set (`p3x_slb_fix5_banking_l2_w0`,
`p3x_slb_fix5_retail_l1_w0`; "set a") was still running; only retail stream 3 of it had been scored (test Hidden
40.0, FS 87.5). Set a deviates from the task in one point that is mine: besides switching the binding of
exploration suggestions off I had also reworded them from "TAKE: <decision>" to "Not yet tried there: <decision>
... consider it" -- in retail stream 3 none of 15 suggestions was taken and the unsolved situation (item swap on a
split-payment pending order, all 12 Hidden test misses) was never explored. The instruction was "binding OFF, keep
suggestions as text", so the wording of rounds 2-3 is restored (text only, the guard does not enforce it). Set a
also showed: (i) session crash when a rule of a redefined request type is moved (retail streams 1-2 stopped at task
24 and were resumed on snapshot `p3x_slb_fix5c_code`, which fixes only that); (ii) a combination rule was refused
because a per-part GUESS without any full score contradicted recorded multi-part 100s -- the combination check now
counts only per-part decisions of binding rules (settled or with a full score of their own); (iii) the budget
check used the short legend, so briefings were cut by up to 3 lines at the end -- it now measures the briefing as
shown; (iv) plain-language notes were dropped when the types were redefined -- they now follow the requests they
cite. Snapshot `p3x_slb_fix5d_code`. Set a is reported in full as it is (it is not discarded); a second set of
three fresh streams per scenario ("set b": `p3x_slb_fix5_banking_l2_w0b`, `p3x_slb_fix5_retail_l1_w0b`, same arms,
caps and test tasks) is run on `p3x_slb_fix5d_code` and is the set that matches the task as stated. The decision
to run set b was taken from the serving-time exploration log and one stream's test score, not from test task
contents. The continuation rule (window 1 only if mean Hidden >= 90 on both scenarios) is applied to set b.

Third addendum, written 2026-12-13 about 19:58 UTC, while set a's banking test and all of set b were running (of
the banking tests only stream 1 of set a was complete: Hidden 22.9, FS 92.3). I read two multi-part TEST traces of
that stream (w0t005, w0t007) to see why "0 of N parts decided by a rule": the executor (its gather skill) had not
looked up the payee of any leg / line, and the rules of the parts' type condition on the payee lookup's fields; the
briefing's hint did not name the call. Change (snapshot `p3x_slb_fix5e_code`): (i) a part gets a field it states
under another name (`payee_added_days_ago` = the payee lookup's `added_days_ago`, learned from requests that have
both); (ii) the parts briefing names the lookups still to make, and the guard holds a decision on a multi-part
request ONCE while a lookup that a live rule of the parts' type needs is missing for some part. This change was
made knowing HOW two test episodes failed (the mechanism, not the tasks' answers), so anything measured with it
on the same test tasks is a development number, not a test result: it is run as a TEST-ONLY re-run of set b's
frozen banking_l2 snapshots (`p3x_slb_fix5_banking_l2_w0b2`: same learned state, same test tasks, only the
serving-side code differs) and reported next to set b, never instead of it. Retail has no multi-part requests and
is not re-run. Cap 0.80 USD.

Fourth addendum, written 2026-12-13 about 20:40 UTC. Known at this point: set a complete (banking_l2 Hidden 22.9 /
71.4 / 22.9; retail_l1 20.0 / 20.0 / 40.0), retail set b complete (20.0 / 100.0 / 100.0), banking set b stream 1
only (94.3), and the first 132 rows of the test-only re-run b2. Reading the LEARNER logs of both banking sets (no
test material): the commonest refusal of a learner write is no longer the check but the 1,400-token budget -- 164
refused calls in set a and 223 in set b ("the rulebook would take N tokens"), concentrated in the streams that
served worst. The briefing's fixed part had grown: the focus legend (401 tokens after my additions) and the four
combination rules listed at turn 0 (263 tokens) left about 740 tokens for rules. Change (snapshot
`p3x_slb_fix5f_code`): combination rules are no longer listed at turn 0 (a multi-part request gets its
combination with the parts briefing after the lookups), the legend's multi-part sentence is shortened (379
tokens), and the lookup hold no longer offers "repeat this exact call" (in the b2 rows so far the executor
simply repeated the held call 26 times against 29 guard holds on multi-part requests). The arm's budget (1,400) is unchanged. A last set of three fresh
streams per scenario ("set c": `p3x_slb_fix5_banking_l2_w0c`, `p3x_slb_fix5_retail_l1_w0c`) is run on it, tests
in three shards. No further code change and no further set after it. All sets are reported; with nine streams per
scenario on three neighbouring snapshots, set c is the one on the final code and the continuation rule (mean
Hidden >= 90 on both) is read on set c; the per-set differences are inside the stream-to-stream range and are not
called effects.

## Round 5 (`p3x_slb_fix6_*`): systematic exploration. Written 2026-12-13 before its first paid call

Handover: this round is written by a second engineer who took the work over at commit c8f696ca5. Snapshot
`p3x_slb_fix6_code`. What is in it (arm `R2BS` + `rules_explore=true`; everything below is system-side and uses only
what the agent saw plus the scalar score -- never the task category, ids or grader internals):
(1) decision table: every graded serving case with its type, looked-up facts, generic request-text features
(`req_states_decision`, `req_states_reason`, `req_states_threshold`, `req_length`; `explore.request_features`), the
decision as tool + choice arguments, full score or not; (2) decision space from the tools' own schemas (decision
tools x enum values; for a free string argument the values already used and the documents' code list); (3) regions
per request type by a contrast tree over the table (a leaf with full scores of one decision is solved and is a
rule; a leaf with failures only is an unsolved region; a leaf whose failures no feature separates and that are all
newer than its full scores is cut in time -- the region reopens); inside a region eliminations are scoped to
requests with the same enumerated facts; (4) experiment plan per region: what scored 100 in the nearest regions of
the type, then what the documents attach to the region's fields (sentences of documents named after another
request type are ignored), then ONE ranking per region proposed by the learner (`plan_rank`), then schema order;
the source of every trial is recorded; (5) in serving only, one trial per request in an unsolved region, made by
the system through the guard, not on a request that states its decision and not where a supported rule covers the
facts; a full score writes the rule (`X<n>`, tentative, acted on at once); (6) the rulebook is delivered per
request: turn 0 carries the head only, the rules and notes of the request's type (and of its parts' type) follow
the first lookup, and the 1,400-token budget is applied to that per-type text (also in the learner's write check);
(7) a decision is held ONCE with the exact lookup calls still to make; when the executor decides again without
them the system makes the lookups itself and judges again; (8) where a supported rule covers the gathered facts the
system makes the decision call itself (serving and test). A rule without a full score of its own is neither shown
nor acted on at test. Skill admission, sandbox and evidence classes are untouched.

Deviations from the task as given, decided before any live call: (a) the executor's OWN decision counts as the
trial of its request when it has not failed in that region on a request with the same enumerated facts (source
`model`) -- the system's candidate is forced only where the executor repeats something already eliminated; (b) in
serving and at test a rule with ONE full score does not overrule an executor decision that never failed in that
situation (two full scores, or a failure of the executor's decision there, do) -- such cases are reported
separately and are not counted as "supported rule matched"; (c) system lookups and system decisions are direct
environment calls recorded with source `system:lookup` / `system:decision`, not calls of the gather / act skills
(the object arguments come from the lookups of the request; where a required argument cannot be filled this way,
as for the retail order operations, the guard instructs the executor instead and the trial counts only if it is
taken); (d) multi-part requests: the system acts when every part that matters is decided by a supported region
(or one part is the trial); otherwise the executor decides as before with the parts briefing.

Zero-cost loop first (`experiments/swm3/slbfix/fastloop.py`: real environment and verifier, scripted executor with
a FIXED DEFAULT decision -- the first decision tool it can fill / the tool the request names; it reads the documents
and obeys the guard -- and only the mechanical parts, no model). The bar set for it (Hidden >= 90 in >= 9 of 10
shuffles) was NOT reached: see the progress note below for the numbers and the reason. The live runs are made
anyway because the reason is specific to an executor that knows nothing of the documents.

Live runs (claude-haiku-5-5 executor and learner as in rounds 2-4; `run3.sh` with `XPLORE=1`): one smoke stream of
banking_l2 (30 serving, 14 test tasks; plumbing, reported, not counted); then window 0 of banking_l2 and
retail_l1, THREE fresh streams each, concurrently, frozen window-0 test per stream in three shards; one banking_l1
window-0 stream as regression. Headline per stream: test Hidden / FS, with MIN and mean over the three streams;
also trials and wins by source, the knowledge-action gap at test (share of test tasks where a supported rule
matched and the final decision contradicted it; target 0), Hidden misses by cause, serving Hidden. Continuation:
only if ALL three streams reach >= 90 Hidden on BOTH scenarios are these snapshots continued into window 1.
One re-run after a code change is allowed only for a defect of the implementation that the smoke or the first set
exposes (stated with the result; every set is reported). Caps: 1.00 USD per learning stream, 0.30 per test shard;
Anthropic total for this round 15.00 USD; no DeepSeek call.

Progress note and addendum to round 5, written 2026-12-14 about 04:30 UTC, after the zero-cost loop and the smoke
stream (`p3x_slb_fix6_smoke`: 30 serving + 14 test tasks, 0.10 USD, not counted: test Hidden 28.6 of 14, no crash,
per-request briefing at most 200 tokens, 6 learner rankings stored) and before the first counted call.
Zero-cost loop on snapshot `p3x_slb_fix6_code`, 10 shuffles of the window-0 serving order per scenario
(`../_runs/fast/*_10_final.json`): banking_l2 test Hidden 22.9-48.6 (mean 31.4), FS mean 56.4, 34-52 trials per
shuffle, 0 of 10 shuffles >= 90; retail_l1 test Hidden 40-80 (mean 63.0), FS mean 46.2, 4-19 trials, 0 of 10 >= 90;
no decision-stating request got a trial (window 0 of both scenarios has none by the text feature); unit tests:
elimination bound, no trial on a decision-stating request, reopening of a solved region (160 passed, 2 xfailed in
the three targeted directories). Why the bar is not reached there: the scripted executor has ONE default decision,
so every situation whose right decision is another one -- the fully specified ones the documents decide as well as
the hidden ones -- has to be found by elimination inside 100 (79) serving requests; on banking_l2 about a third of
those are multi-part, and a failed multi-part request says which part was wrong only when all other parts are
already decided by rules; on retail_l1 the scripted executor cannot fill the object arguments of the order
operations reliably, so a failure does not say that the DECISION was wrong (FS 46). Regions that hold several
situations before any full score delimits them eliminate a right decision for the wrong requests; scoping the
eliminations to requests with equal enumerated facts avoids that but needs more requests per situation than the
window has (measured: mean Hidden 28.0 with the scoping, 31.4 without).
Defects of the implementation that the smoke exposed, changed in snapshot `p3x_slb_fix6b_code`, on which every
counted run is made: (1) with a single failure and no full score in a type the system already forced a
schema-order candidate (serving request 2): no trial now while the type has no full score and fewer than three
failures in the region; (2) a rule with two full scores overruled an executor decision that had never failed in
that region and scored 0 on a fully specified request (serving request 11): in serving the executor's decision now
goes through whenever it has not failed there on a request with the same enumerated facts (at most three failures
per region), its outcome is recorded (`dissent`); at test a rule with two or more full scores decides against such a
decision unless those serving disagreements were mostly won by the executor; the same for multi-part decisions
computed from the parts' rules; (3) the report script failed on a run without fully specified test tasks.
Reported next to "supported rule matched": the test tasks where a rule matched but was not applied for reason (2).

Progress note, round 5 counted set (snapshot `p3x_slb_fix6b_code`), written 2026-12-14 about 05:35 UTC after both
window-0 runs, while the banking_l1 regression stream was running. Test Hidden per stream: banking_l2 71.4 / 42.9 /
74.3 (MIN 42.9, mean 62.9; FS 87.2 / 84.6 / 84.6); retail_l1 70.0 / 100.0 / 85.0 (MIN 70.0, mean 85.0; FS 95.8 /
95.8 / 100.0). The continuation bar (all three streams >= 90 Hidden on both scenarios) is NOT met: window 1 is not
run. Both results lie inside the stream-to-stream range of round 4 (46-74, 20-100) and are not called an effect;
banking FS is lower than in round 4 (92-95). Reports: `p3x_slb_fix6_*_w0/fix6_report.txt`. Cost 1.97 USD so far.
Regression stream banking_l1 window 0 (`p3x_slb_fix6_banking_l1_w0`, one stream): test Hidden 50.0 (16), FS 100.0
(25); 6 of its 8 Hidden misses were decisions a supported rule gave and the system carried out. Targeted tests on
the final tree: 160 passed, 2 xfailed. Anthropic cost of round 5: 2.16 USD (smoke 0.10, banking_l2 0.97, retail_l1
0.90, banking_l1 0.19).
