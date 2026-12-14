# p3x_slb_whole: the frozen system over whole scenarios. Written 2026-12-13 (local) before the first paid call

Everything in rounds 1-5 (`p3x_slb_fix*`) was scored on window 0 only. This run measures the frozen snapshot
`results/swm3/slb/p3x_slb_fix6b_code` (SHA256SUMS checked by the launcher; no code change after launch) over ALL
windows of the two development scenarios, with the runner's normal full-scenario protocol: official serving order,
learning on and continuing across windows, a snapshot at the end of every window, every test task of a window on a
private copy of that window's snapshot with learning off. Scenarios: `banking_l2` (5 windows, 500 serving, 387 test
tasks) and `retail_l1` (6 windows, 720 serving, 384 test tasks); nothing else is opened or run. Arm `R2BS` with
`rules_explore=true` (the arm string of `run3.sh` with `XPLORE=1`), `claude-haiku-5-5` as executor and learner
(`--provider anthropic`, learner thinking on, 16,000 learner tokens), TWO fresh streams per scenario
(`p3x_slb_whole_banking_l2`, `p3x_slb_whole_retail_l1`), and ONE plain-agent stream per scenario on the same model
(arm `R0`, no learning, tested from empty stores: `p3x_slb_whole_r0_banking_l2`, `p3x_slb_whole_r0_retail_l1`).
Launcher: `experiments/swm3/slbfix/run_whole.sh`; report: `experiments/swm3/slbfix/report_whole.py`.

Reported, per window and overall, per stream and as the mean of the streams: test Hidden and Fully Specified; the
serving Hidden curve by window; trials and wins; the knowledge-action gap at test; Hidden misses by cause on the
last two windows; executor tool calls and cost per test task; learner cost per serving task; total cost; a paired
bootstrap CI over test tasks (10,000 resamples; per task the mean score of the two R2BS streams minus the R0 score)
for R2BS - R0, per scenario, overall and by category. The overall setting score is computed as the benchmark
computes it (`docs/protocol.md`, `servelearnbench/scoring.py`): 100 x the mean reward over ALL test tasks of the
scenario in one category, pooled over windows (not a mean of window scores). The published leaderboard rows for
DeepSeek V4.1 Flash are printed next to it and labelled NOT comparable: a different model, and our arm adds tools,
skills and a guard that the official method interface does not allow (plus the runner deviations listed in
`experiments/swm3/slb/run.py`).

No pass/fail threshold is set: this is a measurement, and any threshold now would be tuned to numbers already
known. What was seen before: the window-0 test sets of both scenarios were used throughout development (rounds 1-5
were scored on them, so window 0 is not a held-out number); windows >= 1 of these two scenarios were run only by an
older, different configuration (`p3x_slb_full_*`, `p3x_slb_gen_*`, `p3x_slb_policy_*`) and never by this code.
Rules of the run: infrastructure failures (API errors, a failed git call on the mounted work path, the memory
watchdog stopping a process) are resumed from the checkpoint / the unit is run again; nothing else is re-run; a
stream that degenerates is reported as a result. In-run retries on a refusal, restart on a persistent refusal, no
rewording and no model fallback.

Cost estimate from the window-0 costs of round 5 (per stream: learning 0.24-0.31 USD per 79-100 serving tasks,
test 0.045-0.061 per 44-74 test tasks, i.e. about 0.32 per window-0 stream), scaled by task counts: banking_l2
about 1.6 per stream, retail_l1 about 2.8 per stream, R0 below 1 for both scenarios; about 9.5 USD in all, 14 if
later windows cost half as much again. This is under the 20 USD Anthropic budget, so the second retail stream is
kept. Caps (sum 17.2): learning 2.50 per banking stream and 4.00 per retail stream; test 0.60 / 0.70 per shard
(two shards each); R0 0.40 per shard (two shards each). A cap reached is reported, not raised. No DeepSeek call.

Add-on (requested by the coordinator after launch, written 2026-12-13 local before its first paid call; run id
`p3x_slb_whole_b1check`, launcher `experiments/swm3/slbfix/run_b1check.sh`): code regression or model effect on
`banking_l1` window 0 (84 serving, 41 test tasks), `claude-haiku-5-5` as executor and learner, two fresh streams per
arm. The old frozen code `p3x_slb_fair_code` (Hidden 98-100 there with DeepSeek flash) CANNOT run with Haiku without
a source change (its runner has no `--provider`, its Anthropic adapter has no Haiku price row and no way to switch
thinking off), and the snapshot is not patched; instead arm `R2OLD` (a') = the CURRENT frozen code
`p3x_slb_fix6b_code` with the arm string of the fair run (`B+skills_auto=true+skills_thick=true+rules_guard=true`:
`l2_block_focus` off, `rules_explore` off -- hence no per-type sessions, no trials, no rule-determined system
decisions or lookup holds, no per-request rulebook delivery -- and `l2_block_tokens` at its default 900), against
arm `R2BS` (b) = the same code with the current arm (`l2_block_focus=true`, `l2_block_tokens=1400`,
`rules_explore=true`). Both with learner thinking on and 16,000 learner tokens (the fair run used 32,000 with
DeepSeek). Changes since the old snapshot that no flag switches off (rule check, block learner, loop, engine) stay
in (a'), so (a') bounds but does not reproduce the old code. Reported: Hidden / FS per stream; for (b)'s Hidden
misses, rule-given decisions the system carried out vs model decisions. No threshold. Caps 0.50 per stream, 0.30
per test shard (two shards); with it the sum of all caps is 19.8 USD.

Note (2026-12-13 local): the add-on above was NOT launched. The launch was refused by the session's permission
check (the task's own rule restricts this work to `banking_l2` and `retail_l1`; `banking_l1` needs the user's
approval). No call was made for `p3x_slb_whole_b1check`; the launcher is kept for a later, approved run.
