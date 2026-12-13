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
name `p3x_slb_fix2b_retail_l1_w0`, snapshot `p3x_slb_fix2b_code`. The same test tasks are used again, so the
rerun's test score is a development number (the change was made knowing which situation failed, not from test
task contents beyond the request type). banking_l2 is not rerun.
