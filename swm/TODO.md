# Outstanding tasks (keep current; top = next)

Running now (09:16 UTC):
- AutomationBench pilot `ab_pilot_swm_s0` (learning tasks 9–12, then the frozen checkpoint-12 test).
- Queued for 10:01 UTC (`results/slb/_launch/pilot_eqbudget_1001.sh`): equal-budget learner pilot, banking_l2 W0,
  swm and notes_consolidated, `--learn-max-tokens 32000` each, cap $0.45 each.
- If the container restarts: `PYTHONPATH=src <servelearn python> experiments/slb_resume.py --tag <HHMM> --restore
  --launch <run dirs>` after `scripts/slb_restore_check.py <dirs>` (free dry run).

Done since 09:00: swm_v2 s0/s1, DS-Pro builder, both DS chains (retention), learner budget audit (LEDGER 09:10),
report/spec/EXPERIMENTS corrected (DS comparisons marked confounded).

Next:
1. Pilot result: no-update rate for both learners at 32,000 tokens; learner cost per block. If both are near 0,
   propose the equal-budget comparison to the user (it exceeds the $20 DeepSeek limit, so ask first):
   pre-register it on an untouched scenario (retail_l2 or pitch_l1), SWM vs notes, 2 seeds each, same budget.
2. AB pilot summary (skills admitted? checkpoint 0 vs 12 success; n = 12, so feasibility only).
3. Implement a retry for a learner call that returns no answer (spec §4.12), used by every method alike.
4. Rebuild the site (`scripts/build_site.py`), update the PR description.

Known issues / decisions:
- DeepSeek learners exhaust their token budget (spec §4.12); every DS SWM-vs-notes comparison so far is confounded.
- banking_l1 is at ceiling for GLM (SWM and notes both 80/84 adapt test tasks); banking_l2 is the held-out test.
- Learner code frozen at `bcfaed8` before banking_l2's hidden rules were read (exam construction).
- Exam: questions are designed around hidden boundaries and graded against the hidden policy, on the evaluation side
  only; learners never see questions, answers or grades.
- hermit (Team I) not run: its learner needs bubblewrap (install denied) and a coding agent. Not retried.
- AB learner prompts contain task ids (e.g. `sales.create_draft_reply`); harmless on AB (ids are not hidden labels),
  but SLB adapters never pass ids (tested).
- Never `git stash`/checkout while runs are live (03:19 incident).
