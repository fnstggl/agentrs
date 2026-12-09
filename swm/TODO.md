# Outstanding tasks (keep current; top = next)

Running now (13:22 UTC): `slb_b2eq_swm_s2`, `slb_b2eq_notesc_s2` (third seed, banking_l2). DeepSeek limit $26, OpenRouter $5.73 of $6.

Done since 10:00: opt-in learner retry (`--learn-retries`, 13:22; default 0, unused so far); equal-budget pilot; pre-registered equal-budget banking_l2 replication (valid; SWM = notes on
accuracy, SWM cheaper; REPORT §4.2b); bootstrap determinism fix; AB feasibility pilot.

Next (none needs more than the remaining ≈ $3 DeepSeek):
1. Third-seed banking_l2 runs (`slb_b2eq_*_s2`, started 13:18): validity check, 3 + 3 robustness stats next to
   the registered 2 + 2, docs.
2. Optional, if budget is approved again: rerun banking_l1 with equal budgets (DS), so the development-scenario
   numbers are also valid; (the third banking_l2 seed is item 1).
3. Executable skills (F8): the skill learner needs a larger budget and a variance-controlled AB design (repeated
   checkpoint-0 runs, more tasks) before any claim.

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
