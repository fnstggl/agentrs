# Outstanding tasks (keep current; top = next)

Running now (14:33 UTC): nothing. DeepSeek $24.76 of $26 (global stop $25.60), OpenRouter $5.73 of $6.

Done since 10:00: third seed of the equal-budget banking_l2 replication (3 + 3: −3.4 [−9.1, 2.3], same conclusion;
REPORT §4.2b); opt-in learner retry (`--learn-retries`, 13:22; default 0, unused so far); equal-budget pilot;
pre-registered equal-budget banking_l2 replication (valid; SWM = notes on accuracy, SWM cheaper); bootstrap
determinism fix; AB feasibility pilot.

Next:
1. World-model exam (F11) on the six equal-budget banking_l2 memories: the earlier banking_l2 exam used memories
   whose learners had mostly failed. OpenRouter examinee, ≈ $0.05–0.10 of the $0.27 left; no DeepSeek.
2. Optional, if budget is approved again: rerun banking_l1 with equal budgets (DS), so the development-scenario
   numbers are also valid.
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
