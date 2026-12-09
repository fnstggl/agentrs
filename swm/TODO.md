# Outstanding tasks (keep current; top = next)

Running now (20:08 UTC): equal-budget banking_l1 rerun, 2 + 2 (`slb_b1eq_*`, pre-registered 20:06). DeepSeek $24.76 by the ledger; the account balance ($4.07) is the real limit, global stop at $28.55. OpenRouter $5.90 of $6.

Done since 10:00: F11 exam on the six equal-budget banking_l2 memories (pre-registered; +0.2 [−12.2, 12.0], F11
fails; REPORT §4.5); examinee budget exhaustion in the earlier exams found and documented; third seed of the
equal-budget banking_l2 replication (3 + 3: −3.4 [−9.1, 2.3]); opt-in learner retry (`--learn-retries`);
equal-budget pilot; pre-registered replication; bootstrap determinism fix; AB feasibility pilot.

Next (items 2–3 need budget beyond what is left; a third banking_l1 seed needs a DeepSeek top-up):
1. Equal-budget banking_l1 rerun (running): validity check, stats, docs when it finishes.
2. Executable skills (F8): the skill learner needs a larger budget and a variance-controlled AB design (repeated
   checkpoint-0 runs, more tasks) before any claim.
3. Exam: re-ask a batch that returns no answers (one malformed reply cost SWM s0 20 questions), registered before
   use.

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
