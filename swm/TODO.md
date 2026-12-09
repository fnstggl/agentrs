# Outstanding tasks (keep current; top = next)

Running now (21:12 UTC): nothing. DeepSeek ledger $27.27; the account reports $1.61 left. OpenRouter $5.90 of $6.

Done since 10:00: equal-budget banking_l1 rerun (pre-registered; 2 + 2 +9.5 [1.2, 18.5], 3 + 3 +10.7 [3.6, 17.9]:
SWM ahead on the development scenario; REPORT §4.1b); F11 exam on the six equal-budget banking_l2 memories
(+0.2 [−12.2, 12.0], F11 fails); examinee budget exhaustion found; third banking_l2 seed (3 + 3: −3.4 [−9.1, 2.3]);
opt-in learner retry; equal-budget pilot and replication; bootstrap fix; AB pilot.

Next (items 2–3 need budget beyond what is left):
1. Why SWM finds banking_l1's gift-card rule and notes do not (agenda exploration?): compare, per failed gift-card
   episode, the next choice each learner prescribes. Analysis only, no spend.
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
