# Outstanding tasks (keep current; top = next)

Running now (10:22 UTC):
- Pre-registered equal-budget banking_l2 replication (LEDGER, commit 35145c1): `slb_b2eq_swm_s0/_s1`,
  `slb_b2eq_notesc_s0/_s1`, `--learn-max-tokens 32000`, cap $1.75 each, provider stop at $25.50. Expected ≈ 2 h.
- If the container restarts: `scripts/slb_restore_check.py <dirs>` (free dry run), then
  `PYTHONPATH=src <servelearn python> experiments/slb_resume.py --tag <HHMM> --restore --launch <dirs>`.

Next:
1. When the four runs finish:
   - check the no-update rate (validity, ≤ 10% per run);
   - `slb_stats.py --scenario banking_l2 --exec ds-flash --pairs swm@ds-flash:notes_consolidated@ds-flash`,
     restricted to the slb_b2eq_* runs (test = primary, `--phase serving` = secondary);
   - figures; REPORT §0 / §4.2 / F1; EXPERIMENTS; STATUS; BUDGET; site; PR.
2. Implement a retry for a learner call that returns no answer (spec §4.12). After the replication, so its code
   stays as registered.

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
