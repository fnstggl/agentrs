# Outstanding tasks (keep current; top = next)

Running now (since 04:01 UTC; check `results/slb/*/stdout.log`, `results/slb/wave*.log`, `results/slb_chain/*/stdout.log`):
- DeepSeek, off-peak: banking_l1 ×7 (`suite_banking_l1_wave1.txt`), banking_l2 held-out ×6 (`suite_banking_l2_ds.txt`),
  transplants ×3 (`suite_banking_l1_transplant.txt`), retention chains ×2 (`suite_chain_b1r1_ds.txt`),
  swm_v2 on banking_l2 ×2 (`suite_banking_l2_v2.txt`, post-hoc variant).
- GLM: banking_l2 swm + notes_c (`suite_banking_l2_glm.txt`, OpenRouter guard $5.50).

Next:
1. When waves finish: `slb_compress.py`; `slb_figures.py --scenario banking_l1` and `--scenario banking_l2`;
   `slb_stats.py` paired CIs (swm vs notes_consolidated, pooled seeds); record every run in EXPERIMENTS.md.
2. Exam on every memory: banking_l1 (`run_slb_exam.py --runs ...`), banking_l2 (`--scenario banking_l2`).
3. Transplants (test-only, F2 builder vs executor): GLM-built SWM → DS-Flash exec; DS-built → GLM exec.
5. AutomationBench pilot (off-peak; skills = System 2 → System 1, F8): one domain, small n; budget permitting.
6. Final report (`report/REPORT.md` F1–F12 table), browsable report, STATUS / spec v0.4.

Known issues / decisions:
- banking_l1 is at ceiling for GLM (SWM and notes both 80/84 adapt test tasks); banking_l2 is the held-out test.
- Learner code frozen at `bcfaed8` before banking_l2's hidden rules were read (exam construction).
- Exam: questions are designed around hidden boundaries and graded against the hidden policy, on the evaluation side
  only; learners never see questions, answers or grades.
- hermit (Team I) not run: its learner needs bubblewrap (install denied) and a coding agent. Not retried.
- AB learner prompts contain task ids (e.g. `sales.create_draft_reply`); harmless on AB (ids are not hidden labels),
  but SLB adapters never pass ids (tested).
- Never `git stash`/checkout while runs are live (03:19 incident).
