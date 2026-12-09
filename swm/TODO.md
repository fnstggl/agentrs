# Outstanding tasks (keep current; top = next)

Running now (check `results/slb/*/stdout.log`, `results/slb/wave*.log`, `results/slb_chain/*/stdout.log`):
- GLM wave tail: `slb_b1_g_rag_s0` (official RAG, GLM exec).
- Retention chains (GLM builds + executes): `slb_chain_b1r1_swm_glm_s0`, `slb_chain_b1r1_notes_consolidated_scoped_glm_s0`
  (banking_l1 → retail_l1 → re-test banking_l1 W3 with the final frozen memory).
- **After these three exit:** a holder process (scratchpad `hold_deleted.py`) restores their rows/stdout files (see
  LEDGER 03:19 incident). Then run
  `scripts/slb_resummarise.py results/slb/slb_b1_g_rag_s0 results/slb_chain/slb_chain_b1r1_* --reason "stash incident"`.
- 04:00 UTC (off-peak), DeepSeek-Flash exec + learner: banking_l1 waves 1–2 (`suite_banking_l1_wave1.txt`, 14 runs incl.
  DS-Pro learner → DS-Flash and → GLM exec) and banking_l2 (`suite_banking_l2_ds.txt`, held-out, 6 runs).

Next:
1. When waves finish: `slb_compress.py`; `slb_figures.py --scenario banking_l1` and `--scenario banking_l2`;
   `slb_stats.py` paired CIs (swm vs notes_consolidated, pooled seeds); record every run in EXPERIMENTS.md.
2. Exam on every memory: banking_l1 (`run_slb_exam.py --runs ...`), banking_l2 (`--scenario banking_l2`).
3. Transplants (test-only, F2 builder vs executor): GLM-built SWM → DS-Flash exec; DS-built → GLM exec.
4. GLM on banking_l2 (blind, swm, notes_c) if OpenRouter spend after the running jobs leaves ≥ $1.5 under the cap.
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
