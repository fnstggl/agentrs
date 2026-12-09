# Outstanding tasks (keep current; top = next)

Running now (check `results/slb/*/stdout.log`, `results/slb/wave*.log`):
- banking_l1 GLM wave (`experiments/suite_banking_l1_glm.txt`): blind, oracle, rag (GLM exec), swm×2 and notes_c (GLM learner).
- banking_l1 DeepSeek wave 1 (`experiments/suite_banking_l1_wave1.txt`), auto-starts 04:00 UTC: blind, oracle, rag,
  swm×2, notes_c×2, notes, swm_noexp (DS-Flash exec + learner).

Next:
1. When waves finish: `python scripts/slb_figures.py --scenario banking_l1`; gzip rows.jsonl; record every run in
   EXPERIMENTS.md (including failed/stopped ones); write the banking_l1 result section.
2. Wave 2 (off-peak only: 04:00–06:00 or after 10:00 UTC weekdays): third seeds of swm / notes_c (DS); builder matrix
   (learner ds-pro → exec ds-flash; learner ds-flash → exec glm-flash); transplants (frozen memory of a DS-built run →
   GLM executor, test-only) — `--method transplant --source-run <run>`.
3. Second scenario for generality (banking_l2 or retail_l1), swm vs notes_c vs blind.
4. Retention: run banking_l1 then retail_l1 with ONE persistent SWM, then re-test banking_l1 windows (needs a
   multi-scenario runner; SLB methods are per scenario).
5. AutomationBench pilot (off-peak): one domain, ~20 learn / 15 test; conditions none / notes_consolidated / swm /
   swm_gated / notes_skills_gated. Measures reasoned actions vs skill calls (System 2 → System 1).
6. Exam (generalisation / counterfactual): question sets generated from the SLB environment's *visible* docs and our
   own logged transitions only; never from hidden rules.
7. CAM integration interface doc; final report; browsable report.

Known issues / decisions:
- Learner `changed=true` was misused once in the pilot (a correction labelled as drift); prompt tightened.
- hermit (Team I) not run: its learner needs bubblewrap (install denied) and a coding agent. Not retried.
- AB learner prompts contain task ids (e.g. `sales.create_draft_reply`); harmless on AB (ids are not hidden labels),
  but SLB adapters never pass ids (tested).
