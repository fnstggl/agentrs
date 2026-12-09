# Outstanding tasks (keep current; top = next)

Running now (check `results/slb/*/stdout.log`, `results/slb_chain/*/stdout.log`):
- banking_l2 DS swm s0/s1 (restored at 05:39 after the third container restart). notes_c s0/s1 finished.
- Waiting for 10:00 UTC (DeepSeek off-peak), launched by `slb_resume.py --restore --not-before 10:00`: banking_l2
  swm_v2 s0/s1, banking_l1 swm_pro_s0 (DS-Pro builder), both DS retention chains (cap $0.45 each).
- If the container restarts again: `PYTHONPATH=src <servelearn python> experiments/slb_resume.py --tag <HHMM> --restore
  [--not-before 10:00] --launch <run dirs>`. Run `scripts/slb_restore_check.py <dirs>` first (free dry run).

Done since 04:00: DS banking_l1 (7 runs + 3 transplants), stats (test + serving), figures (DS + GLM), exam on DS
banking_l1 memories, failure analysis (`results/analysis/slb_b1_ds_failures.md`), report draft with F1–F12 table.

Next:
1. When banking_l2 swm finishes: `slb_stats.py --scenario banking_l2 --exec ds-flash --pairs
   swm@ds-flash:notes_consolidated@ds-flash` (test = primary; `--phase serving` = secondary); figures
   `--scenario banking_l2`; exam `--scenario banking_l2` on the 4 l2 memories; fill report §0 / §4.2 / F1.
2. After 10:00 runs: chains → retention (F5), swm_v2 vs swm (exploratory), pro builder (F2 proxy); exam on them.
3. AutomationBench pilot: only if budget remains after (2). DeepSeek at $12.7 + l2 remainder; cap $20.
4. Rebuild the site (`scripts/build_site.py`), STATUS, spec, PR description.

Known issues / decisions:
- banking_l1 is at ceiling for GLM (SWM and notes both 80/84 adapt test tasks); banking_l2 is the held-out test.
- Learner code frozen at `bcfaed8` before banking_l2's hidden rules were read (exam construction).
- Exam: questions are designed around hidden boundaries and graded against the hidden policy, on the evaluation side
  only; learners never see questions, answers or grades.
- hermit (Team I) not run: its learner needs bubblewrap (install denied) and a coding agent. Not retried.
- AB learner prompts contain task ids (e.g. `sales.create_draft_reply`); harmless on AB (ids are not hidden labels),
  but SLB adapters never pass ids (tested).
- Never `git stash`/checkout while runs are live (03:19 incident).
