# Audit round 3 — `p3x_slb_full_m1/m2/m3` (banking_l1, R2BS 100/100)

Independent audit, 2026-12-12. No model calls; no source or result file changed. Reproducers:
`tests/swm2/audit3/test_audit3_rulecheck.py` (VM: 3 passed, 12 strict xfail; all 12 fail with `--runxfail`),
helpers `snapcheck.py`, `since_t_erased.py`, `upstream_check.py`.

## Verdict
Rows are genuine: no grader leakage, no test contamination, statistics reproduce. Three corrections to the headline:

1. **F1 — notes baseline is not a fair comparator.** R1 gets one episode per call, a non-reasoning learner with
   400 output tokens, and shows the executor the last ~800 tokens of a 230k-character file. It scores like the plain
   agent. "Structured beats notes" is unsupported; "beats plain" stands (+50.6 [43.3, 57.9]). Fair arm R1B (not
   run): same reasoning learner, blocks of 12, same material, one free-text 900-token document at turn 0, no machine
   check, no guard.
2. **F2 — wrong rules were classed settled in both R2B streams.** `recheck` never re-applies write requirements
   (mixed `in` list promoted on one member's support: m1 R9, test task w3t024 scored 0); `since_t` is accepted
   whenever the unrestricted check is contradicted and so erases contradicting evidence (m2 R7, threshold 7800 vs
   true 8000). R2BS streams did not draw such a rule; the R2BS − R2B difference is partly stream luck. Cleaner
   estimate of skills + guard: R2BS − R2BSn = +2.81 [0.56, 5.62], one stream.
3. **F3 — "own actions" is neither executor effort nor environment load.** Per test task: executor tool calls
   R2B 6.44 → R2BS 3.29 (−49%); environment actions 6.42 → 12.42 (+93%; gather runs 6–8 reads incl. ~4 `read_docs`
   every time). Honest cost figures: turns −2.77, prompt tokens −26%, executor cost −25%.

## Further findings
- **F4** learner instructions are scenario-shaped (name banking_l1 fields, example `amount <= 616.19` from serving
  task t=43; rulecheck docstring names two true roster payees); windows 0–1 seen before criteria were fixed.
  Unseen windows 2–3: R2BS 100 in both streams.
- **F5** not comparable with the official leaderboard (extra tools, skills, executor reasoning off). Order, windows,
  verifier, score-only feedback match the official runner.
- **F6d** "settled" = two 100s inside `when`; a rule that drops the discriminating field settles on one entity.
- **F6e** executor sees prose; only `when` is checked; nothing ties them.
- **F6f** `case_of` drops a decision argument whose text occurs anywhere in the request (substring) — must be fixed
  before any scenario whose requests state the decision.
- **F6g** any agreeing live rule silences the guard, including zero-support tentative rules.
- **F6h** an episode that skipped a conditioned lookup can never contradict a rule; first value of a field name wins.
- **F7** test-phase feedback is passed to skills/controller/world model regardless of `learn`; isolation rests on
  the runner's copy-and-delete (held).

## Found sound
Leakage paths; test isolation (1,328 traces `learn` false, snapshot digests intact, rulebook hash constant per arm
and window); row counts and headline CIs; admission/sandbox files identical to c057bf009, `L2_MIN_INSTANCES = 2`
unchanged, every skill run on `nsbox`; guard cannot force a decision.

## Not checked
Fair notes arm not measured; held-out scenarios not opened; per-window CIs not recomputed; m2/m3 admissions.
