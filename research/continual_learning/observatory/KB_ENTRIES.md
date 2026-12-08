# OBSERVATORY — proposed KB entries (format kb/SCHEMA.md; coordinator merges)

## kb/claims.md
- [C-OBS-1] The raw per-run result files behind the IMPL-N baseline report (`results/baselines_sanity/runs/`, 165 JSON
  files with full R matrices, learning curves and resources) are excluded from the repository by the top-level
  `.gitignore` rule `runs/`; only `summary.json`/`TABLES.md` are committed, so the baseline numbers cannot be
  re-derived from a clone — [CODE .gitignore:6 at HEAD of research/cam-continual-learning; `git check-ignore -v`]
- [C-OBS-2] The observatory's independent implementation of PROTOCOL v1 metric C (forgetting from R.npz) agrees
  exactly (max |Δ| = 0) with the evaluator's `metrics.json` on all 12 completed EVALX-VALIDATION cells (final mean,
  mean, worst and worst-transient forgetting) — [EMP-ours tests/test_observatory.py::test_forgetting_matches_independent_evaluator;
  results/EVALX-VALIDATION/*/metrics.json]
- [C-OBS-3] No legacy Round-1 artefact records an intentional-revision mask; X1 stores MSE (lower is better), X2 stores
  ragged triangular R rows, H2 fact streams store only the final R row, and the clr-based streams score not-yet-trained
  tasks zero-shot — [CODE observatory/SOURCES.md inventory; files listed there]
- [C-OBS-4] In H2's long fact streams, protected probes are bit-identical at every logged evaluation for the
  bitwise-protected PSM configurations, while the unprotected ablations (PSM without protection, null-space PSM,
  analytic and MLP baselines) are not; the observatory counts only the former as claimed guarantees — [EMP-src H2
  proposals/H2/proto/results/facts_*.json probe_log; rendered at observatory/site/exp/R1-H2-facts.html]

## kb/open_questions.md
- [Q-OBS-1] Which experiment provides capability-frequency labels for "retention of rare capabilities" (DIRECTIVE §31)?
  No legacy artefact does; BENCH generators would need a per-capability frequency field.
- [Q-OBS-2] Should the PROTOCOL v1 `resources.json` split persistent state into raw archive / analytic statistics /
  optimizer / router / historical versions (DIRECTIVE §31 growth panel)? Only H3 records a partial breakdown today.

## kb/disagreements.md
- (none)
