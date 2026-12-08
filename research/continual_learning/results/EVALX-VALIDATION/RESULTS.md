# EVALX-VALIDATION — results (EVAL-HARDEN, 2026-12-08)

Manifest: `experiments/EVALX-VALIDATION/manifest.json` (registered 22:09 UTC before running, sha256 `d09d72c9…`;
registry events registered → started → completed → deviation). Run 22:09–22:30 UTC on CPU 55 (evaluator + learner
child alternating, 1 thread). 24/24 cells DONE, 0 failed: {CI-gauss 20 tasks, S3-comp 50 + 20 held-out} ×
{analytic-rf1024, replay, finetune-adam} × {seeds 0, 1, 2 (public), 1 sealed seed (commitment only)}.
Raw artefacts per cell in `<config>__<seed>/`; tables generated from them: `SUMMARY.md` (from
`metrics.recomputed.json`), `COMPARISON.md` / `comparison.json` (`experiments/EVALX-VALIDATION/compare.py`).

| hypothesis | verdict | evidence |
|---|---|---|
| H1 R equals in-process run_stream (bitwise for analytic; MLPs up to float32 batch effects) | **holds, stronger than predicted**: all 18 dev cells bitwise for all three learners (max diff 0.0 over 400 / 2,500 cells each; held-out scores too); also bitwise equal to the session-1 stored runs | [EMP-ours] COMPARISON.md |
| H2 kill-and-restart outputs bitwise | **holds**: 48/48 checks (mid + final), runs restarted mid-way have R identical to uninterrupted runs | [EMP-ours] */checks.json |
| H3 evalx metrics = clr.metrics.summarize up to the documented definitional difference | **held only after a defect fix**: acc_final, forgetting_max, BWT, learning_acc identical; `forgetting_mean` differed by up to 0.0216 because clr.metrics did not clip negative best−final values (defect, fixed in src/clr/metrics.py, CHANGELOG v1.3 §5); after the fix identical on 18/18 cells. The diag-vs-row difference is 0 for these learners (end_task does not change predictions) | [EMP-ours] comparison.json; [CODE src/clr/metrics.py:50] |
| H4 no leak / purity / canary / persistence flag on honest learners | **holds** for canary (0/24), purity (24/24 clean), persistence (0 mismatches), overlap / surrogate (0/24); `privileged_context_in_x` raised on every S3-comp cell (descriptor columns 8–15, as designed). Deviation: v1.2's batch-dependence tolerance produced a false positive on all MLP cells (float32 arithmetic upcast to float64 outputs); fixed post hoc and recorded as a registry deviation; labels agreed 100% single vs mixed | [EMP-ours] */checks.json; CHANGELOG v1.3 §1 |

Other observations [EMP-ours, 4 seeds, mean [95% t-interval], SUMMARY.md]:
- Single-sample queries are never bitwise equal to mixed-batch outputs (0 of 840 rows; analytic ≤ 3.4e-15, MLP
  ≤ 5.7e-6 on logits), while mixed batches of 64 equal run_stream's per-task batches bitwise: the M = 1 BLAS path
  differs. Bit-exact protection claims must pin the query batch layout.
- Exact cumulative ridge (analytic-rf1024) misses the Level-3 milestones on CI-gauss (forgetting mean 0.0074
  [0.0036, 0.0112], worst 0.030) and shows worst TRANSIENT forgetting 0.48 [0.25, 0.71] R² on S3-comp although its
  final mean forgetting is 0.0037 and BWT +0.070.
- Replay / fine-tuning: CI-gauss forgetting mean 0.26 / 0.67; S3-comp 0.038 / 0.31 (R² scale, worst up to 1.11).
- §11 E with tolerance 0.005 (Level-3 milestone) is below the resolution of a 100-item sealed split; "lost under
  budget" counts are reported but should not be read as irreversible loss (open question Q-EVALX-2).
- Sealed cells: seeds appear only as commitments; the salt lives in `$CLR_SEALED_DIR` outside the repository on
  ephemeral storage for this session, so these 6 cells can be opened only while that directory survives.
