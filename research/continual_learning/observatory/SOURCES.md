# Observatory data sources — inventory (OBSERVATORY, session 2, 2026-12-08)

What every artefact family actually contains (inspected file by file with a shape scanner before any adapter was
written), how the observatory reads it, and what is not yet adapted. Paths are relative to
`research/continual_learning/`. "Adapter" = `observatory/adapters/<module>.py:<function>`.

Canonical model (`observatory/model.py`): a **Run** = learner x seed x stream with `R[k, i]` = score of task `i`
after training through task `row_time[k]`, higher is better, `NaN` = not evaluated; `learned_at[i]` = training index
of task i (legacy: `i`); `revised` mask (PROTOCOL v1 only). Cell states: not yet learned (row before `learned_at`),
not evaluated (NaN or evaluator failure), retained, regression (forgetting > tolerance, default 0.02), intentional
revision (mask). Forgetting `F = max(0, best earlier score of the task incl. its just-learned score - current)`.

## A. PROTOCOL v1 artefacts (adapter `evalx.load`)

| path | content (from `src/clr/evalx/runner.py`, CHANGELOG v1.1) | use |
|---|---|---|
| `experiments/REGISTRY.jsonl` | append-only events `{exp_id, version, event, time, git_commit, manifest_sha256, ...}`; at build time only E-A1b (`registered`, `started`) | overview tile + status column |
| `experiments/<ID>/manifest.json`, `MANIFEST.md` | DIRECTIVE §32 fields; BENCH E-B1..E-B12 are `registered-design` manifests not yet in the registry | experiment list ("manifest only") and drill-down links |
| `results/<ID>/<config>__<seed>/R.npz` | `R_<split>` (`R_sealed` scored), `R0_*`, `row_end`, `row_segment`, `mask_learned`, `mask_revised`, `mask_failed`, `drift_*`, `chance`, `learned_row`, `fresh_diag`, `fresh_pre` | R = `R_sealed`, failed cells -> NaN, `learned_at` from `mask_learned`, revised from `mask_revised`, time axis `row_end + 1` (events) |
| `.../cell.json`, `DONE.json`, `metrics.json`, `checks.json`, `resources.json` | cell description (config = learner label, seed info, negative-control flag), completion marker, evaluator metrics, integrity/persistence checks | label/seed/family ("negative control"); cells without `DONE.json` are listed as incomplete and never plotted. `metrics.json` / `checks.json` are linked but **not yet rendered** (no completed cell existed at build time) |
| `results/E-A1b/`, `results/bench_calibration/` | E-A1b raw rows in progress; BENCH tuning cells (`*__tune.json`) | **not adapted** (in progress / tuning, not measured results) |

## B. Legacy Round-1 retention matrices (adapter `legacy_r`, spec list `SPECS`)

| experiment id | files | per-file content | notes |
|---|---|---|---|
| R1-IMPLN-cls / -comp | `results/baselines_sanity/runs/{cls,comp}/<learner>__s<seed>.json` (87 / 78 files; 29 / 26 learners x 3 seeds) | `learner_label`, `seed`, `kwargs`, `hp`, `result` = `clr.core.RunResult` (`R` T_eval x T with **future tasks evaluated zero-shot**, `eval_rows`, `curves` (9-point within-task curves), `resources` per row: `n_params_total/active`, `persistent_bytes`, `stored_samples`, `train_flops`), `diagnostics_end` (`eff_rank`, `dormant_frac` per layer, ...) | **these files are excluded by the repository `.gitignore` rule `runs/`: they are not in git.** The page marks them "excluded by .gitignore". `diag` = last curve point |
| R1-H3-{cig,comp,facts,perm} | `proposals/H3/results/streams/<stream>__<learner>__<seed>.json` | `result` (RunResult, 10 x 100), `audit` (`audit_max_abs`, `audit_bitwise_frac`, argmax flips on protected probes), `routing_acc`, `heldout_scores`, `test_resid_frac_every10`, `log` | `psp-oracle` = oracle routing (⚑). `streams_dropped_mech/` (3 files) **not adapted** (team dropped the stream) |
| R1-H3-capacity | `proposals/H3/results/capacity/<config>__<seed>.json` | `config`, `seed`, `result`, `n_params`, `audit` | |
| R1-H2-general-{ci,comp,mech} | `proposals/H2/proto/results/general_<stream>_<learner>_s<seed>[_regiongate].json` | top-level `R`, `eval_rows`, `diag`, `pre`, `fresh_diag`, `fresh_pre` (fresh learner on the same tasks), `resources` (final dict), `probe_log` (per eval row: `n_checked`, `n_bit_identical`, max diff), `psm`, `locked_frac_by_task` | probe logs -> bitwise checks; `locked_frac_by_task` -> free capacity |
| R1-WORLDS-sup-T100_V20 / -T1000_V50 | `results/worlds/supervised/<cfg>_codes/<learner>_s<seed>.json` | `R` (NaN for future tasks), `R_ood`, `eval_rows`, `diag`, `resources` per row, `sequence` (variant per task), `summary` | context codes given to learners (⚑) |
| R1-WORLDS-stage9 | `results/worlds/stage9/h{0,1}_<learner>_s<seed>.json` | `R`, `R_ood`, `eval_rows`, `summary` | file prefix h0/h1 = history input off/on, appended to the label |
| R1-WORLDS-control-* | `results/worlds/control/<cfg>/<agent>_s<seed>.json` | `R` (normalised return, 4 x T), `R_unseen` (zero-shot return on unseen objectives), `R_raw`, `diag`, `train_return`, `resources` | `calib_*.json` (oracle/random returns used for normalisation) **not adapted** |
| R1-X1-exp1 / -exp2 | `proposals/X1/proto/results/exp{1,2}_seed<k>_<methods>.json` | `yvar`, `n_tasks`, `methods.<m>.R` (100 x 100 **MSE, lower is better**), `memory`, `growth`, `checks` (joint-ridge diff, restart) | observatory transform: score = 1 - MSE / yvar (declared on every page). Seeds >= 100 are dev seeds, skipped. Some baseline entries have no `R` (summaries only) and are skipped. `exp3_*` (changed tasks), `exp1_long_*`, `dev_tune_*` **not adapted** |
| R1-X2-a / -a2 / -growth-{d6,d14} | `proposals/X2/proto/results/{a,a2,growth/d*}/<method>_s<seed>.json` | ragged `R` (row k covers the first `ckpts[k]` tasks), `ckpts`, `diag`, `heldout` (novel configurations per checkpoint), `size`, `active_params`, `structure_recovery` | rows padded with NaN. `b/` (regime switching), `c/` (hash memory), `check_exact.json` handled below; `lace_state_s*.npz` = resume states |
| R1-H1-E4-{comp,cigauss,digits} | `proposals/H1/results/E4_<stream>_<variant>.json` (list of rows) | per row: `learner`, `config`, `seed`, `R`, `eval_rows`, `diag`, `heldout_rows`, `resources` (final) | label = `config`. `E4_tune_*`, `E4_routed_lam_sweep.json` (tuning) skipped |

## C. Legacy artefacts without retention matrices (adapter `legacy_other`)

| id | files | content used | not used |
|---|---|---|---|
| R1-E-A1 | `results/E-A1/rows_{0,1,2}.json` | per row: `kind, d, lam, n, kappa_A, tol_f64`, `<solver>_relW / _relpred / _failed` for ridge/cholrls/rlsinv f64/f32. Pre-registered criterion: `ridge_f64_relW <= tol_f64` | `rows.jsonl` (same rows), logs |
| R1-RETG-determinism | `results/retention/determinism.json` | `fresh_process_verifier.<cfg>`: verdict, bitwise count, max_abs, max ulp | per-op digests (`runs.*.stats`), `examples.json` (RET-G worked examples) |
| R1-IMPLN-projection | `results/baselines_sanity/projection_check.json` | `drift_protected_inputs` per projection/optimizer config | `summary.json`, `hp_choice.json`, `dev/` (tuning) |
| R1-H3-restart | `proposals/H3/results/restart.json` | `all_bitwise`, `max_abs_diff` per learner/seed | `exact.json`, `superpos.json` (theory checks), `tables.md` |
| R1-X1-restart | `proposals/X1/proto/results/exp1_*_restart_seed*.json` | `max_abs_diff` (no criterion in source) | |
| R1-X2-exact | `proposals/X2/proto/results/check_exact.json` | flags `restart_pred_bitwise_equal`, `order_invariance_counts_equal`, `ridge_incremental_vs_batch_stats_bitwise` with their max-diff fields | |
| R1-X3-persistence | `proposals/X3/proto/results/fml_s0_v{1,2}_persistence_check.json` | `fresh_process_max_abs_pred_diff`, `batch_vs_incremental_max_rel_diff` | `fml_*.npz/_raw.npy/_prov.json/_refpred.json` (state, raw archive) |
| R1-H1-exactness | `proposals/H1/results/E0_exactness.json`, `E6_persistence.json` | `rel_diff_vs_joint`; `reload/resume/batch_composition_bit_identical` flags | E1 storage, E2 capacity curves, E3 interference, E8, E9 **not adapted** |
| R1-H2-persist, R1-H2-facts | `persist_s*.json`, `facts_*.json` | fresh-process bit-identical counts; fact-stream probe logs (only `R_final` stored: no heatmap possible) | `saturation_*`, `drift_*`, `tune_*` **not adapted** |
| R1-ICL-E1 | `results/icl/E1.json` | per row: `orth`, `retention`, `err_w`, `bound_ok`, `git_rev` | trajectories, OGD, E1b, E2 |
| R1-ICL-E4 | `results/icl/E4.json` | `params_at` (parameters after 1..1000 tasks) per learner / r* / seed | E3, E5-E8 summary rows (`acc_final`, `forgetting_max`, ...): **not adapted** — they have no R matrix, so hard ICL appears in no per-stream comparison |
| R1-H2-growth | `proposals/H2/proto/results/growth_*_s*.json` | `growth[]`: experiences, `bytes_sparse`, `locked`, novel facts | |
| R1-WORLDS-mechlib | `results/worlds/growth/mechlib_s*.json` | rows over (M, V): `modules` vs `distinct_var_mech_pairs`, `persistent_bytes` (oracle routing) | `growth_s*.json` (d* vs V, M) |
| R1-WORLDS-revision | `results/worlds/revision/revision_s*.json` | per learner per task: `r2_current_all`, `r2_old_tasks_stable_vars` | `phases` |
| R1-X3-main, R1-X3-check | `proposals/X3/proto/results/main_s*_v2.json`, `check_T4_v2.json` | `per_seg.<method>.modules / storage`, `n_true_mechanisms`; false/true spawns per tau | v1 files (superseded), `final.events` (could give time-to-discovery), plans, `stress_*` |
| — | `results/worlds/ident/ident_s*.json` (causal identification: AUROC, SHD) | **not adapted** | |
| repro | `reviews/repro/*_INDEX.md` (adapter `repro.load`) | markdown table rows with a verdict/status column, shown verbatim; class by keyword rule | per-claim reports |

## D. Findings made while inventorying

- `results/baselines_sanity/runs/` (165 raw run files behind the IMPL-N report) is excluded by the repository-level
  `.gitignore` rule `runs/`: the per-run R matrices are not in the repository; only `summary.json`/`TABLES.md` are.
  [CODE .gitignore:6 at the build's HEAD] — see KB_ENTRIES.md.
- No legacy artefact stores a revision mask; X1 stores MSE (lower is better); X2 stores ragged rows; H2 fact streams
  store only the final row. Legacy clr streams score future tasks zero-shot (shown as "not yet learned", value kept
  in the source).
