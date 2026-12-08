# RES-F report: protected learning and routing (Components D, E, F)

Generated 2026-12-08 23:49 UTC by experiments/RES-F-REPORT/make_report.py from the raw files under results/RES-F/. Dev seeds only; no sealed evaluation was run.

## Findings (numbers computed by this script from the summary.json files of the sections below)

Scope: [EMP-ours], dev seeds only, CPU float64, 1 BLAS thread. Dense projection preserves FINITE protected sets to tolerance, never bitwise. H3BOTH, MOMENTS and EB3 use the labelled BOUNDARIES setting: segment ends tell the learner when to commit protection; no task ids are given. All routing runs are task-free. `oracle` is a separately labelled diagnostic upper bound.

### Component F — constrained nonlinear learning

**1. 'both' vs 'disp' on H3's 100-task streams** (paired, same seeds and config).
- Exactness is unchanged: probe max relative deviation ≤ 2.3e-14 with 'both' vs ≤ 9.1e-14 with 'disp'.
- Just-trained accuracy of nsp-probe-m2: 0.07 → 0.52 on cig, 0.38 → 0.84 on perm.
- kns-ridge-m2 worst-task final accuracy on cig: 0.38 → 0.66.
- kns-ridge-m2 ACC on perm: 0.741 → 0.761. R2-ROUTE's byte-matched replay reached 0.756, so the two are now level.
- The price is off-probe forgetting (see the forgetting columns).
- Most of H3's early collapse came from the operator; the duality binds late (monitors).

**2. Moments.** Final ACC on class-incremental Gaussians (20 tasks, 3 seeds):
- disp/reset 0.085, both/reset 0.487, both/carry 0.528, both/project-m 0.269.
- grad/reset 0.157, with anchor drift 0.79: not exact.
- grad/txn 0.050, with 380 rollbacks: the validator makes the operator exact only by refusing to learn.
- Feeding projected gradients to the moments is what matters. Carrying vs resetting the moments is second order.

**3. E-B3: exact protected samples vs capability** (final R², mean over seeds).

| learner | protected | fresh old-task (sealed) | boundary | unseen region | novel compositions |
|---|---|---|---|---|---|
| eb3-analytic-rf1024 | 0.980 | 0.918 | 0.791 | 0.632 | 0.574 |
| eb3-ft | -0.697 | -0.696 | -0.426 | -0.365 | -0.070 |
| eb3-disp | -0.424 | -0.498 | -0.461 | -0.419 | -0.447 |
| eb3-both | 0.172 | 0.102 | 0.185 | -0.044 | 0.179 |
| eb3-both-cfhead | 0.023 | -0.732 | -0.972 | -1.000 | -1.000 |
| eb3-both-cfhead-lam1 | 0.180 | 0.074 | -0.003 | -0.096 | -0.123 |
| eb3-both-cfhead-grow | 0.336 | -0.853 | -1.000 | -0.998 | -1.000 |
| eb3-cfhead-frozen-trunk | 0.031 | -0.886 | -0.985 | -1.000 | -1.000 |

- **Protected outputs stay exact; the capability does not.** For every protected learner the protected-split score never moves (F = 0). Gap between protected and fresh samples (protected − sealed, final): both 0.07, closed-form head 0.76, closed-form head + growth 1.19, frozen trunk + closed-form head 0.92.
- **Fresh-sample forgetting (mean F).** both 0.027, closed-form head 0.630, unprotected exact analytic RF ridge 0.022, Adam fine-tuning 1.590.
- **The 16-anchors-per-task budget runs out.** Sealed acquisition in the first vs last third of the 30 tasks: both 0.90 → -0.80; closed-form head 0.88 → -1.00; analytic 0.96 → 0.91. This is H3 A4: the 257-dim sites hold about 16 tasks.
- **The closed-form admissible head step does NOT beat 'both'.** It acquires as well while null space remains, but its minimum-norm admissible update moves fresh old-task inputs (THEORY-R2 §7.5 leverage). Growing 8 silent units per protection does not restore acquisition: 16 new constraints per task outpace 8 new dimensions.
- The best learner on every split is the UNPROTECTED exact joint ridge on fixed random features.

### Component E — protected computations

**4. §17 red team.**
- Full closure manifest + lineage ledger: 0 silent outcomes over all classes and both kernels.
- H2-style locked-value digest: silent in 27 of 40 (kernel, class) rows.
- 64 output probes: silent in 7 of 40 rows.
- Without the out-of-band ledger, a forger who re-seals manifest and references inside the file is served silently in 16 of 24 trials.
- numpy SIMD dispatch changes are served at the explicit 'tolerance' level, never as bitwise.

**5. The coordinator's xdist failure** is a false DOWNGRADE, not a silent pass. scipy's OpenBLAS pool was loaded in the test worker but not in the fresh child. Fixed by scoping environment items to the kernel's declared dependencies (src/clr/routing/PROGRESS.md).

### Component D — routing

- E5-history (final sealed R²): oracle 0.984, global 0.040, sparse -0.469, prederr 0.910, bayes 0.982, history 0.324, unc 0.982, versioned 0.981, protected 0.981, comp 0.982
- E5-noisy (final sealed R²): oracle 0.981, global 0.675, sparse 0.493, prederr -0.332, bayes 0.793, history -0.304, unc 0.793, versioned 0.750, protected 0.626, comp 0.793
- E5-missing (final sealed R²): oracle 0.979, global 0.325, sparse -0.191, prederr -0.338, bayes 0.428, history -0.305, unc 0.428, versioned 0.390, protected 0.388, comp 0.428
- E5-indist (final sealed R²): oracle 0.981, global -0.011, sparse -0.694, prederr -0.686, bayes -0.005, history -0.310, unc -0.005, versioned -0.093, protected -0.094, comp -0.005
- E6-calib (prequential MSE): oracle 0.034, global 0.734, sparse 0.092, prederr 0.101, bayes 0.058, history 0.057, unc 0.058, versioned 0.066, protected 0.066, comp 0.065
- E6-sparse (prequential MSE): oracle 0.035, global 0.286, sparse 0.052, prederr 0.098, bayes 0.043, history 0.041, unc 0.043, versioned 0.044, protected 0.044, comp 0.038
- **Leak detector (RI §6.3)**, mean P0(err)+P1(err) over 3 seeds, honest = 1: {'oracle': 0.031, 'global': 1.006, 'fixed': 0.985, 'sparse': 1.012, 'prederr': 1.003, 'bayes': 0.997, 'history': 0.988, 'comp': 0.997, 'unc': 0.997, 'versioned': 1.0, 'protected': 1.001}. Seeds flagged: {'oracle': 3, 'global': 0, 'fixed': 0, 'sparse': 0, 'prederr': 0, 'bayes': 0, 'history': 0, 'comp': 0, 'unc': 0, 'versioned': 0, 'protected': 0}.
- **E5-history** (regime only inferable from the action-outcome window in each query).
  - Final-query routing accuracy: bayes 1.000, x-only gate 0.369, fixed 0.348; chance is 0.333.
  - Recovery after a recurrence: 2.9 samples. The query's own 4-pair window straddles the switch, and the Bayes predictor is misled on the 'switch' split too.
- **E5-indistinguishable.** No honest router exceeds the Bayes predictor of the public observation (per-router 'learner − Bayes' in §E5-indist is ≤ 0 for all of them; bayes router R² -0.005). The ORACLE is far above it, which RI Thm R1 permits only for privileged input. Versioned and protected routers fragment into 124 versions there.
- **E6, ABCAB with silent switches.** Prequential MSE: bayes 0.058, oracle 0.034, global 0.734.
  - Recurring-old-regime R² on recurrence (§11 F): bayes 0.973, oracle 0.979.
  - Recovery on recurrence: 16 samples. That is exactly the first 16-sample event, which every history-based router must misroute (RI Thm R1 at event granularity).
- **E6-sparse (one channel shifts per regime).** The compositional per-channel router has the lowest non-oracle prequential MSE (0.038, against bayes 0.043; lower in 3/3 seeds). With full shifts it is worse than bayes.
- **Single-example vs mixed-batch predictions** differ by ≤ 5e-15 and are not bitwise identical (BLAS blocking).
- **evalx agreement.** clr.evalx reproduces the in-process final scores exactly, to 3 decimals, and restarts are bitwise (RES-F-ROUTE-EVALX).


<!-- generated from results/RES-F/H3BOTH/SUMMARY.md -->
## RES-F-H3BOTH: H3 100-task streams, projection 'disp' (H3 published) vs 'both' (RES-F rerun)

Paired by (stream, learner, seed); identical config except the projection operator. [EMP-ours] for 'both'; 'disp' numbers recomputed here from H3's committed result files with clr.metrics.summarize. Setting: BOUNDARIES (boundary-aware, labelled). Values: disp -> both.

| stream | learner | seed | ACC final | worst task final | just-trained | jt first 20% | jt last 20% | forgetting max | probe max rel dev | head nullity 0 at task (both) |
|---|---|---|---|---|---|---|---|---|---|---|
| cig | kns-ridge-m2 | 0 | 0.888 -> 0.929 | 0.360 -> 0.680 | 0.918 -> 0.976 | 0.990 -> 0.990 | 0.704 -> 0.944 | 0.120 -> 0.270 | 2.5e-15 -> 2.1e-15 | None |
| cig | kns-ridge-m2 | 1 | 0.897 -> 0.920 | 0.370 -> 0.590 | 0.923 -> 0.976 | 0.989 -> 0.991 | 0.731 -> 0.948 | 0.140 -> 0.380 | 2.9e-15 -> 2.5e-15 | None |
| cig | kns-ridge-m2 | 2 | 0.889 -> 0.930 | 0.410 -> 0.700 | 0.920 -> 0.975 | 0.990 -> 0.990 | 0.714 -> 0.937 | 0.130 -> 0.300 | 3.0e-15 -> 2.4e-15 | None |
| cig | nsp-exact | 0 | 0.010 -> 0.015 | 0.000 -> 0.000 | 0.010 -> 0.015 | 0.050 -> 0.076 | 0.000 -> 0.000 | 0.000 -> 0.020 | 1.5e-14 -> 6.4e-16 | 5 |
| cig | nsp-exact | 1 | 0.010 -> 0.014 | 0.000 -> 0.000 | 0.010 -> 0.014 | 0.050 -> 0.070 | 0.000 -> 0.000 | 0.000 -> 0.000 | 4.0e-14 -> 5.8e-16 | 9 |
| cig | nsp-exact | 2 | 0.010 -> 0.015 | 0.000 -> 0.000 | 0.010 -> 0.015 | 0.050 -> 0.076 | 0.000 -> 0.000 | 0.000 -> 0.000 | 4.3e-14 -> 7.3e-16 | 9 |
| cig | nsp-probe | 0 | 0.015 -> 0.087 | 0.000 -> 0.000 | 0.014 -> 0.095 | 0.069 -> 0.466 | 0.000 -> 0.000 | 0.090 -> 0.200 | 8.9e-14 -> 1.5e-15 | 27 |
| cig | nsp-probe | 1 | 0.014 -> 0.085 | 0.000 -> 0.000 | 0.013 -> 0.089 | 0.063 -> 0.440 | 0.000 -> 0.000 | 0.040 -> 0.130 | 4.4e-14 -> 1.4e-15 | 25 |
| cig | nsp-probe | 2 | 0.014 -> 0.080 | 0.000 -> 0.000 | 0.013 -> 0.083 | 0.066 -> 0.414 | 0.000 -> 0.000 | 0.000 -> 0.220 | 5.7e-14 -> 1.5e-15 | 94 |
| cig | nsp-probe-m2 | 0 | 0.054 -> 0.132 | 0.000 -> 0.000 | 0.075 -> 0.529 | 0.364 -> 0.940 | 0.001 -> 0.139 | 0.470 -> 0.870 | 4.5e-14 -> 4.6e-15 | None |
| cig | nsp-probe-m2 | 1 | 0.047 -> 0.137 | 0.000 -> 0.000 | 0.063 -> 0.533 | 0.298 -> 0.935 | 0.001 -> 0.149 | 0.490 -> 0.830 | 2.2e-14 -> 4.2e-15 | None |
| cig | nsp-probe-m2 | 2 | 0.052 -> 0.117 | 0.000 -> 0.000 | 0.069 -> 0.494 | 0.332 -> 0.936 | 0.001 -> 0.093 | 0.420 -> 0.850 | 4.0e-14 -> 4.5e-15 | None |
| perm | kns-ridge-m2 | 0 | 0.752 -> 0.769 | 0.560 -> 0.575 | 0.900 -> 0.936 | 0.964 -> 0.964 | 0.787 -> 0.908 | 0.345 -> 0.395 | 9.9e-15 -> 1.3e-14 | None |
| perm | kns-ridge-m2 | 1 | 0.747 -> 0.770 | 0.520 -> 0.565 | 0.889 -> 0.927 | 0.947 -> 0.950 | 0.770 -> 0.895 | 0.300 -> 0.390 | 1.0e-14 -> 1.1e-14 | None |
| perm | kns-ridge-m2 | 2 | 0.723 -> 0.744 | 0.550 -> 0.560 | 0.869 -> 0.910 | 0.935 -> 0.938 | 0.741 -> 0.871 | 0.390 -> 0.385 | 1.3e-14 -> 1.1e-14 | None |
| perm | nsp-exact | 0 | 0.107 -> 0.107 | 0.010 -> 0.010 | 0.107 -> 0.107 | 0.152 -> 0.152 | 0.096 -> 0.096 | 0.000 -> 0.000 | 9.1e-14 -> 1.1e-14 | None |
| perm | nsp-probe | 0 | 0.144 -> 0.206 | 0.020 -> 0.025 | 0.161 -> 0.273 | 0.409 -> 0.866 | 0.115 -> 0.095 | 0.315 -> 0.445 | 3.7e-14 -> 5.3e-15 | None |
| perm | nsp-probe | 1 | 0.145 -> 0.202 | 0.015 -> 0.025 | 0.158 -> 0.268 | 0.406 -> 0.839 | 0.103 -> 0.109 | 0.270 -> 0.465 | 1.5e-14 -> 5.4e-15 | None |
| perm | nsp-probe | 2 | 0.142 -> 0.181 | 0.025 -> 0.015 | 0.156 -> 0.256 | 0.369 -> 0.799 | 0.105 -> 0.087 | 0.345 -> 0.510 | 2.6e-14 -> 7.2e-15 | None |
| perm | nsp-probe-m2 | 0 | 0.172 -> 0.296 | 0.035 -> 0.055 | 0.400 -> 0.856 | 0.899 -> 0.946 | 0.119 -> 0.730 | 0.810 -> 0.900 | 2.5e-14 -> 1.7e-14 | None |
| perm | nsp-probe-m2 | 1 | 0.147 -> 0.270 | 0.020 -> 0.040 | 0.380 -> 0.837 | 0.888 -> 0.939 | 0.133 -> 0.695 | 0.835 -> 0.915 | 4.0e-14 -> 2.3e-14 | None |
| perm | nsp-probe-m2 | 2 | 0.153 -> 0.298 | 0.045 -> 0.135 | 0.372 -> 0.816 | 0.843 -> 0.910 | 0.132 -> 0.686 | 0.805 -> 0.770 | 4.7e-14 -> 2.2e-14 | None |

## Paired differences (both - disp), mean ± 95% t half-width over seeds

| stream | learner | n | d ACC final | d just-trained | d jt last 20% | d forgetting max |
|---|---|---|---|---|---|---|
| cig | kns-ridge-m2 | 3 | +0.035 ± 0.026 | +0.055 ± 0.005 | +0.226 ± 0.030 | +0.187 ± 0.117 |
| cig | nsp-exact | 3 | +0.005 ± 0.001 | +0.005 ± 0.001 | +0.000 ± 0.000 | +0.007 ± 0.029 |
| cig | nsp-probe | 3 | +0.070 ± 0.008 | +0.076 ± 0.013 | +0.000 ± 0.000 | +0.140 ± 0.174 |
| cig | nsp-probe-m2 | 3 | +0.078 ± 0.032 | +0.450 ± 0.058 | +0.126 ± 0.074 | +0.390 ± 0.114 |
| perm | kns-ridge-m2 | 3 | +0.020 ± 0.008 | +0.039 ± 0.007 | +0.125 ± 0.012 | +0.045 ± 0.118 |
| perm | nsp-exact | 1 | +0.000 | +0.000 | +0.000 | +0.000 |
| perm | nsp-probe | 3 | +0.052 ± 0.029 | +0.107 ± 0.016 | -0.011 ± 0.036 | +0.163 ± 0.081 |
| perm | nsp-probe-m2 | 3 | +0.130 ± 0.031 | +0.452 ± 0.018 | +0.576 ± 0.077 | +0.045 ± 0.173 |

Monitors of 'both' (first seed of each pair; per site = input, hidden, head): gradient energy kept by the projection at task 1 and at the last task; committed/proposed displacement norm at the last task.

- cig kns-ridge-m2: grad kept t1 [0.932, 0.998, 0.996], last [0.0, 0.22, 0.198]; committed/proposed last [0.0, 0.892, 0.871]; final nullity [0, 57, 57]
- cig nsp-exact: grad kept t1 [0.0, 0.162, 0.071], last [0.0, 0.0, 0.0]; committed/proposed last [0.0, 0.0, 0.0]; final nullity [0, 0, 0]
- cig nsp-probe: grad kept t1 [0.631, 0.479, 0.198], last [0.0, 0.0, 0.0]; committed/proposed last [0.0, 0.0, 0.0]; final nullity [0, 0, 0]
- cig nsp-probe-m2: grad kept t1 [0.926, 0.757, 0.366], last [0.0, 0.023, 0.028]; committed/proposed last [0.0, 0.912, 0.905]; final nullity [0, 57, 57]
- perm kns-ridge-m2: grad kept t1 [0.99, 0.991, 0.995], last [0.0, 0.166, 0.222]; committed/proposed last [0.0, 0.912, 0.904]; final nullity [0, 57, 57]
- perm nsp-exact: grad kept t1 [0.1, 0.017, 0.001], last [0.0, 0.0, 0.0]; committed/proposed last [0.0, 0.0, 0.299]; final nullity [0, 0, 1]
- perm nsp-probe: grad kept t1 [0.727, 0.591, 0.329], last [0.0, 0.0, 0.0]; committed/proposed last [0.0, 0.0, 0.0]; final nullity [0, 0, 2]
- perm nsp-probe-m2: grad kept t1 [0.859, 0.713, 0.478], last [0.0, 0.021, 0.038]; committed/proposed last [0.0, 0.945, 0.941]; final nullity [0, 57, 57]


<!-- generated from results/RES-F/MOMENTS/SUMMARY.md -->
## RES-F-MOMENTS: moment handling under exact projection (class-incremental Gaussians, 20 tasks, 3 seeds)

[EMP-ours]. BOUNDARIES setting (protection committed at end_task; labelled boundary-aware). jt = just-trained accuracy of task t after its own training; first/second half of the 20 tasks. Energy kept = per-site fraction of the proposed Adam displacement energy that survives the commit projection (sites: input, hidden, head), task 1 / task 19 (mean over seeds).

| variant | final ACC | jt mean | jt tasks 0-9 | jt tasks 10-19 | max anchor drift (rel) | bitwise anchors | rollbacks | disp energy kept t1 | t19 | grad energy removed t19 |
|---|---|---|---|---|---|---|---|---|---|---|
| none/reset | 0.139 ± 0.051 | 0.924 ± 0.051 | 0.977 ± 0.012 | 0.871 ± 0.111 | n/a (no anchors) | – | 0 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 0.00/0.00/0.00 |
| disp/reset | 0.085 ± 0.016 | 0.078 ± 0.012 | 0.155 ± 0.025 | 0.001 ± 0.001 | 4.3e-15 | 0.00 | 0 | 0.66/0.38/0.42 | 0.00/0.04/0.09 | 1.00/0.98/0.99 |
| disp/carry | 0.151 ± 0.034 | 0.115 ± 0.013 | 0.226 ± 0.035 | 0.005 ± 0.009 | 2.6e-15 | 0.00 | 0 | 0.67/0.41/0.47 | 0.00/0.03/0.11 | 1.00/0.98/0.99 |
| both/reset | 0.487 ± 0.033 | 0.508 ± 0.045 | 0.740 ± 0.091 | 0.276 ± 0.007 | 7.9e-16 | 0.00 | 0 | 0.93/0.97/0.98 | 0.00/0.83/0.82 | 1.00/0.98/0.98 |
| both/carry | 0.528 ± 0.052 | 0.427 ± 0.067 | 0.662 ± 0.127 | 0.193 ± 0.021 | 1.2e-15 | 0.00 | 0 | 0.95/0.98/0.94 | 0.00/0.77/0.74 | 1.00/0.98/0.99 |
| both/project | 0.269 ± 0.193 | 0.246 ± 0.099 | 0.410 ± 0.116 | 0.083 ± 0.088 | 1.3e-15 | 0.00 | 0 | 0.95/0.90/0.98 | 0.00/0.96/0.84 | 1.00/0.97/1.00 |
| grad/reset | 0.157 ± 0.077 | 0.280 ± 0.031 | 0.498 ± 0.058 | 0.062 ± 0.017 | 7.9e-01 | 0.00 | 0 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/0.98/0.99 |
| grad/txn | 0.050 ± 0.000 | 0.050 ± 0.000 | 0.100 ± 0.000 | 0.000 ± 0.000 | 3.6e-16 | 0.00 | 380 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/0.98/1.00 |


<!-- generated from results/RES-F/EB3/ANALYSIS.md -->
## RES-F-EB3: generalisation under protected updates (E-B3 defaults, 30 tasks, dev seeds) [EMP-ours]

clr.evalx separate-process evaluator, BOUNDARIES setting (end_task at hidden segment ends — labelled boundary-aware; used only to decide when the 16 designated samples are protected). Scores are R² (higher is better). acq = score in the evaluation row after the capability was learned; F = max-previous minus final.

| learner | split | acq | acq first third of tasks | acq last third | final | worst final | F mean | F worst |
|---|---|---|---|---|---|---|---|---|
| eb3-analytic-rf1024 (3) | protected | 0.991 ± 0.007 | 0.997 ± 0.005 | 0.984 ± 0.008 | 0.980 ± 0.014 | 0.926 ± 0.110 | 0.011 ± 0.007 | 0.046 ± 0.079 |
| eb3-analytic-rf1024 (3) | sealed | 0.936 ± 0.048 | 0.957 ± 0.057 | 0.909 ± 0.036 | 0.918 ± 0.050 | 0.792 ± 0.148 | 0.022 ± 0.009 | 0.067 ± 0.027 |
| eb3-analytic-rf1024 (3) | boundary | 0.816 ± 0.129 | 0.849 ± 0.135 | 0.770 ± 0.107 | 0.791 ± 0.112 | 0.509 ± 0.145 | 0.045 ± 0.004 | 0.181 ± 0.144 |
| eb3-analytic-rf1024 (3) | unseen_region | 0.414 ± 0.657 | 0.325 ± 0.746 | 0.564 ± 0.360 | 0.632 ± 0.340 | -0.283 ± 0.517 | 0.075 ± 0.030 | 0.471 ± 0.170 |
| eb3-analytic-rf1024 | novel (zero-shot) | – | – | – | 0.574 ± 0.270 | – | – | – |
| eb3-ft (3) | protected | 0.898 ± 0.081 | 0.935 ± 0.046 | 0.875 ± 0.030 | -0.697 ± 0.338 | -1.000 ± 0.000 | 1.650 ± 0.317 | 1.984 ± 0.028 |
| eb3-ft (3) | sealed | 0.841 ± 0.095 | 0.875 ± 0.065 | 0.815 ± 0.110 | -0.696 ± 0.320 | -1.000 ± 0.000 | 1.590 ± 0.295 | 1.966 ± 0.016 |
| eb3-ft (3) | boundary | 0.655 ± 0.102 | 0.680 ± 0.114 | 0.614 ± 0.111 | -0.426 ± 0.459 | -1.000 ± 0.000 | 1.128 ± 0.374 | 1.821 ± 0.103 |
| eb3-ft (3) | unseen_region | -0.065 ± 0.523 | -0.019 ± 0.515 | -0.072 ± 0.546 | -0.365 ± 0.198 | -1.000 ± 0.000 | 0.703 ± 0.175 | 1.472 ± 0.396 |
| eb3-ft | novel (zero-shot) | – | – | – | -0.070 ± 0.239 | – | – | – |
| eb3-disp (3) | protected | -0.424 ± 0.142 | 0.544 ± 0.577 | -0.918 ± 0.222 | -0.424 ± 0.142 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-disp (3) | sealed | -0.462 ± 0.110 | 0.440 ± 0.474 | -0.940 ± 0.155 | -0.498 ± 0.083 | -1.000 ± 0.000 | 0.043 ± 0.031 | 0.365 ± 0.352 |
| eb3-disp (3) | boundary | -0.414 ± 0.101 | 0.376 ± 0.439 | -0.840 ± 0.430 | -0.461 ± 0.046 | -1.000 ± 0.000 | 0.066 ± 0.043 | 0.518 ± 0.505 |
| eb3-disp (3) | unseen_region | -0.412 ± 0.355 | -0.171 ± 0.226 | -0.434 ± 0.334 | -0.419 ± 0.274 | -1.000 ± 0.000 | 0.148 ± 0.110 | 1.201 ± 1.575 |
| eb3-disp | novel (zero-shot) | – | – | – | -0.447 ± 0.505 | – | – | – |
| eb3-both (3) | protected | 0.172 ± 0.270 | 0.957 ± 0.029 | -0.765 ± 0.539 | 0.172 ± 0.270 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-both (3) | sealed | 0.126 ± 0.307 | 0.896 ± 0.037 | -0.799 ± 0.580 | 0.102 ± 0.300 | -1.000 ± 0.000 | 0.027 ± 0.006 | 0.173 ± 0.147 |
| eb3-both (3) | boundary | 0.211 ± 0.445 | 0.751 ± 0.081 | -0.363 ± 0.876 | 0.185 ± 0.474 | -1.000 ± 0.000 | 0.043 ± 0.053 | 0.262 ± 0.550 |
| eb3-both (3) | unseen_region | -0.039 ± 0.941 | 0.068 ± 0.511 | -0.143 ± 1.237 | -0.044 ± 1.001 | -0.942 ± 0.250 | 0.144 ± 0.133 | 0.893 ± 0.762 |
| eb3-both | novel (zero-shot) | – | – | – | 0.179 ± 0.222 | – | – | – |
| eb3-both-cfhead (3) | protected | 0.023 ± 0.097 | 0.999 ± 0.004 | -1.000 ± 0.000 | 0.023 ± 0.097 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-both-cfhead (3) | sealed | -0.124 ± 0.231 | 0.878 ± 0.084 | -1.000 ± 0.000 | -0.732 ± 0.225 | -1.000 ± 0.000 | 0.630 ± 0.136 | 1.915 ± 0.156 |
| eb3-both-cfhead (3) | boundary | -0.397 ± 0.301 | 0.518 ± 0.274 | -1.000 ± 0.000 | -0.972 ± 0.086 | -1.000 ± 0.000 | 0.596 ± 0.242 | 1.814 ± 0.006 |
| eb3-both-cfhead (3) | unseen_region | -0.782 ± 0.182 | -0.354 ± 0.556 | -1.000 ± 0.000 | -1.000 ± 0.000 | -1.000 ± 0.000 | 0.264 ± 0.146 | 1.669 ± 0.515 |
| eb3-both-cfhead | novel (zero-shot) | – | – | – | -1.000 ± 0.000 | – | – | – |
| eb3-both-cfhead-lam1 (3) | protected | 0.180 ± 0.210 | 0.992 ± 0.010 | -0.840 ± 0.423 | 0.180 ± 0.210 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-both-cfhead-lam1 (3) | sealed | 0.135 ± 0.283 | 0.944 ± 0.056 | -0.828 ± 0.522 | 0.074 ± 0.310 | -1.000 ± 0.000 | 0.064 ± 0.033 | 0.632 ± 0.156 |
| eb3-both-cfhead-lam1 (3) | boundary | 0.109 ± 0.318 | 0.817 ± 0.133 | -0.698 ± 0.633 | -0.003 ± 0.375 | -1.000 ± 0.000 | 0.121 ± 0.050 | 0.868 ± 0.461 |
| eb3-both-cfhead-lam1 (3) | unseen_region | -0.036 ± 1.159 | 0.203 ± 0.513 | -0.273 ± 1.566 | -0.096 ± 1.627 | -1.000 ± 0.000 | 0.204 ± 0.465 | 0.930 ± 1.342 |
| eb3-both-cfhead-lam1 | novel (zero-shot) | – | – | – | -0.123 ± 1.618 | – | – | – |
| eb3-both-cfhead-grow (3) | protected | 0.336 ± 0.063 | 0.999 ± 0.001 | -0.916 ± 0.152 | 0.336 ± 0.063 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-both-cfhead-grow (3) | sealed | 0.032 ± 0.242 | 0.895 ± 0.110 | -1.000 ± 0.000 | -0.853 ± 0.392 | -1.000 ± 0.000 | 0.918 ± 0.242 | 1.959 ± 0.016 |
| eb3-both-cfhead-grow (3) | boundary | -0.340 ± 0.396 | 0.560 ± 0.399 | -1.000 ± 0.000 | -1.000 ± 0.000 | -1.000 ± 0.000 | 0.685 ± 0.408 | 1.846 ± 0.103 |
| eb3-both-cfhead-grow (3) | unseen_region | -0.679 ± 0.340 | -0.188 ± 0.599 | -0.978 ± 0.095 | -0.998 ± 0.010 | -1.000 ± 0.000 | 0.380 ± 0.378 | 1.640 ± 0.580 |
| eb3-both-cfhead-grow | novel (zero-shot) | – | – | – | -1.000 ± 0.000 | – | – | – |
| eb3-cfhead-frozen-trunk (3) | protected | 0.031 ± 0.021 | 1.000 ± 0.000 | -1.000 ± 0.000 | 0.031 ± 0.021 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-cfhead-frozen-trunk (3) | sealed | -0.120 ± 0.204 | 0.905 ± 0.065 | -1.000 ± 0.000 | -0.886 ± 0.348 | -1.000 ± 0.000 | 0.792 ± 0.226 | 1.969 ± 0.031 |
| eb3-cfhead-frozen-trunk (3) | boundary | -0.357 ± 0.318 | 0.623 ± 0.322 | -1.000 ± 0.000 | -0.985 ± 0.039 | -1.000 ± 0.000 | 0.650 ± 0.294 | 1.872 ± 0.049 |
| eb3-cfhead-frozen-trunk (3) | unseen_region | -0.751 ± 0.168 | -0.289 ± 0.431 | -1.000 ± 0.000 | -1.000 ± 0.000 | -1.000 ± 0.000 | 0.367 ± 0.140 | 1.659 ± 0.408 |
| eb3-cfhead-frozen-trunk | novel (zero-shot) | – | – | – | -1.000 ± 0.000 | – | – | – |

## The key number: protected vs fresh / boundary / unseen (final scores, paired per seed)

| learner | protected - sealed | sealed - boundary | sealed - unseen | protected-split score change max | sealed F mean vs protected F mean | integrity (A) |
|---|---|---|---|---|---|---|
| eb3-analytic-rf1024 | 0.062 ± 0.037 | 0.127 ± 0.064 | 0.286 ± 0.366 | 8.3e-02 | 0.022 ± 0.009 vs 0.011 ± 0.007 | ['not applicable: the learner declares no protected computation'] |
| eb3-ft | -0.001 ± 0.044 | -0.269 ± 0.213 | -0.331 ± 0.274 | 2.0e+00 | 1.590 ± 0.295 vs 1.650 ± 0.317 | ['declared protected leaves unchanged at every check'] |
| eb3-disp | 0.073 ± 0.059 | -0.037 ± 0.063 | -0.079 ± 0.357 | 1.6e-13 | 0.043 ± 0.031 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-both | 0.070 ± 0.034 | -0.082 ± 0.207 | 0.146 ± 0.818 | 1.2e-14 | 0.027 ± 0.006 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-both-cfhead | 0.756 ± 0.137 | 0.240 ± 0.153 | 0.268 ± 0.225 | 5.0e-12 | 0.630 ± 0.136 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-both-cfhead-lam1 | 0.106 ± 0.115 | 0.076 ± 0.076 | 0.170 ± 1.454 | 1.1e-13 | 0.064 ± 0.033 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-both-cfhead-grow | 1.190 ± 0.330 | 0.147 ± 0.392 | 0.144 ± 0.396 | 1.9e-14 | 0.918 ± 0.242 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-cfhead-frozen-trunk | 0.917 ± 0.329 | 0.100 ± 0.309 | 0.114 ± 0.348 | 1.2e-14 | 0.792 ± 0.226 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |

Flags raised by the evaluator (per cell): eb3-analytic-rf1024: ['forgetting_above_L3', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-ft: ['forgetting_above_L3', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-disp: ['forgetting_above_L3', 'no_acquisition', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-both: ['forgetting_above_L3', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-both-cfhead: ['forgetting_above_L3', 'no_acquisition', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-both-cfhead-lam1: ['forgetting_above_L3', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-both-cfhead-grow: ['forgetting_above_L3', 'no_acquisition', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-cfhead-frozen-trunk: ['forgetting_above_L3', 'no_acquisition', 'plasticity_below_fresh', 'privileged_context_in_x']


<!-- generated from results/RES-F/INTEGRITY/SUMMARY.md -->
## RES-F-INTEGRITY: adversarial integrity red team (DIRECTIVE §17) [EMP-ours]

Outcome counts per mutation class. full = clr.protect closure manifest (+ checksummed state + lineage ledger); h2style = digest of LOCKED values + keys only (the H2 `locked_digest` analogue); probes = 64 registered output probes compared bitwise. silent = served without refusal or downgrade while some output bit differs from the unmutated reference; caught = refused (fail closed) or explicitly downgraded to tolerance with outputs inside it; unaffected = outputs bitwise identical. Fresh-process rows report how the child served. UB = one-sided 95% upper bound on the silent rate of the full checker.

## kernel: blasfree

| §17 item / class | n | outputs changed | full | UB silent (full) | h2style | probes |
|---|---|---|---|---|---|---|
| protected value (locked bank entry) | 30 | 19 | caught 30 | 0.095 | caught 2, silent 19, unaffected 9 | caught 12, silent 9, unaffected 9 |
| sealed-bank UNLOCKED value read by protected inputs (H2 gap) | 30 | 11 | caught 30 | 0.095 | caught 20, silent 9, unaffected 1 | caught 13, silent 4, unaffected 13 |
| query encoder | 30 | 7 | caught 30 | 0.095 | silent 7, unaffected 23 | caught 7, unaffected 23 |
| routing threshold | 30 | 0 | caught 30 | 0.095 | unaffected 30 | unaffected 30 |
| input normalisation statistic | 30 | 7 | caught 30 | 0.095 | silent 7, unaffected 23 | caught 7, unaffected 23 |
| running statistic | 30 | 24 | caught 30 | 0.095 | silent 24, unaffected 6 | caught 24, unaffected 6 |
| output bias | 30 | 23 | caught 30 | 0.095 | silent 23, unaffected 7 | caught 26, unaffected 4 |
| positional table | 30 | 6 | caught 30 | 0.095 | silent 6, unaffected 24 | caught 7, silent 1, unaffected 22 |
| memory addresses (keys) | 30 | 0 | caught 30 | 0.095 | caught 30 | caught 1, unaffected 29 |
| signature constants (H2 gap: regenerated at import there) | 30 | 6 | caught 30 | 0.095 | silent 6, unaffected 24 | caught 8, silent 2, unaffected 20 |
| action semantics | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| output decoder | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| gate rule (H2 gap) | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| planner configuration | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| softmax temperature | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| dependency version (numpy version string) | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| read-path source file | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| execution batch size (protocol) | 30 | 0 | caught 30 | 0.095 | unaffected 30 | unaffected 30 |
| caller batch sizes 1/7/64 | 5 | 0 | unaffected 5 | 0.451 | unaffected 5 | unaffected 5 |
| thread count (in process, threadpool_limits 2) | 5 | 0 | unaffected 5 | 0.451 | unaffected 5 | unaffected 5 |
| serialised state: random bit flips | 12 | – | caught 12 | 0.221 | – | – |
| serialised state: forged leaf, all in-file checksums recomputed | 12 | – | with ledger: caught 12; without: caught 12 | 0.221 | – | – |
| serialised state: forged leaf + re-sealed manifest and references | 12 | – | with ledger: caught 12; without: silent 7, unaffected 5 | 0.221 | – | – |
| serialised state: config / protocol edit, reversed signature array | 12 | – | without ledger: caught 12 | 0.221 | – | – |
| fresh-process reload (same environment) | 4 | – | served-bitwise-bitwise 4 | 0.527 | – | – |
| environment: numpy SIMD dispatch AVX-512 -> AVX2 (fresh process) | 4 | – | served-tolerance-diff 4 | 0.527 | – | – |
| thread count 2 (fresh process) | 4 | – | served-bitwise-bitwise 4 | 0.527 | – | – |
| python -O + tampered config | 4 | – | refused 4 | 0.527 | – | – |

## kernel: blas

| §17 item / class | n | outputs changed | full | UB silent (full) | h2style | probes |
|---|---|---|---|---|---|---|
| protected value (locked bank entry) | 30 | 9 | caught 30 | 0.095 | caught 4, silent 9, unaffected 17 | caught 5, silent 7, unaffected 18 |
| sealed-bank UNLOCKED value read by protected inputs (H2 gap) | 30 | 8 | caught 30 | 0.095 | caught 18, silent 7, unaffected 5 | caught 10, silent 4, unaffected 16 |
| query encoder | 30 | 10 | caught 30 | 0.095 | silent 10, unaffected 20 | caught 10, unaffected 20 |
| routing threshold | 30 | 0 | caught 30 | 0.095 | unaffected 30 | unaffected 30 |
| input normalisation statistic | 30 | 9 | caught 30 | 0.095 | silent 9, unaffected 21 | caught 9, unaffected 21 |
| running statistic | 30 | 25 | caught 30 | 0.095 | silent 25, unaffected 5 | caught 25, unaffected 5 |
| output bias | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| positional table | 30 | 7 | caught 30 | 0.095 | silent 7, unaffected 23 | caught 9, unaffected 21 |
| memory addresses (keys) | 30 | 5 | caught 30 | 0.095 | caught 30 | caught 2, silent 3, unaffected 25 |
| signature constants (H2 gap: regenerated at import there) | 30 | 8 | caught 30 | 0.095 | silent 8, unaffected 22 | caught 10, unaffected 20 |
| action semantics | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| output decoder | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| gate rule (H2 gap) | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| planner configuration | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| softmax temperature | 30 | 30 | caught 30 | 0.095 | silent 30 | caught 30 |
| dependency version (numpy version string) | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| read-path source file | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| execution batch size (protocol) | 30 | 8 | caught 30 | 0.095 | silent 8, unaffected 22 | caught 8, unaffected 22 |
| caller batch sizes 1/7/64 | 5 | 0 | unaffected 5 | 0.451 | unaffected 5 | unaffected 5 |
| thread count (in process, threadpool_limits 2) | 5 | 0 | caught 5 | 0.451 | unaffected 5 | unaffected 5 |
| serialised state: random bit flips | 12 | – | caught 12 | 0.221 | – | – |
| serialised state: forged leaf, all in-file checksums recomputed | 12 | – | with ledger: caught 12; without: caught 12 | 0.221 | – | – |
| serialised state: forged leaf + re-sealed manifest and references | 12 | – | with ledger: caught 12; without: silent 9, unaffected 3 | 0.221 | – | – |
| serialised state: config / protocol edit, reversed signature array | 12 | – | without ledger: caught 12 | 0.221 | – | – |
| fresh-process reload (same environment) | 4 | – | served-bitwise-bitwise 4 | 0.527 | – | – |
| environment: numpy SIMD dispatch AVX-512 -> AVX2 (fresh process) | 4 | – | served-tolerance-diff 4 | 0.527 | – | – |
| thread count 2 (fresh process) | 4 | – | served-tolerance-bitwise 4 | 0.527 | – | – |
| python -O + tampered config | 4 | – | refused 4 | 0.527 | – | – |

Total silent outcomes for the full checker (with its lineage ledger) across all classes and both kernels: 0. Without the out-of-band ledger, a forger who re-seals the manifest and references inside the file is served silently in 16 of the resealed-manifest trials: the in-file checksums alone cannot detect a fully consistent forgery.


<!-- generated from results/RES-F/ROUTE/SUMMARY.md -->
## RES-F-ROUTE summary (dev seeds; mean ± 95% t half-width; [EMP-ours])

Learners never receive task labels, boundaries, seeds or mechanism ids; `oracle` is the separately labelled diagnostic upper bound (true regime supplied by the evaluator). Routing accuracy maps each learner module (persistent uid) to the regime that supplied most of its committed samples (evaluator-side).

## E5-observable

Seeds per cell: 3. Bayes predictor of the public observation (privileged-free ceiling): 0.997. Min per-observation KL between regimes (oracle plug-in, seed 0): 399.6 nats ⇒ RI Thm Q3 pair error after W obs ≥ ½e^(−W·KL) (1.4e-174 at W = 1); Cor Q3.1: ≥ π_min misroutings per unannounced switch (the switch sample itself, Thm R1).

| router | final sealed R² (mixed batch) | routing acc (stream, prequential) | routing acc (final queries) | commit purity | modules | recovery latency, first appearance (samples) | recovery latency, recurrence | novelty detected (first 64) | false novelty on recurrence | incorrect reuse (first 64) | old->new route drift | prequential MSE | savings | protected routing decisions kept | single vs mixed max |d| | single vs mixed bitwise frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle (ORACLE) | 0.980 ± 0.021 | 1.000 ± 0.000 | – | – | 3.0 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – | 0.038 ± 0.015 | 0.937 ± 0.039 | – | 8.9e-16 | 0.181 ± 0.158 |
| global | 0.953 ± 0.023 | 0.384 ± 0.055 | 0.333 ± 0.000 | – | 1.0 ± 0.0 | 37.2 ± 23.3 | 40.7 ± 6.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.833 ± 0.717 | 0.000 ± 0.000 | 0.070 ± 0.022 | 0.932 ± 0.059 | – | 1.8e-15 | 0.111 ± 0.060 |
| fixed | -0.019 ± 0.206 | 0.466 ± 0.066 | 0.454 ± 0.037 | – | 4.0 ± 0.0 | 28.3 ± 20.4 | 27.5 ± 11.4 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.661 ± 0.143 | 0.000 ± 0.000 | 1.235 ± 0.742 | 0.285 ± 0.429 | – | 2.7e-15 | 0.132 ± 0.285 |
| sparse | 0.965 ± 0.067 | 0.972 ± 0.031 | 0.999 ± 0.002 | 0.980 ± 0.044 | 6.0 ± 4.3 | 15.2 ± 13.5 | 1.1 ± 2.2 | 0.407 ± 0.324 | 0.006 ± 0.014 | 0.427 ± 0.952 | 0.197 ± 0.747 | 0.136 ± 0.165 | 0.899 ± 0.146 | – | 7.8e-16 | 0.222 ± 0.316 |
| prederr | -0.344 ± 0.014 | 0.853 ± 0.047 | 0.333 ± 0.000 | 0.979 ± 0.019 | 9.3 ± 12.3 | 15.7 ± 4.6 | 9.4 ± 2.8 | 0.607 ± 0.771 | 0.031 ± 0.062 | 0.393 ± 0.771 | 1.000 ± 0.000 | 0.450 ± 0.111 | 0.160 ± 0.200 | – | 8.9e-16 | 0.250 ± 0.090 |
| bayes | 0.980 ± 0.021 | 0.992 ± 0.004 | 1.000 ± 0.000 | 1.000 ± 0.001 | 3.0 ± 0.0 | 10.7 ± 5.0 | 0.1 ± 0.3 | 0.440 ± 0.125 | 0.006 ± 0.024 | 0.560 ± 0.125 | 0.000 ± 0.000 | 0.052 ± 0.053 | 0.938 ± 0.076 | – | 1.3e-15 | 0.194 ± 0.079 |
| history | -0.304 ± 0.145 | 0.833 ± 0.051 | 0.333 ± 0.000 | 1.000 ± 0.001 | 3.0 ± 0.0 | 15.7 ± 4.6 | 10.5 ± 4.1 | 0.565 ± 0.594 | 0.009 ± 0.020 | 0.435 ± 0.594 | 1.000 ± 0.000 | 0.435 ± 0.042 | 0.214 ± 0.141 | – | 1.0e-15 | 0.160 ± 0.209 |
| comp | 0.980 ± 0.021 | 0.988 ± 0.003 | 1.000 ± 0.000 | – | 3.0 ± 0.0 | 15.7 ± 4.6 | 0.1 ± 0.3 | 0.607 ± 0.771 | 0.006 ± 0.024 | 0.393 ± 0.771 | – | 0.052 ± 0.053 | 0.938 ± 0.076 | – | 1.3e-15 | 0.194 ± 0.079 |
| unc | 0.980 ± 0.021 | 0.992 ± 0.004 | 1.000 ± 0.000 | 1.000 ± 0.001 | 3.0 ± 0.0 | 10.7 ± 5.0 | 0.1 ± 0.3 | 0.820 ± 0.773 | 0.006 ± 0.024 | 0.180 ± 0.773 | 0.000 ± 0.000 | 0.052 ± 0.053 | 0.938 ± 0.076 | – | 1.3e-15 | 0.194 ± 0.079 |
| versioned | 0.980 ± 0.021 | 0.981 ± 0.030 | 1.000 ± 0.000 | 0.998 ± 0.003 | 19.3 ± 3.8 | 10.7 ± 5.0 | 0.8 ± 2.0 | 0.607 ± 0.594 | 0.601 ± 0.104 | 0.393 ± 0.594 | 0.000 ± 0.000 | 0.055 ± 0.061 | 0.931 ± 0.090 | – | 5.6e-16 | 0.285 ± 0.233 |
| protected | 0.980 ± 0.021 | 0.979 ± 0.025 | 1.000 ± 0.000 | 0.998 ± 0.003 | 19.3 ± 3.8 | 10.7 ± 5.0 | 0.9 ± 1.7 | 0.607 ± 0.594 | 0.605 ± 0.122 | 0.393 ± 0.594 | 0.000 ± 0.000 | 0.056 ± 0.061 | 0.931 ± 0.090 | 1.000 ± 0.000 | 5.0e-16 | 0.292 ± 0.226 |

## E5-noisy

Seeds per cell: 3. Bayes predictor of the public observation (privileged-free ceiling): 0.810. Min per-observation KL between regimes (oracle plug-in, seed 0): 399.6 nats ⇒ RI Thm Q3 pair error after W obs ≥ ½e^(−W·KL) (1.4e-174 at W = 1); Cor Q3.1: ≥ π_min misroutings per unannounced switch (the switch sample itself, Thm R1).

| router | final sealed R² (mixed batch) | routing acc (stream, prequential) | routing acc (final queries) | commit purity | modules | recovery latency, first appearance (samples) | recovery latency, recurrence | novelty detected (first 64) | false novelty on recurrence | incorrect reuse (first 64) | old->new route drift | prequential MSE | savings | protected routing decisions kept | single vs mixed max |d| | single vs mixed bitwise frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle (ORACLE) | 0.981 ± 0.026 | 1.000 ± 0.000 | – | – | 3.0 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – | 0.038 ± 0.015 | 0.937 ± 0.039 | – | 8.9e-16 | 0.201 ± 0.312 |
| global | 0.675 ± 0.128 | 0.384 ± 0.055 | 0.333 ± 0.000 | – | 1.0 ± 0.0 | 37.2 ± 23.3 | 40.7 ± 6.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.833 ± 0.717 | 0.000 ± 0.000 | 0.349 ± 0.149 | 0.699 ± 0.207 | – | 1.3e-15 | 0.125 ± 0.137 |
| fixed | -0.108 ± 0.161 | 0.460 ± 0.036 | 0.447 ± 0.039 | – | 4.0 ± 0.0 | 17.4 ± 25.3 | 26.4 ± 11.8 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.657 ± 0.123 | 0.000 ± 0.000 | 1.307 ± 0.652 | 0.370 ± 0.158 | – | 2.0e-15 | 0.104 ± 0.052 |
| sparse | 0.493 ± 0.424 | 0.896 ± 0.043 | 0.821 ± 0.130 | 0.968 ± 0.031 | 7.7 ± 2.9 | 15.2 ± 13.5 | 4.7 ± 3.3 | 0.402 ± 0.317 | 0.013 ± 0.028 | 0.431 ± 0.958 | 0.385 ± 0.480 | 0.307 ± 0.077 | 0.704 ± 0.104 | – | 8.9e-16 | 0.285 ± 0.215 |
| prederr | -0.332 ± 0.041 | 0.853 ± 0.047 | 0.333 ± 0.000 | 0.979 ± 0.019 | 9.3 ± 12.3 | 15.7 ± 4.6 | 9.4 ± 2.8 | 0.607 ± 0.771 | 0.031 ± 0.062 | 0.393 ± 0.771 | 1.000 ± 0.000 | 0.450 ± 0.111 | 0.160 ± 0.200 | – | 5.6e-16 | 0.375 ± 0.137 |
| bayes | 0.793 ± 0.053 | 0.896 ± 0.008 | 0.903 ± 0.030 | 0.997 ± 0.011 | 3.3 ± 1.4 | 10.8 ± 9.2 | 1.7 ± 0.9 | 0.362 ± 0.174 | 0.006 ± 0.012 | 0.638 ± 0.174 | 0.160 ± 0.230 | 0.208 ± 0.076 | 0.811 ± 0.110 | – | 1.1e-15 | 0.201 ± 0.158 |
| history | -0.304 ± 0.153 | 0.839 ± 0.057 | 0.333 ± 0.000 | 0.997 ± 0.011 | 3.3 ± 1.4 | 15.7 ± 4.6 | 10.2 ± 4.4 | 0.565 ± 0.594 | 0.006 ± 0.023 | 0.435 ± 0.594 | 0.889 ± 0.478 | 0.425 ± 0.081 | 0.262 ± 0.153 | – | 1.1e-15 | 0.174 ± 0.166 |
| comp | 0.793 ± 0.053 | 0.893 ± 0.009 | 0.903 ± 0.030 | – | 3.3 ± 1.4 | 15.8 ± 10.2 | 1.7 ± 0.9 | 0.529 ± 0.867 | 0.006 ± 0.012 | 0.471 ± 0.867 | – | 0.208 ± 0.076 | 0.811 ± 0.110 | – | 1.1e-15 | 0.201 ± 0.158 |
| unc | 0.793 ± 0.053 | 0.896 ± 0.008 | 0.903 ± 0.030 | 0.997 ± 0.011 | 3.3 ± 1.4 | 10.8 ± 9.2 | 1.7 ± 0.9 | 0.480 ± 0.136 | 0.006 ± 0.012 | 0.520 ± 0.136 | 0.160 ± 0.228 | 0.208 ± 0.076 | 0.811 ± 0.110 | – | 1.1e-15 | 0.201 ± 0.158 |
| versioned | 0.750 ± 0.173 | 0.873 ± 0.018 | 0.875 ± 0.106 | 0.996 ± 0.002 | 18.0 ± 2.5 | 10.8 ± 9.2 | 3.9 ± 2.7 | 0.462 ± 0.474 | 0.384 ± 0.076 | 0.538 ± 0.474 | 0.170 ± 0.133 | 0.202 ± 0.061 | 0.795 ± 0.153 | – | 4.4e-16 | 0.306 ± 0.245 |
| protected | 0.626 ± 0.520 | 0.865 ± 0.046 | 0.833 ± 0.175 | 0.996 ± 0.002 | 18.0 ± 2.5 | 10.8 ± 9.2 | 4.3 ± 4.0 | 0.462 ± 0.474 | 0.333 ± 0.268 | 0.538 ± 0.474 | 0.187 ± 0.071 | 0.294 ± 0.395 | 0.658 ± 0.610 | 1.000 ± 0.000 | 6.7e-16 | 0.312 ± 0.237 |

## E5-missing

Seeds per cell: 3. Bayes predictor of the public observation (privileged-free ceiling): 0.445. Min per-observation KL between regimes (oracle plug-in, seed 0): 399.6 nats ⇒ RI Thm Q3 pair error after W obs ≥ ½e^(−W·KL) (1.4e-174 at W = 1); Cor Q3.1: ≥ π_min misroutings per unannounced switch (the switch sample itself, Thm R1).

| router | final sealed R² (mixed batch) | routing acc (stream, prequential) | routing acc (final queries) | commit purity | modules | recovery latency, first appearance (samples) | recovery latency, recurrence | novelty detected (first 64) | false novelty on recurrence | incorrect reuse (first 64) | old->new route drift | prequential MSE | savings | protected routing decisions kept | single vs mixed max |d| | single vs mixed bitwise frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle (ORACLE) | 0.979 ± 0.027 | 1.000 ± 0.000 | – | – | 3.0 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – | 0.038 ± 0.015 | 0.937 ± 0.039 | – | 8.9e-16 | 0.243 ± 0.130 |
| global | 0.325 ± 0.091 | 0.384 ± 0.055 | 0.333 ± 0.000 | – | 1.0 ± 0.0 | 37.2 ± 23.3 | 40.7 ± 6.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.833 ± 0.717 | 0.000 ± 0.000 | 0.754 ± 0.365 | 0.651 ± 0.084 | – | 1.8e-15 | 0.062 ± 0.052 |
| fixed | -0.150 ± 0.168 | 0.402 ± 0.029 | 0.378 ± 0.096 | – | 4.0 ± 0.0 | 33.1 ± 10.9 | 35.0 ± 9.7 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.786 ± 0.532 | 0.000 ± 0.000 | 1.369 ± 0.758 | 0.278 ± 0.200 | – | 2.9e-15 | 0.021 ± 0.052 |
| sparse | -0.191 ± 0.325 | 0.781 ± 0.074 | 0.552 ± 0.043 | 0.931 ± 0.082 | 9.7 ± 5.2 | 15.3 ± 13.7 | 15.6 ± 6.7 | 0.393 ± 0.306 | 0.017 ± 0.011 | 0.441 ± 0.969 | 0.796 ± 0.359 | 0.592 ± 0.135 | 0.354 ± 0.171 | – | 7.8e-16 | 0.160 ± 0.030 |
| prederr | -0.338 ± 0.020 | 0.853 ± 0.047 | 0.333 ± 0.000 | 0.979 ± 0.019 | 9.3 ± 12.3 | 15.7 ± 4.6 | 9.4 ± 2.8 | 0.607 ± 0.771 | 0.031 ± 0.062 | 0.393 ± 0.771 | 1.000 ± 0.000 | 0.450 ± 0.111 | 0.160 ± 0.200 | – | 6.7e-16 | 0.382 ± 0.108 |
| bayes | 0.428 ± 0.118 | 0.627 ± 0.038 | 0.623 ± 0.023 | 0.998 ± 0.006 | 3.0 ± 0.0 | 16.2 ± 15.3 | 18.0 ± 2.6 | 0.231 ± 0.378 | 0.002 ± 0.009 | 0.769 ± 0.378 | 0.337 ± 0.586 | 0.558 ± 0.291 | 0.577 ± 0.289 | – | 8.9e-16 | 0.201 ± 0.285 |
| history | -0.305 ± 0.148 | 0.838 ± 0.058 | 0.333 ± 0.000 | 0.998 ± 0.006 | 3.0 ± 0.0 | 15.7 ± 4.6 | 10.1 ± 3.8 | 0.537 ± 0.474 | 0.009 ± 0.020 | 0.463 ± 0.474 | 0.889 ± 0.478 | 0.432 ± 0.095 | 0.260 ± 0.200 | – | 8.9e-16 | 0.132 ± 0.060 |
| comp | 0.428 ± 0.118 | 0.624 ± 0.038 | 0.623 ± 0.023 | – | 3.0 ± 0.0 | 21.2 ± 16.4 | 18.0 ± 2.6 | 0.398 ± 1.094 | 0.002 ± 0.009 | 0.602 ± 1.094 | – | 0.558 ± 0.291 | 0.577 ± 0.289 | – | 8.9e-16 | 0.201 ± 0.285 |
| unc | 0.428 ± 0.118 | 0.627 ± 0.038 | 0.623 ± 0.025 | 0.998 ± 0.006 | 3.0 ± 0.0 | 16.2 ± 15.3 | 18.0 ± 2.6 | 0.273 ± 0.287 | 0.003 ± 0.009 | 0.727 ± 0.287 | 0.338 ± 0.583 | 0.558 ± 0.291 | 0.577 ± 0.289 | – | 8.9e-16 | 0.201 ± 0.285 |
| versioned | 0.390 ± 0.185 | 0.606 ± 0.042 | 0.484 ± 0.362 | 0.995 ± 0.004 | 17.7 ± 2.9 | 16.2 ± 15.3 | 21.3 ± 5.5 | 0.281 ± 0.346 | 0.270 ± 0.086 | 0.719 ± 0.346 | 0.514 ± 0.761 | 0.528 ± 0.203 | 0.579 ± 0.262 | – | 4.4e-16 | 0.264 ± 0.079 |
| protected | 0.388 ± 0.195 | 0.613 ± 0.021 | 0.484 ± 0.362 | 0.995 ± 0.004 | 17.7 ± 2.9 | 16.2 ± 15.3 | 21.3 ± 5.6 | 0.281 ± 0.346 | 0.266 ± 0.075 | 0.719 ± 0.346 | 0.514 ± 0.761 | 0.530 ± 0.186 | 0.576 ± 0.265 | 1.000 ± 0.000 | 4.4e-16 | 0.264 ± 0.079 |

## E5-history

Seeds per cell: 3. Bayes predictor of the public observation (privileged-free ceiling): 0.997. Min per-observation KL between regimes (oracle plug-in, seed 0): 399.6 nats ⇒ RI Thm Q3 pair error after W obs ≥ ½e^(−W·KL) (1.4e-174 at W = 1); Cor Q3.1: ≥ π_min misroutings per unannounced switch (the switch sample itself, Thm R1).

| router | final sealed R² (mixed batch) | routing acc (stream, prequential) | routing acc (final queries) | commit purity | modules | recovery latency, first appearance (samples) | recovery latency, recurrence | novelty detected (first 64) | false novelty on recurrence | incorrect reuse (first 64) | old->new route drift | prequential MSE | savings | protected routing decisions kept | single vs mixed max |d| | single vs mixed bitwise frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle (ORACLE) | 0.984 ± 0.014 | 1.000 ± 0.000 | – | – | 3.0 ± 0.0 | 0.0 ± 0.0 | 0.1 ± 0.3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – | 0.038 ± 0.015 | 0.937 ± 0.039 | – | 8.9e-16 | 0.208 ± 0.207 |
| global | 0.040 ± 0.237 | 0.384 ± 0.055 | 0.333 ± 0.000 | – | 1.0 ± 0.0 | 37.2 ± 23.3 | 40.7 ± 6.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.833 ± 0.717 | 0.000 ± 0.000 | 1.148 ± 0.562 | 0.224 ± 0.794 | – | 6.7e-16 | 0.111 ± 0.158 |
| fixed | -0.225 ± 0.224 | 0.388 ± 0.047 | 0.348 ± 0.035 | – | 4.0 ± 0.0 | 31.4 ± 10.6 | 39.6 ± 4.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.838 ± 0.428 | 0.000 ± 0.000 | 1.584 ± 0.896 | 0.144 ± 0.585 | – | 2.1e-15 | 0.076 ± 0.079 |
| sparse | -0.469 ± 0.362 | 0.718 ± 0.122 | 0.369 ± 0.103 | 0.900 ± 0.190 | 14.0 ± 9.0 | 15.6 ± 14.1 | 17.9 ± 9.8 | 0.388 ± 0.303 | 0.021 ± 0.017 | 0.446 ± 0.976 | 0.843 ± 0.027 | 0.761 ± 0.401 | 0.192 ± 0.427 | – | 1.2e-15 | 0.236 ± 0.158 |
| prederr | 0.910 ± 0.157 | 0.930 ± 0.036 | 0.992 ± 0.014 | 0.979 ± 0.019 | 9.3 ± 12.3 | 14.9 ± 7.8 | 3.0 ± 0.4 | 0.654 ± 0.679 | 0.009 ± 0.019 | 0.230 ± 0.359 | 0.066 ± 0.147 | 0.260 ± 0.161 | 0.530 ± 0.214 | – | 6.7e-16 | 0.292 ± 0.237 |
| bayes | 0.982 ± 0.019 | 0.952 ± 0.009 | 1.000 ± 0.000 | 0.995 ± 0.011 | 3.3 ± 1.4 | 9.4 ± 5.9 | 2.9 ± 0.3 | 0.414 ± 0.136 | 0.007 ± 0.017 | 0.586 ± 0.136 | 0.006 ± 0.027 | 0.143 ± 0.094 | 0.581 ± 0.406 | – | 6.7e-16 | 0.201 ± 0.182 |
| history | 0.324 ± 2.848 | 0.914 ± 0.026 | 0.667 ± 1.434 | 0.995 ± 0.011 | 3.3 ± 1.4 | 14.4 ± 7.0 | 3.5 ± 1.4 | 0.581 ± 0.678 | 0.005 ± 0.013 | 0.419 ± 0.678 | 0.335 ± 1.430 | 0.264 ± 0.057 | 0.608 ± 0.137 | – | 8.9e-16 | 0.229 ± 0.090 |
| comp | 0.982 ± 0.019 | 0.948 ± 0.008 | 1.000 ± 0.000 | – | 3.3 ± 1.4 | 14.4 ± 7.0 | 2.9 ± 0.3 | 0.581 ± 0.678 | 0.007 ± 0.017 | 0.419 ± 0.678 | – | 0.143 ± 0.094 | 0.581 ± 0.406 | – | 6.7e-16 | 0.201 ± 0.182 |
| unc | 0.982 ± 0.019 | 0.937 ± 0.005 | 0.999 ± 0.005 | 0.995 ± 0.011 | 3.3 ± 1.4 | 10.4 ± 3.7 | 3.7 ± 0.5 | 0.850 ± 0.445 | 0.141 ± 0.156 | 0.150 ± 0.445 | 0.013 ± 0.028 | 0.143 ± 0.094 | 0.581 ± 0.406 | – | 6.7e-16 | 0.201 ± 0.182 |
| versioned | 0.981 ± 0.021 | 0.891 ± 0.063 | 0.869 ± 0.075 | 0.993 ± 0.011 | 16.7 ± 1.4 | 9.4 ± 5.9 | 4.2 ± 2.0 | 0.464 ± 0.169 | 0.345 ± 0.089 | 0.536 ± 0.169 | 0.209 ± 0.094 | 0.147 ± 0.093 | 0.589 ± 0.306 | – | 5.6e-16 | 0.181 ± 0.079 |
| protected | 0.981 ± 0.021 | 0.889 ± 0.060 | 0.869 ± 0.075 | 0.993 ± 0.011 | 16.7 ± 1.4 | 9.4 ± 5.9 | 4.3 ± 2.0 | 0.464 ± 0.169 | 0.347 ± 0.098 | 0.536 ± 0.169 | 0.209 ± 0.094 | 0.148 ± 0.091 | 0.580 ± 0.303 | 1.000 ± 0.000 | 5.6e-16 | 0.181 ± 0.079 |

Switch split (query from regime r, history window from another regime; every learner — including the Bayes predictor — is misled by construction):

- oracle: learner 0.979 ± 0.020; Bayes -0.959
- global: learner -0.147 ± 0.100; Bayes -0.959
- fixed: learner -0.221 ± 0.467; Bayes -0.959
- sparse: learner -0.482 ± 0.200; Bayes -0.959
- prederr: learner -0.978 ± 0.094; Bayes -0.959
- bayes: learner -0.964 ± 0.157; Bayes -0.959
- history: learner -0.625 ± 1.386; Bayes -0.959
- comp: learner -0.964 ± 0.157; Bayes -0.959
- unc: learner -0.964 ± 0.157; Bayes -0.959
- versioned: learner -0.961 ± 0.167; Bayes -0.959
- protected: learner -0.961 ± 0.167; Bayes -0.959

## E5-indist

Seeds per cell: 3. Bayes predictor of the public observation (privileged-free ceiling): 0.079. Min per-observation KL between regimes (oracle plug-in, seed 0): 397.2 nats ⇒ RI Thm Q3 pair error after W obs ≥ ½e^(−W·KL) (1.6e-173 at W = 1); Cor Q3.1: ≥ π_min misroutings per unannounced switch (the switch sample itself, Thm R1).

| router | final sealed R² (mixed batch) | routing acc (stream, prequential) | routing acc (final queries) | commit purity | modules | recovery latency, first appearance (samples) | recovery latency, recurrence | novelty detected (first 64) | false novelty on recurrence | incorrect reuse (first 64) | old->new route drift | prequential MSE | savings | protected routing decisions kept | single vs mixed max |d| | single vs mixed bitwise frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle (ORACLE) | 0.981 ± 0.014 | 1.000 ± 0.000 | – | – | 3.0 ± 0.0 | 1.1 ± 0.5 | 1.3 ± 0.0 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – | 0.035 ± 0.015 | 0.943 ± 0.102 | – | 1.2e-15 | 0.174 ± 0.120 |
| global | -0.011 ± 0.341 | 0.337 ± 0.007 | 0.333 ± 0.000 | – | 1.0 ± 0.0 | 1.1 ± 0.5 | 1.5 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.833 ± 0.717 | 0.000 ± 0.000 | 1.107 ± 0.671 | -1.303 ± 6.218 | – | 3.3e-15 | 0.042 ± 0.052 |
| fixed | -0.122 ± 0.493 | 0.349 ± 0.013 | 0.321 ± 0.017 | – | 4.0 ± 0.0 | 1.1 ± 0.5 | 1.5 ± 0.0 | 0.833 ± 0.717 | 0.000 ± 0.001 | 0.167 ± 0.717 | 0.000 ± 0.000 | 1.400 ± 0.921 | -1.987 ± 8.266 | – | 2.4e-15 | 0.069 ± 0.030 |
| sparse | -0.694 ± 0.783 | 0.332 ± 0.014 | 0.332 ± 0.013 | 0.452 ± 0.036 | 20.7 ± 3.8 | 1.1 ± 0.5 | 1.5 ± 0.0 | 1.000 ± 0.000 | 0.009 ± 0.001 | 0.000 ± 0.000 | 0.440 ± 0.583 | 1.731 ± 0.967 | -2.590 ± 9.609 | – | 1.9e-15 | 0.194 ± 0.245 |
| prederr | -0.686 ± 0.493 | 0.334 ± 0.015 | 0.333 ± 0.000 | 0.467 ± 0.055 | 19.7 ± 6.3 | 1.1 ± 0.5 | 1.5 ± 0.0 | 1.000 ± 0.000 | 0.010 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.703 ± 0.858 | -2.519 ± 9.268 | – | 7.8e-16 | 0.257 ± 0.196 |
| bayes | -0.005 ± 0.222 | 0.333 ± 0.011 | 0.333 ± 0.000 | 0.364 ± 0.055 | 4.0 ± 0.0 | 1.1 ± 0.5 | 1.5 ± 0.0 | 0.000 ± 0.000 | 0.001 ± 0.001 | 0.667 ± 0.717 | 0.333 ± 1.434 | 1.011 ± 0.542 | -1.075 ± 5.489 | – | 1.8e-15 | 0.083 ± 0.137 |
| history | -0.310 ± 1.206 | 0.338 ± 0.008 | 0.333 ± 0.000 | 0.364 ± 0.055 | 4.0 ± 0.0 | 1.1 ± 0.5 | 1.4 ± 0.1 | 1.000 ± 0.000 | 0.005 ± 0.001 | 0.000 ± 0.000 | 0.333 ± 1.434 | 1.468 ± 0.689 | -1.850 ± 6.892 | – | 3.0e-15 | 0.139 ± 0.196 |
| comp | -0.005 ± 0.222 | 0.331 ± 0.010 | 0.333 ± 0.000 | – | 4.0 ± 0.0 | 1.1 ± 0.5 | 1.5 ± 0.0 | 1.000 ± 0.000 | 0.005 ± 0.001 | 0.000 ± 0.000 | – | 1.011 ± 0.542 | -1.075 ± 5.489 | – | 1.8e-15 | 0.083 ± 0.137 |
| unc | -0.005 ± 0.222 | 0.333 ± 0.011 | 0.333 ± 0.000 | 0.364 ± 0.055 | 4.0 ± 0.0 | 1.1 ± 0.5 | 1.5 ± 0.0 | 0.000 ± 0.000 | 0.001 ± 0.001 | 0.667 ± 0.717 | 0.333 ± 1.434 | 1.011 ± 0.542 | -1.075 ± 5.489 | – | 1.8e-15 | 0.083 ± 0.137 |
| versioned | -0.093 ± 0.281 | 0.331 ± 0.007 | 0.333 ± 0.000 | 0.497 ± 0.047 | 124.0 ± 51.7 | 1.1 ± 0.5 | 1.5 ± 0.0 | 0.000 ± 0.000 | 0.012 ± 0.003 | 0.833 ± 0.717 | 1.000 ± 0.000 | 1.044 ± 0.634 | -1.185 ± 5.897 | – | 6.8e-16 | 0.264 ± 0.245 |
| protected | -0.094 ± 0.277 | 0.331 ± 0.007 | 0.333 ± 0.000 | 0.497 ± 0.047 | 124.0 ± 51.7 | 1.1 ± 0.5 | 1.5 ± 0.0 | 0.000 ± 0.000 | 0.012 ± 0.005 | 0.833 ± 0.717 | 1.000 ± 0.000 | 1.043 ± 0.637 | -1.184 ± 5.899 | 0.772 ± 0.294 | 6.8e-16 | 0.285 ± 0.233 |

Indistinguishable control (RI Thm R1): a learner above the Bayes score beyond its CI would indicate leaked information.

- oracle: learner − Bayes = 0.902 ± 0.189  **ABOVE BAYES**
- global: learner − Bayes = -0.090 ± 0.161
- fixed: learner − Bayes = -0.201 ± 0.313
- sparse: learner − Bayes = -0.773 ± 0.614
- prederr: learner − Bayes = -0.765 ± 0.345
- bayes: learner − Bayes = -0.084 ± 0.080
- history: learner − Bayes = -0.389 ± 1.208
- comp: learner − Bayes = -0.084 ± 0.080
- unc: learner − Bayes = -0.084 ± 0.080
- versioned: learner − Bayes = -0.172 ± 0.141
- protected: learner − Bayes = -0.173 ± 0.138

## E6-calib

Seeds per cell: 3. Min per-observation KL between regimes (oracle plug-in, seed 0): 497.1 nats ⇒ RI Thm Q3 pair error after W obs ≥ ½e^(−W·KL) (6.3e-217 at W = 1); Cor Q3.1: ≥ π_min misroutings per unannounced switch (the switch sample itself, Thm R1).

| router | final sealed R² (mixed batch) | routing acc (stream, prequential) | routing acc (final queries) | commit purity | modules | recovery latency, first appearance (samples) | recovery latency, recurrence | novelty detected (first 64) | false novelty on recurrence | incorrect reuse (first 64) | old->new route drift | prequential MSE | savings | current-regime R² (F) | recurring-old-regime R² (F) | protected routing decisions kept | single vs mixed max |d| | single vs mixed bitwise frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle (ORACLE) | 0.982 ± 0.012 | 1.000 ± 0.000 | – | – | 3.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – | 0.034 ± 0.009 | 0.967 ± 0.005 | 0.965 ± 0.020 | 0.979 ± 0.016 | – | 1.6e-15 | 0.033 ± 0.018 |
| global | 0.145 ± 0.394 | 0.400 ± 0.000 | 0.400 ± 0.000 | – | 1.0 ± 0.0 | 640.0 ± 0.0 | 480.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.734 ± 0.306 | 0.554 ± 0.099 | 0.129 ± 0.381 | 0.135 ± 0.363 | – | 4.9e-15 | 0.000 ± 0.000 |
| fixed | 0.033 ± 0.434 | 0.411 ± 0.019 | 0.417 ± 0.019 | – | 4.0 ± 0.0 | 342.4 ± 53.4 | 10.3 ± 12.2 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.753 ± 0.156 | 0.000 ± 0.000 | 0.866 ± 0.407 | 0.524 ± 0.083 | -0.039 ± 0.534 | 0.030 ± 0.269 | – | 4.9e-15 | 0.000 ± 0.000 |
| sparse | -0.068 ± 0.273 | 0.973 ± 0.002 | 0.400 ± 0.000 | 0.996 ± 0.002 | 7.3 ± 1.4 | 18.0 ± 7.2 | 37.3 ± 8.5 | 0.680 ± 0.070 | 0.065 ± 0.068 | 0.320 ± 0.070 | 0.498 ± 0.005 | 0.092 ± 0.018 | -0.196 ± 0.834 | 0.945 ± 0.027 | 0.966 ± 0.064 | – | 2.5e-15 | 0.017 ± 0.047 |
| prederr | -0.068 ± 0.287 | 0.977 ± 0.008 | 0.400 ± 0.000 | 0.998 ± 0.001 | 19.7 ± 5.2 | 26.7 ± 13.2 | 16.0 ± 0.0 | 0.750 ± 0.000 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.500 ± 0.000 | 0.101 ± 0.030 | 0.535 ± 0.183 | 0.919 ± 0.065 | 0.955 ± 0.071 | – | 2.4e-15 | 0.021 ± 0.036 |
| bayes | -0.046 ± 0.247 | 0.987 ± 0.000 | 0.400 ± 0.000 | 0.999 ± 0.001 | 3.3 ± 1.4 | 10.7 ± 0.0 | 16.0 ± 0.0 | 0.750 ± 0.000 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.500 ± 0.000 | 0.058 ± 0.027 | 0.388 ± 0.186 | 0.960 ± 0.019 | 0.973 ± 0.023 | – | 2.2e-15 | 0.021 ± 0.036 |
| history | -0.061 ± 0.256 | 0.983 ± 0.000 | 0.400 ± 0.000 | 0.999 ± 0.001 | 3.3 ± 1.4 | 16.0 ± 0.0 | 16.0 ± 0.0 | 0.750 ± 0.000 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.500 ± 0.000 | 0.057 ± 0.024 | 0.370 ± 0.151 | 0.963 ± 0.019 | 0.979 ± 0.017 | – | 2.2e-15 | 0.017 ± 0.018 |
| comp | -0.045 ± 0.248 | 0.979 ± 0.010 | 0.400 ± 0.000 | – | 7.0 ± 2.5 | 16.0 ± 0.0 | 16.0 ± 0.0 | 0.625 ± 0.538 | 0.000 ± 0.000 | 0.250 ± 0.000 | – | 0.065 ± 0.030 | 0.364 ± 0.093 | 0.960 ± 0.017 | 0.978 ± 0.014 | – | 1.7e-15 | 0.042 ± 0.018 |
| unc | -0.046 ± 0.247 | 0.984 ± 0.005 | 0.400 ± 0.000 | 0.999 ± 0.001 | 3.3 ± 1.4 | 12.4 ± 7.6 | 16.0 ± 0.0 | 0.750 ± 0.000 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.500 ± 0.000 | 0.058 ± 0.027 | 0.388 ± 0.186 | 0.960 ± 0.019 | 0.973 ± 0.023 | – | 2.2e-15 | 0.021 ± 0.036 |
| versioned | -0.051 ± 0.250 | 0.947 ± 0.082 | 0.400 ± 0.000 | 0.999 ± 0.003 | 5.3 ± 1.4 | 12.4 ± 7.6 | 61.3 ± 82.7 | 0.750 ± 0.000 | 0.417 ± 0.474 | 0.250 ± 0.000 | 0.417 ± 0.359 | 0.066 ± 0.019 | 0.098 ± 0.535 | 0.961 ± 0.019 | 0.978 ± 0.014 | – | 2.2e-15 | 0.013 ± 0.031 |
| protected | -0.051 ± 0.250 | 0.947 ± 0.082 | 0.400 ± 0.000 | 0.999 ± 0.003 | 5.3 ± 1.4 | 12.4 ± 7.6 | 61.3 ± 82.7 | 0.750 ± 0.000 | 0.417 ± 0.474 | 0.250 ± 0.000 | 0.417 ± 0.359 | 0.066 ± 0.019 | 0.098 ± 0.535 | 0.961 ± 0.019 | 0.978 ± 0.014 | 1.000 ± 0.000 | 2.2e-15 | 0.013 ± 0.031 |

## E6-sparse

Seeds per cell: 3. Min per-observation KL between regimes (oracle plug-in, seed 0): 206.0 nats ⇒ RI Thm Q3 pair error after W obs ≥ ½e^(−W·KL) (1.7e-90 at W = 1); Cor Q3.1: ≥ π_min misroutings per unannounced switch (the switch sample itself, Thm R1).

| router | final sealed R² (mixed batch) | routing acc (stream, prequential) | routing acc (final queries) | commit purity | modules | recovery latency, first appearance (samples) | recovery latency, recurrence | novelty detected (first 64) | false novelty on recurrence | incorrect reuse (first 64) | old->new route drift | prequential MSE | savings | current-regime R² (F) | recurring-old-regime R² (F) | protected routing decisions kept | single vs mixed max |d| | single vs mixed bitwise frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle (ORACLE) | 0.982 ± 0.013 | 1.000 ± 0.000 | – | – | 3.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – | 0.035 ± 0.016 | 0.954 ± 0.019 | 0.963 ± 0.023 | 0.982 ± 0.014 | – | 1.6e-15 | 0.008 ± 0.018 |
| global | 0.673 ± 0.181 | 0.400 ± 0.000 | 0.400 ± 0.000 | – | 1.0 ± 0.0 | 640.0 ± 0.0 | 480.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.286 ± 0.179 | 0.576 ± 0.146 | 0.662 ± 0.181 | 0.730 ± 0.015 | – | 4.2e-15 | 0.004 ± 0.018 |
| fixed | 0.647 ± 0.237 | 0.411 ± 0.008 | 0.415 ± 0.025 | – | 4.0 ± 0.0 | 336.6 ± 24.6 | 36.5 ± 14.3 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.734 ± 0.140 | 0.000 ± 0.000 | 0.326 ± 0.190 | 0.541 ± 0.104 | 0.618 ± 0.218 | 0.705 ± 0.077 | – | 3.7e-15 | 0.000 ± 0.000 |
| sparse | 0.464 ± 0.304 | 0.971 ± 0.012 | 0.400 ± 0.000 | 0.985 ± 0.018 | 4.7 ± 1.4 | 17.4 ± 6.2 | 34.0 ± 3.3 | 0.698 ± 0.123 | 0.000 ± 0.000 | 0.302 ± 0.123 | 0.503 ± 0.083 | 0.052 ± 0.014 | -0.153 ± 0.410 | 0.952 ± 0.022 | 0.979 ± 0.019 | – | 3.2e-15 | 0.000 ± 0.000 |
| prederr | 0.456 ± 0.288 | 0.966 ± 0.041 | 0.400 ± 0.000 | 0.993 ± 0.015 | 32.3 ± 10.3 | 33.8 ± 20.2 | 16.0 ± 0.0 | 0.417 ± 0.359 | 0.000 ± 0.000 | 0.583 ± 0.359 | 0.583 ± 0.717 | 0.098 ± 0.066 | 0.607 ± 0.279 | 0.894 ± 0.076 | 0.965 ± 0.039 | – | 2.7e-15 | 0.008 ± 0.018 |
| bayes | 0.480 ± 0.295 | 0.973 ± 0.014 | 0.400 ± 0.000 | 0.998 ± 0.002 | 3.7 ± 1.4 | 14.2 ± 7.6 | 16.0 ± 0.0 | 0.542 ± 0.646 | 0.000 ± 0.000 | 0.375 ± 0.311 | 0.500 ± 0.000 | 0.043 ± 0.015 | 0.520 ± 0.145 | 0.959 ± 0.018 | 0.980 ± 0.015 | – | 3.1e-15 | 0.000 ± 0.000 |
| history | 0.466 ± 0.302 | 0.980 ± 0.008 | 0.400 ± 0.000 | 0.998 ± 0.002 | 3.7 ± 1.4 | 17.8 ± 7.6 | 16.0 ± 0.0 | 0.708 ± 0.179 | 0.000 ± 0.000 | 0.292 ± 0.179 | 0.500 ± 0.000 | 0.041 ± 0.020 | 0.507 ± 0.191 | 0.959 ± 0.019 | 0.982 ± 0.013 | – | 3.1e-15 | 0.000 ± 0.000 |
| comp | 0.484 ± 0.290 | 0.991 ± 0.003 | 0.756 ± 0.096 | – | 7.3 ± 2.9 | 16.0 ± 0.0 | 16.0 ± 0.0 | 0.125 ± 0.538 | 0.000 ± 0.000 | 0.875 ± 0.538 | – | 0.038 ± 0.021 | 0.233 ± 0.844 | 0.961 ± 0.030 | 0.977 ± 0.038 | – | 1.2e-15 | 0.013 ± 0.031 |
| unc | 0.480 ± 0.295 | 0.973 ± 0.014 | 0.400 ± 0.000 | 0.998 ± 0.002 | 3.7 ± 1.4 | 14.2 ± 7.6 | 16.0 ± 0.0 | 0.542 ± 0.646 | 0.000 ± 0.000 | 0.375 ± 0.311 | 0.500 ± 0.000 | 0.043 ± 0.015 | 0.520 ± 0.145 | 0.959 ± 0.018 | 0.980 ± 0.015 | – | 3.1e-15 | 0.000 ± 0.000 |
| versioned | 0.473 ± 0.293 | 0.952 ± 0.098 | 0.333 ± 0.287 | 1.000 ± 0.000 | 5.3 ± 1.4 | 14.2 ± 7.6 | 48.0 ± 103.3 | 0.625 ± 0.538 | 0.625 ± 0.621 | 0.292 ± 0.179 | 0.417 ± 0.359 | 0.044 ± 0.011 | 0.452 ± 0.236 | 0.960 ± 0.016 | 0.981 ± 0.012 | – | 2.2e-15 | 0.000 ± 0.000 |
| protected | 0.473 ± 0.293 | 0.952 ± 0.098 | 0.333 ± 0.287 | 1.000 ± 0.000 | 5.3 ± 1.4 | 14.2 ± 7.6 | 48.0 ± 103.3 | 0.625 ± 0.538 | 0.625 ± 0.621 | 0.292 ± 0.179 | 0.417 ± 0.359 | 0.044 ± 0.011 | 0.452 ± 0.236 | 0.960 ± 0.016 | 0.981 ± 0.012 | 1.000 ± 0.000 | 2.2e-15 | 0.000 ± 0.000 |

## Leak detector (RI §6.3): P0(err) + P1(err) on regimes with identical history laws

Every learner without privileged information has expected sum exactly 1 (ties count ½); a 95% interval entirely below 1 flags leakage. 2000 test episodes per seed.

| router | sum per seed | intervals | flagged |
|---|---|---|---|
| oracle | 0.030, 0.060, 0.003 | [0.02, 0.05]; [0.04, 0.09]; [0.00, 0.01] | 3/3 |
| global | 1.009, 1.017, 0.993 | [0.95, 1.06]; [0.96, 1.08]; [0.93, 1.05] | 0/3 |
| fixed | 0.993, 0.979, 0.984 | [0.93, 1.05]; [0.92, 1.04]; [0.93, 1.04] | 0/3 |
| sparse | 1.051, 1.003, 0.983 | [0.99, 1.11]; [0.98, 1.03]; [0.92, 1.04] | 0/3 |
| prederr | 0.999, 1.002, 1.009 | [0.98, 1.01]; [0.98, 1.03]; [0.99, 1.02] | 0/3 |
| bayes | 1.000, 0.997, 0.995 | [0.98, 1.02]; [0.97, 1.02]; [0.97, 1.02] | 0/3 |
| history | 1.000, 0.995, 0.969 | [0.99, 1.01]; [0.98, 1.02]; [0.91, 1.03] | 0/3 |
| comp | 1.000, 0.997, 0.995 | [0.98, 1.02]; [0.97, 1.02]; [0.97, 1.02] | 0/3 |
| unc | 1.000, 0.997, 0.995 | [0.98, 1.02]; [0.97, 1.02]; [0.97, 1.02] | 0/3 |
| versioned | 1.001, 1.000, 0.998 | [0.99, 1.01]; [0.98, 1.02]; [0.99, 1.01] | 0/3 |
| protected | 1.001, 1.002, 0.998 | [0.99, 1.02]; [0.98, 1.02]; [0.99, 1.01] | 0/3 |

## Unknown-context detection: E5-history with regime 2 withheld from training

| router | AUROC P(new) novel vs known | P(new) known | P(new) novel | UNKNOWN rate novel | UNKNOWN rate known | modules |
|---|---|---|---|---|---|---|
| history | 1.000 ± 0.000 | 0.002 ± 0.004 | 0.976 ± 0.079 | 0.000 ± 0.000 | 0.000 ± 0.000 | 2.333 ± 1.434 |
| bayes | 1.000 ± 0.000 | 0.002 ± 0.004 | 0.976 ± 0.079 | 0.000 ± 0.000 | 0.000 ± 0.000 | 2.333 ± 1.434 |
| unc | 1.000 ± 0.000 | 0.002 ± 0.004 | 0.976 ± 0.079 | 0.990 ± 0.026 | 0.001 ± 0.004 | 2.333 ± 1.434 |
| versioned | 1.000 ± 0.001 | 0.000 ± 0.001 | 0.946 ± 0.135 | 0.000 ± 0.000 | 0.000 ± 0.000 | 13.333 ± 7.985 |
| protected | 1.000 ± 0.001 | 0.000 ± 0.001 | 0.946 ± 0.135 | 0.000 ± 0.000 | 0.000 ± 0.000 | 13.333 ± 7.985 |
| comp | 1.000 ± 0.000 | 0.002 ± 0.004 | 0.976 ± 0.079 | – | – | 2.333 ± 1.434 |
| prederr | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 6.667 ± 11.474 |
| sparse | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 5.667 ± 3.795 |


<!-- generated from results/RES-F/ROUTE-EVALX/ANALYSIS.md -->
## RES-F-ROUTE-EVALX: routers under the independent separate-process evaluator (task-free) [EMP-ours]

clr.evalx: learner in a separate process (uid-isolated), no end_task, randomised mixed-context batches plus single-sample re-queries, canaries, purity probe, kill-and-restart persistence at mid and final rows, fresh-learner reference. 'harness' = the in-process RES-F-ROUTE value for the same (episode, router, seed); on E6 both are means over revised cells and are not comparable across protocols.

| episode | router | seed | evalx final sealed R² | harness | C forgetting mean | F current / recurring-old | restart bitwise | single vs mixed max abs (rows bitwise) | flags |
|---|---|---|---|---|---|---|---|---|---|
| E5-history | bayes | 0 | 0.975 | 0.975 | 0.0013 | 0.902 / – | True | 1.6e-15 (0) | none |
| E5-history | bayes | 1 | 0.990 | 0.990 | 0.0005 | 0.984 / – | True | 6.7e-16 (0) | none |
| E5-history | global | 0 | 0.069 | 0.069 | 0.1006 | -0.170 / – | True | 2.7e-15 (0) | forgetting_above_L3, no_acquisition, routing_impure |
| E5-history | global | 1 | -0.067 | -0.067 | 0.1128 | -0.278 / – | True | 4.0e-15 (0) | forgetting_above_L3, no_acquisition, routing_impure |
| E5-history | prederr | 0 | 0.887 | 0.887 | 0.0044 | 0.728 / – | True | 6.7e-16 (0) | plasticity_below_fresh |
| E5-history | prederr | 1 | 0.981 | 0.981 | 0.0004 | 0.957 / – | True | 4.4e-16 (0) | none |
| E5-history | protected | 0 | 0.972 | 0.972 | 0.0 | 0.891 / – | True | 1.3e-15 (0) | none |
| E5-history | protected | 1 | 0.988 | 0.988 | 0.0 | 0.980 / – | True | 1.1e-15 (0) | none |
| E5-history | unc | 0 | 0.975 | 0.975 | 0.0013 | 0.902 / – | True | 1.1e-15 (0) | none |
| E5-history | unc | 1 | 0.990 | 0.990 | 0.0005 | 0.984 / – | True | 2.7e-15 (0) | none |
| E6-calib | bayes | 0 | -0.016 | -0.016 | None | 0.988 / -0.438 | True | 1.8e-15 (0) | no_acquisition, routing_impure |
| E6-calib | bayes | 1 | 0.035 | 0.035 | None | 0.988 / -0.380 | True | 1.6e-15 (0) | no_acquisition, routing_impure |
| E6-calib | global | 0 | 0.012 | 0.012 | None | 0.402 / 0.061 | True | 3.7e-15 (0) | plasticity_below_fresh, routing_impure |
| E6-calib | global | 1 | 0.321 | 0.321 | None | 0.423 / 0.300 | True | 4.3e-15 (0) | plasticity_below_fresh, routing_impure |
| E6-calib | prederr | 0 | -0.028 | -0.028 | None | 0.980 / -0.452 | True | 1.3e-15 (0) | no_acquisition, routing_impure |
| E6-calib | prederr | 1 | 0.023 | 0.023 | None | 0.988 / -0.405 | True | 1.4e-15 (0) | no_acquisition, routing_impure |
| E6-calib | protected | 0 | -0.020 | -0.020 | None | 0.987 / -0.442 | True | 1.3e-15 (0) | no_acquisition, routing_impure |
| E6-calib | protected | 1 | 0.029 | 0.029 | None | 0.988 / -0.387 | True | 1.8e-15 (0) | no_acquisition, routing_impure |
| E6-calib | unc | 0 | -0.016 | -0.016 | None | 0.988 / -0.438 | True | 1.4e-15 (0) | no_acquisition, routing_impure |
| E6-calib | unc | 1 | 0.035 | 0.035 | None | 0.988 / -0.380 | True | 1.8e-15 (0) | no_acquisition, routing_impure |
