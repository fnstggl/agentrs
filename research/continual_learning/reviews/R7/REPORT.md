# Round 7 report (R7-EB4): the E-B4 follow-up — generated from raw files

Generated 2026-12-10 02:28 UTC by `PYTHONPATH=src python reviews/R7/make_report7.py` from `results/R7-CONF-*/` (**510 / 510 sealed cells done, 0 failed**; cells without DONE.json are never used). Design, verdict rule and deviations: `reviews/R7/PLAN.md`; frozen predictions `reviews/R7/PREDICTIONS.json` (sha256 `e6166027ab686ad15923f2b7630540b61050626bec95633a44bd1cc8cc088d4b`). All numbers are [EMP-ours] on NEW sealed seeds (namespaces R7-EB4-CALIB / -HARDCUE / -LONG, paired across every arm of an experiment; seeds appear only as commitments), produced by the process-separated evaluator `clr.evalx` v1.4 driven by `experiments/R7-PLAN/drive7.py`; mean [95% t-interval] over seeds. Score: final mean R² (clipped at -1) over learned capabilities on the sealed split. Bytes = evaluator-measured serialised state, max over rows and restart points. Hyper-parameters: R5 / R6 selections; new arms tuned on dev seeds 1000 / 1001 (D-R7-DEV-1): derppL {'alpha': 0.3, 'beta': 1.0, 'lr': 0.003, 'steps_per_batch': 4} (dev 0.848); replayLx {'lr': 0.003, 'replay_batch': 64, 'steps_per_batch': 16} (dev 0.922); routeL {'lam': 1.0, 'scale': 1.0, 'tau': 1.1} (dev 0.944).

## 1. Answers to the registered questions (PLAN.md §5 reading)

- **Q1 replication:** replicated against replayL (cand-mech-layout − 2M-replayL +0.021 [+0.014, +0.028] **advantage**); NOT an advantage over every layout-given baseline (no advantage over: replayLx). knnL: cand-mech-layout − 2M-knnL +0.031 [+0.018, +0.043] **advantage**; derppL: cand-mech-layout − 2M-derppL +0.064 [+0.053, +0.076] **advantage**; replayLx (more optimisation): cand-mech-layout − 2M-replayLx -0.005 [-0.012, +0.003] **tie-equivalent**.
- **Q2 source of the margin:** by the registered reading (C6 a tie) explained by cue-routed per-route exact statistics, but WEAKLY: C6 is tie-inconclusive, its interval [-0.080, +0.010] still admits routeL well below mech-layout (routeL's registered selection is fragile: §4b and the post-hoc experiment). routeL − pooledL +0.879 [+0.790, +0.968] **advantage**; 2M-routeL − cand-mech-layout -0.035 [-0.080, +0.010] **tie-inconclusive**; 2M-routeL − 2M-replayL -0.014 [-0.057, +0.029] **tie-inconclusive**.
- **Q3 archive-backed refits:** not needed on E-B4 (diag-mech-norefit − cand-mech-layout +0.001 [-0.000, +0.003] **tie-equivalent**).
- **Q4 weak cue:** by the registered reading, outcome-discovered versions help (2M-routeL − cand-mech-layout -0.031 [-0.052, -0.010] **reversed**; cand-mech-layout − 2M-replayL +0.040 [+0.021, +0.058] **advantage**). Caveat: the registered routeL uses tau 1.1, which merges mechanisms (§4b), so 'weak cue' and 'route merges' are confounded here; POST HOC R7-DEC-2 reruns routeL with tau 0.8 on the same seeds (§2, R7PH2 rows).
- **Q5 long stream:** cand-mech-layout − 16M-replayL -0.014 [-0.022, -0.006] **reversed**; 1M-routeL − 1M-replayL -0.002 [-0.007, +0.003] **tie-equivalent**; 1M-routeL − cand-mech-layout +0.010 [+0.002, +0.017] **advantage**; bytes: 10/10 seeds > 2 MiB (min 8058, max 9027 KiB) (L1), 10/10 seeds <= 16 MiB (min 8058, max 9027 KiB) (L2).
- **POST HOC (R7-DEC-1; PLAN.md §8; selections replayLx2 {'lr': 0.003, 'replay_batch': 64, 'steps_per_batch': 32}; routeL {'lam': 1.0, 'scale': 1.0, 'tau': 0.8}):** 2M-routeL-ph − cand-mech-layout +0.022 [+0.018, +0.026] **advantage**; 2M-replayLx2-ph − cand-mech-layout +0.001 [-0.006, +0.009] **tie-equivalent**; 2M-routeL-ph − 2M-replayL +0.049 [+0.043, +0.055] **advantage**; cand-mech-layout − 2M-replayL +0.027 [+0.020, +0.035] **advantage**; 2M-routeL-ph − 2M-replayLx2-ph +0.020 [+0.014, +0.027] **advantage**; 2M-replayLx2-ph − 2M-replayL +0.029 [+0.024, +0.034] **advantage**.

## 2. Frozen predictions: held / refuted

Held iff the observed category equals the predicted one ('tie' matches either tie subtype). Holm = Holm-Bonferroni adjusted two-sided paired-t p over the 11 primary predictions (multiplicity column only).

| id | prediction | observed | n | held | Holm p |
|---|---|---|---|---|---|
| P-R7-C1 (primary) | cand-mech-layout - 2M-replayL: advantage (point forecast +0.028); replication of R6's +0.028 [0.016, 0.040] on 20 new seeds | +0.021 [+0.014, +0.028] **advantage** | 20 | held | 3e-05 |
| P-R7-C2 (primary) | cand-mech-layout - 2M-knnL: advantage (point forecast +0.037) | +0.031 [+0.018, +0.043] **advantage** | 20 | held | 0.0005 |
| P-R7-C3 (primary) | cand-mech-layout - 2M-derppL: advantage (point forecast +0.045) | +0.064 [+0.053, +0.076] **advantage** | 20 | held | 2.8e-09 |
| P-R7-C4 (primary) | cand-mech-layout - 2M-replayLx: tie (point forecast +0.015); more optimisation for the layout-given replay closes about half the gap | -0.005 [-0.012, +0.003] **tie-equivalent** | 20 | held | 0.6 |
| P-R7-C5 (primary) | 2M-routeL - 2M-pooledL: advantage (point forecast +0.950); separate statistics per cue-discovered route are what makes exact ridge work on E-B4 | +0.879 [+0.790, +0.968] **advantage** | 20 | held | 1.9e-13 |
| P-R7-C6 (primary) | 2M-routeL - cand-mech-layout: advantage (point forecast +0.020); cue-routed exact ridge reaches the mechanism learner without change detection, versions from outcomes, merges or an archive (dev-seed-7 probe: +0.033 at tau 0.8) | -0.035 [-0.080, +0.010] **tie-inconclusive** | 20 | **REFUTED** | 0.46 |
| P-R7-C7 (primary) | 2M-routeL - 2M-replayL: advantage (point forecast +0.050) | -0.014 [-0.057, +0.029] **tie-inconclusive** | 20 | **REFUTED** | 0.93 |
| P-R7-C8 | diag-mech-norefit - cand-mech-layout: tie-equivalent (point forecast +0.000); the archive-backed refits (parent-set backfill, re-split, merge rounds) do not matter on E-B4 | +0.001 [-0.000, +0.003] **tie-equivalent** | 20 | held | – |
| P-R7-C9 | 2M-replayLx - 2M-replayL: tie (point forecast +0.010) | +0.026 [+0.021, +0.030] **advantage** | 20 | **REFUTED** | – |
| P-R7-C10 | 2M-derppL - 2M-replayL: tie (point forecast -0.015) | -0.043 [-0.051, -0.035] **reversed** | 20 | **REFUTED** | – |
| P-R7-C11 | cand-mech-layout - 2M-replay: advantage (point forecast +0.200); replication of R6's +0.202 | +0.179 [+0.156, +0.201] **advantage** | 20 | held | – |
| P-R7-C12 | mech-layout max measured bytes <= 2 MiB in all 20 seeds | 20/20 seeds <= 2 MiB (min 1445, max 1862 KiB) | – | held | – |
| P-R7-C13 | routeL max measured bytes <= 2 MiB in all 20 seeds | 20/20 seeds <= 2 MiB (min 2033, max 2033 KiB) | – | held | – |
| P-R7-H1 (primary) | cand-mech-layout - 2M-replayL: tie (point forecast +0.005); with a weak cue every routed learner is limited by the cue's routing error | +0.040 [+0.021, +0.058] **advantage** | 10 | **REFUTED** | 0.0059 |
| P-R7-H2 (primary) | 2M-routeL - cand-mech-layout: tie (point forecast +0.000); versions discovered from outcomes do not beat versions discovered from the cue alone | -0.031 [-0.052, -0.010] **reversed** | 10 | **REFUTED** | 0.047 |
| P-R7-H3 | 2M-routeL - 2M-pooledL: advantage (point forecast +0.800) | +0.636 [+0.531, +0.742] **advantage** | 10 | held | – |
| P-R7-H4 | cand-mech-layout - 2M-replay: advantage (point forecast +0.150) | +0.106 [+0.076, +0.137] **advantage** | 10 | held | – |
| P-R7-H5 | mech-layout max measured bytes <= 2 MiB in all 10 seeds | 10/10 seeds <= 2 MiB (min 1445, max 1723 KiB) | – | held | – |
| P-R7-L1 | mech-layout max measured bytes > 2 MiB in every seed (its raw archive grows with the stream) | 10/10 seeds > 2 MiB (min 8058, max 9027 KiB) | – | held | – |
| P-R7-L2 | mech-layout max measured bytes <= 16 MiB in all 10 seeds | 10/10 seeds <= 16 MiB (min 8058, max 9027 KiB) | – | held | – |
| P-R7-L3 (primary) | cand-mech-layout - 16M-replayL: reversed (point forecast -0.020); with 12x more data the layout-given replay reaches the ceiling and passes the mechanism learner (dev-seed-7 probe: 0.947 vs 0.969) | -0.014 [-0.022, -0.006] **reversed** | 10 | held | 0.021 |
| P-R7-L4 (primary) | 1M-routeL - 1M-replayL: tie (point forecast +0.000); at a budget that binds the replay buffer (about a quarter of the stream) both stay near the ceiling | -0.002 [-0.007, +0.003] **tie-equivalent** | 10 | held | 0.93 |
| P-R7-L5 | 1M-routeL - cand-mech-layout: advantage (point forecast +0.020); constant-memory exact statistics at 1 MiB beat the archive-based learner at up to 16 MiB | +0.010 [+0.002, +0.017] **advantage** | 10 | held | – |
| P-R7-L6 | 1M-replayL - 16M-replayL: tie (point forecast -0.005) | -0.003 [-0.005, -0.001] **reversed** | 10 | **REFUTED** | – |
| P-R7-L7 | 1M-knnL - 16M-knnL: tie (point forecast -0.010) | -0.011 [-0.015, -0.007] **reversed** | 10 | **REFUTED** | – |
| P-R7-L8 | 16M-routeL - 1M-routeL: tie (point forecast +0.005) | +0.014 [+0.011, +0.017] **advantage** | 10 | **REFUTED** | – |

Tally: 17 held, 9 refuted, 0 not yet judgeable.

**POST HOC predictions** (`reviews/R7/PREDICTIONS_PH.json`, sha256 `99ea1b6b2dd2ca9e0275433692089aecda3c1bf058d7b54d8c8af676270072bf`; frozen before any R7-*-PH cell ran; Holm over its 3 primary predictions):

| id | prediction | observed | n | held | Holm p |
|---|---|---|---|---|---|
| P-R7PH-1 (primary) | 2M-routeL-ph - cand-mech-layout: advantage (point forecast +0.017); re-tuned on 10 dev seeds, routeL no longer merges mechanisms and beats the mechanism learner (diagnostic, dev seeds 2000-2010, tau 0.8: +0.017, sd 0.007, 11/11 seeds) | +0.022 [+0.018, +0.026] **advantage** | 20 | held | 2e-09 |
| P-R7PH-2 (primary) | 2M-replayLx2-ph - cand-mech-layout: tie (point forecast +0.005); a layout-given replay with enough optimisation reaches the mechanism learner | +0.001 [-0.006, +0.009] **tie-equivalent** | 20 | held | 0.69 |
| P-R7PH-3 (primary) | 2M-routeL-ph - 2M-replayL: advantage (point forecast +0.035) | +0.049 [+0.043, +0.055] **advantage** | 20 | held | 9.1e-13 |
| P-R7PH-4 | cand-mech-layout - 2M-replayL: advantage (point forecast +0.020); third replication of the R6 margin | +0.027 [+0.020, +0.035] **advantage** | 20 | held | – |
| P-R7PH-5 | 2M-routeL-ph - 2M-replayLx2-ph: tie (point forecast +0.010) | +0.020 [+0.014, +0.027] **advantage** | 20 | **REFUTED** | – |
| P-R7PH-6 | 2M-replayLx2-ph - 2M-replayL: advantage (point forecast +0.030) | +0.029 [+0.024, +0.034] **advantage** | 20 | held | – |


**POST HOC R7-DEC-2 predictions** (`reviews/R7/PREDICTIONS_PH2.json`, sha256 `f67c648a857fad8bda4340e43176770f84bda4f895ca0022572922b1f51272bc`; frozen before any R7-CONF-EB4HPH / -EB4LONGPH cell ran; Holm over its 4 primary predictions):

| id | prediction | observed | n | held | Holm p |
|---|---|---|---|---|---|
| P-R7PH2-1 (primary) | 2M-routeL-ph - cand-mech-layout: tie (point forecast -0.010); without route merges, cue-discovered versions match outcome-discovered ones under a weak cue (H2's reversal was routeL's tau-1.1 merges, not the weak cue) | -0.054 [-0.083, -0.025] **reversed** | 10 | **REFUTED** | 0.0084 |
| P-R7PH2-2 | 2M-routeL-ph - 2M-routeL: advantage (point forecast +0.020) | -0.023 [-0.040, -0.006] **reversed** | 10 | **REFUTED** | – |
| P-R7PH2-3 (primary) | 1M-routeL-ph - 1M-routeL: advantage (point forecast +0.030); the registered tau 1.1 merges mechanisms on the long stream too | -0.003 [-0.008, +0.002] **tie-equivalent** | 10 | **REFUTED** | 0.26 |
| P-R7PH2-4 (primary) | 1M-routeL-ph - cand-mech-layout: advantage (point forecast +0.020); at 1 MiB, constant memory, ahead of the archive-based learner at up to 16 MiB | +0.007 [+0.001, +0.013] **advantage** | 10 | held | 0.074 |
| P-R7PH2-5 (primary) | 1M-routeL-ph - 1M-replayL: tie (point forecast +0.000) | -0.004 [-0.009, +0.000] **tie-equivalent** | 10 | held | 0.11 |
| P-R7PH2-6 | 16M-routeL-ph - 16M-replayL: tie (point forecast +0.000) | +0.007 [+0.002, +0.012] **advantage** | 10 | **REFUTED** | – |

Post-hoc tally (R7-DEC-1 + R7-DEC-2): 7 held, 5 refuted, 0 not yet judgeable.

## 3. Per experiment: every arm

Columns: n seeds; primary = final mean R² over learned capabilities (sealed); novel_comp / novelslot = zero-shot novel compositions / mechanisms in a new slot; bayes = the Bayes-optimal predictor's score on the same items (the ceiling given the cue noise); F / Fw = mean / worst forgetting; bytes KiB mean / max; ok = within the cell's budget flag in every seed; CPU = learner training CPU s (mean); bit = kill-and-restart outputs bitwise in every check (E-B11); Level-3 registered / R5-DEC-8 post hoc.

### E-B4 calib (2,560 rows; 20 sealed seeds)

![EB4](figures/EB4.png)

| config | group | n | primary | novel_comp | novelslot | bayes | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cand-mech-layout | candidate | 20 | 0.919 [0.906, 0.933] | 0.915 | 0.895 | 0.966 | 0.044 | 0.134 | 1542 / 1862 | yes | 5.1 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| diag-mech-norefit | diagnostic | 20 | 0.921 [0.907, 0.934] | 0.917 | 0.899 | 0.966 | 0.043 | 0.133 | 1506 / 1705 | yes | 3.7 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-replay | baseline | 20 | 0.741 [0.714, 0.768] | 0.125 | -0.215 | 0.966 | 0.020 | 0.075 | 2044 / 2044 | yes | 0.9 | yes | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| 2M-replayL | layout-given | 20 | 0.898 [0.885, 0.911] | 0.892 | 0.868 | 0.966 | 0.013 | 0.038 | 2044 / 2044 | yes | 1.3 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-replayLx | layout-given | 20 | 0.924 [0.910, 0.937] | 0.919 | 0.895 | 0.966 | 0.010 | 0.032 | 2044 / 2044 | yes | 4.8 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-derppL | layout-given | 20 | 0.855 [0.838, 0.872] | 0.851 | 0.807 | 0.966 | 0.031 | 0.090 | 2043 / 2043 | yes | 1.8 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-knnL | layout-given | 20 | 0.889 [0.868, 0.909] | 0.882 | 0.831 | 0.966 | 0.009 | 0.044 | 2035 / 2035 | yes | 0.0 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-routeL | layout-given | 20 | 0.884 [0.838, 0.930] | 0.879 | 0.836 | 0.966 | 0.016 | 0.088 | 2033 / 2033 | yes | 0.2 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 2M-pooledL | layout-given | 20 | 0.005 [-0.069, 0.079] | -0.047 | -0.104 | 0.966 | 0.086 | 0.354 | 127 / 127 | yes | 0.0 | yes | fail: mean_F,worst_F,acquired_frac,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,acquired_frac,late_vs_fresh (inconclusive: no_late_decline) |

Paired differences, mean [95% CI] and category (rows: a; columns: a − cand-mech-layout and a − routeL at the same budget):

| a | − cand-mech-layout | − routeL (same budget) |
|---|---|---|
| diag-mech-norefit | +0.001 [-0.000, +0.003] **tie-equivalent** | +0.037 [-0.008, +0.081] **tie-inconclusive** |
| 2M-replay | -0.179 [-0.201, -0.156] **reversed** | -0.143 [-0.198, -0.088] **reversed** |
| 2M-replayL | -0.021 [-0.028, -0.014] **reversed** | +0.014 [-0.029, +0.057] **tie-inconclusive** |
| 2M-replayLx | +0.005 [-0.003, +0.012] **tie-equivalent** | +0.040 [-0.002, +0.082] **tie-inconclusive** |
| 2M-derppL | -0.064 [-0.076, -0.053] **reversed** | -0.029 [-0.072, +0.014] **tie-inconclusive** |
| 2M-knnL | -0.031 [-0.043, -0.018] **reversed** | +0.005 [-0.037, +0.046] **tie-inconclusive** |
| 2M-routeL | -0.035 [-0.080, +0.010] **tie-inconclusive** | – |
| 2M-pooledL | -0.915 [-0.988, -0.841] **reversed** | -0.879 [-0.968, -0.790] **reversed** |

<details><summary>Per-seed primary scores</summary>

| config | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | s10 | s11 | s12 | s13 | s14 | s15 | s16 | s17 | s18 | s19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cand-mech-layout | 0.927 | 0.912 | 0.914 | 0.860 | 0.958 | 0.938 | 0.939 | 0.907 | 0.952 | 0.947 | 0.928 | 0.933 | 0.946 | 0.877 | 0.931 | 0.866 | 0.879 | 0.940 | 0.905 | 0.927 |
| diag-mech-norefit | 0.929 | 0.912 | 0.916 | 0.860 | 0.961 | 0.938 | 0.939 | 0.922 | 0.952 | 0.947 | 0.928 | 0.933 | 0.946 | 0.878 | 0.931 | 0.866 | 0.883 | 0.941 | 0.905 | 0.927 |
| 2M-replay | 0.724 | 0.684 | 0.708 | 0.630 | 0.784 | 0.803 | 0.805 | 0.739 | 0.784 | 0.727 | 0.791 | 0.861 | 0.680 | 0.647 | 0.746 | 0.767 | 0.687 | 0.764 | 0.758 | 0.729 |
| 2M-replayL | 0.904 | 0.885 | 0.926 | 0.853 | 0.939 | 0.908 | 0.909 | 0.914 | 0.922 | 0.935 | 0.901 | 0.919 | 0.892 | 0.845 | 0.900 | 0.843 | 0.865 | 0.917 | 0.890 | 0.893 |
| 2M-replayLx | 0.937 | 0.920 | 0.955 | 0.886 | 0.958 | 0.925 | 0.934 | 0.934 | 0.961 | 0.960 | 0.926 | 0.930 | 0.940 | 0.866 | 0.918 | 0.859 | 0.907 | 0.944 | 0.906 | 0.915 |
| 2M-derppL | 0.866 | 0.854 | 0.894 | 0.806 | 0.893 | 0.874 | 0.862 | 0.866 | 0.899 | 0.909 | 0.851 | 0.892 | 0.852 | 0.808 | 0.828 | 0.800 | 0.804 | 0.885 | 0.858 | 0.801 |
| 2M-knnL | 0.921 | 0.891 | 0.942 | 0.829 | 0.933 | 0.875 | 0.905 | 0.883 | 0.932 | 0.947 | 0.888 | 0.891 | 0.929 | 0.822 | 0.872 | 0.775 | 0.879 | 0.917 | 0.876 | 0.863 |
| 2M-routeL | 0.783 | 0.946 | 0.968 | 0.845 | 0.974 | 0.945 | 0.720 | 0.956 | 0.981 | 0.977 | 0.944 | 0.745 | 0.966 | 0.723 | 0.694 | 0.858 | 0.927 | 0.970 | 0.883 | 0.874 |
| 2M-pooledL | 0.002 | -0.354 | 0.091 | -0.023 | -0.089 | -0.076 | 0.133 | 0.193 | -0.091 | 0.201 | -0.028 | 0.307 | -0.099 | -0.063 | -0.216 | 0.011 | -0.131 | 0.198 | 0.086 | 0.046 |

</details>

### E-B4 hard_cue (cue_noise 0.35; 10 sealed seeds)

![EB4H](figures/EB4H.png)

| config | group | n | primary | novel_comp | novelslot | bayes | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cand-mech-layout | candidate | 10 | 0.708 [0.671, 0.744] | 0.656 | 0.650 | 0.750 | 0.207 | 0.437 | 1598 / 1723 | yes | 5.1 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-replay | baseline | 10 | 0.601 [0.561, 0.642] | 0.081 | -0.234 | 0.750 | 0.050 | 0.136 | 2044 / 2044 | yes | 0.8 | yes | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| 2M-replayL | layout-given | 10 | 0.668 [0.620, 0.716] | 0.645 | 0.640 | 0.750 | 0.057 | 0.182 | 2044 / 2044 | yes | 1.3 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-replayLx | layout-given | 10 | 0.653 [0.595, 0.710] | 0.628 | 0.615 | 0.750 | 0.065 | 0.208 | 2044 / 2044 | yes | 4.7 | yes | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| 2M-derppL | layout-given | 10 | 0.611 [0.562, 0.661] | 0.573 | 0.570 | 0.750 | 0.113 | 0.330 | 2043 / 2043 | yes | 1.7 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-knnL | layout-given | 10 | 0.637 [0.584, 0.690] | 0.612 | 0.578 | 0.750 | 0.043 | 0.153 | 2035 / 2035 | yes | 0.0 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 2M-routeL | layout-given | 10 | 0.677 [0.627, 0.726] | 0.652 | 0.645 | 0.750 | 0.038 | 0.145 | 2033 / 2033 | yes | 0.2 | yes | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) | fail: mean_F,worst_F,late_vs_fresh (inconclusive: no_late_decline) |
| 2M-routeL-ph | layout-given (post hoc R7-DEC-2) | 10 | 0.653 [0.598, 0.709] | 0.633 | 0.601 | 0.750 | 0.036 | 0.131 | 2033 / 2033 | yes | 0.2 | yes | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: late_vs_fresh,no_late_decline) |
| 2M-pooledL | layout-given | 10 | 0.040 [-0.063, 0.143] | 0.019 | -0.010 | 0.750 | 0.098 | 0.400 | 127 / 127 | yes | 0.0 | yes | fail: mean_F,worst_F (inconclusive: acquired_frac,late_vs_fresh,no_late_decline) | fail: mean_F,worst_F (inconclusive: acquired_frac,late_vs_fresh,no_late_decline) |

Paired differences, mean [95% CI] and category (rows: a; columns: a − cand-mech-layout and a − routeL at the same budget):

| a | − cand-mech-layout | − routeL (same budget) |
|---|---|---|
| 2M-replay | -0.106 [-0.137, -0.076] **reversed** | -0.075 [-0.110, -0.040] **reversed** |
| 2M-replayL | -0.040 [-0.058, -0.021] **reversed** | -0.009 [-0.017, +0.000] **tie-equivalent** |
| 2M-replayLx | -0.055 [-0.081, -0.029] **reversed** | -0.024 [-0.036, -0.012] **reversed** |
| 2M-derppL | -0.096 [-0.120, -0.072] **reversed** | -0.065 [-0.090, -0.040] **reversed** |
| 2M-knnL | -0.071 [-0.093, -0.048] **reversed** | -0.040 [-0.050, -0.029] **reversed** |
| 2M-routeL | -0.031 [-0.052, -0.010] **reversed** | – |
| 2M-routeL-ph | -0.054 [-0.083, -0.025] **reversed** | -0.023 [-0.040, -0.006] **reversed** |
| 2M-pooledL | -0.667 [-0.770, -0.565] **reversed** | -0.636 [-0.742, -0.531] **reversed** |

<details><summary>Per-seed primary scores</summary>

| config | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
|---|---|---|---|---|---|---|---|---|---|---|
| cand-mech-layout | 0.593 | 0.663 | 0.718 | 0.760 | 0.712 | 0.707 | 0.695 | 0.748 | 0.717 | 0.763 |
| 2M-replay | 0.478 | 0.594 | 0.660 | 0.579 | 0.552 | 0.661 | 0.590 | 0.647 | 0.620 | 0.630 |
| 2M-replayL | 0.495 | 0.625 | 0.680 | 0.726 | 0.690 | 0.682 | 0.666 | 0.705 | 0.713 | 0.700 |
| 2M-replayLx | 0.444 | 0.605 | 0.656 | 0.729 | 0.686 | 0.678 | 0.644 | 0.693 | 0.691 | 0.699 |
| 2M-derppL | 0.457 | 0.568 | 0.613 | 0.669 | 0.583 | 0.568 | 0.644 | 0.672 | 0.674 | 0.666 |
| 2M-knnL | 0.449 | 0.586 | 0.645 | 0.703 | 0.652 | 0.649 | 0.631 | 0.688 | 0.695 | 0.671 |
| 2M-routeL | 0.498 | 0.644 | 0.666 | 0.743 | 0.689 | 0.711 | 0.678 | 0.719 | 0.715 | 0.703 |
| 2M-routeL-ph | 0.480 | 0.613 | 0.586 | 0.752 | 0.674 | 0.671 | 0.665 | 0.713 | 0.692 | 0.689 |
| 2M-pooledL | -0.013 | -0.023 | -0.019 | -0.083 | -0.057 | -0.133 | 0.112 | 0.200 | 0.338 | 0.079 |

</details>

### E-B4 long stream (n_tasks 480, 30,720 rows; 10 sealed seeds)

![EB4LONG](figures/EB4LONG.png)

| config | group | n | primary | novel_comp | novelslot | bayes | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cand-mech-layout | candidate | 10 | 0.938 [0.921, 0.956] | 0.924 | 0.901 | 0.970 | 0.035 | 0.111 | 8444 / 9027 | yes | 59.9 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 1M-replay | baseline | 10 | 0.952 [0.943, 0.960] | 0.261 | 0.022 | 0.970 | 0.008 | 0.020 | 1022 / 1022 | yes | 11.1 | yes | fail: mean_F,late_vs_fresh,no_late_decline (inconclusive: worst_F) | fail: mean_F,late_vs_fresh,no_late_decline (inconclusive: worst_F) |
| 16M-replay | baseline | 10 | 0.959 [0.953, 0.965] | 0.267 | 0.027 | 0.970 | 0.007 | 0.019 | 16351 / 16351 | yes | 11.5 | yes | fail: mean_F,late_vs_fresh,no_late_decline (inconclusive: worst_F) | fail: mean_F,late_vs_fresh,no_late_decline (inconclusive: worst_F) |
| 1M-replayL | layout-given | 10 | 0.949 [0.930, 0.969] | 0.946 | 0.928 | 0.970 | 0.018 | 0.063 | 1022 / 1022 | yes | 16.3 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 16M-replayL | layout-given | 10 | 0.952 [0.933, 0.972] | 0.949 | 0.935 | 0.970 | 0.015 | 0.046 | 16351 / 16351 | yes | 16.6 | yes | fail: mean_F (inconclusive: worst_F) | fail: mean_F (inconclusive: worst_F) |
| 1M-derppL | layout-given | 10 | 0.936 [0.914, 0.959] | 0.928 | 0.912 | 0.970 | 0.028 | 0.089 | 1022 / 1022 | yes | 22.2 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 16M-derppL | layout-given | 10 | 0.936 [0.911, 0.962] | 0.931 | 0.911 | 0.970 | 0.029 | 0.078 | 16345 / 16345 | yes | 22.8 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 1M-knnL | layout-given | 10 | 0.936 [0.916, 0.957] | 0.926 | 0.891 | 0.970 | 0.011 | 0.031 | 1018 / 1018 | yes | 0.5 | yes | fail: mean_F,worst_F (inconclusive: no_late_decline) | fail: mean_F,worst_F (inconclusive: no_late_decline) |
| 16M-knnL | layout-given | 10 | 0.947 [0.928, 0.967] | 0.938 | 0.914 | 0.970 | 0.006 | 0.020 | 16280 / 16280 | yes | 0.4 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 1M-routeL | layout-given | 10 | 0.948 [0.927, 0.968] | 0.941 | 0.925 | 0.970 | 0.002 | 0.009 | 1002 / 1002 | yes | 1.9 | yes | not established (inconclusive: late_vs_fresh,no_late_decline) | not established (inconclusive: late_vs_fresh,no_late_decline) |
| 16M-routeL | layout-given | 10 | 0.962 [0.941, 0.982] | 0.955 | 0.939 | 0.970 | 0.002 | 0.015 | 16336 / 16336 | yes | 4.4 | yes | not established (inconclusive: worst_F,late_vs_fresh,no_late_decline) | not established (inconclusive: worst_F,late_vs_fresh,no_late_decline) |
| 1M-routeL-ph | layout-given (post hoc R7-DEC-2) | 10 | 0.945 [0.927, 0.963] | 0.940 | 0.922 | 0.970 | 0.004 | 0.020 | 1002 / 1002 | yes | 2.3 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 16M-routeL-ph | layout-given (post hoc R7-DEC-2) | 10 | 0.959 [0.942, 0.976] | 0.954 | 0.936 | 0.970 | 0.005 | 0.025 | 16336 / 16336 | yes | 7.0 | yes | not established (inconclusive: mean_F,worst_F,no_late_decline) | not established (inconclusive: mean_F,worst_F,no_late_decline) |
| 1M-pooledL | layout-given | 10 | 0.096 [-0.038, 0.229] | 0.020 | -0.027 | 0.970 | 0.079 | 0.247 | 63 / 63 | yes | 0.6 | yes | fail: mean_F,worst_F,no_late_decline (inconclusive: acquired_frac,late_vs_fresh) | fail: mean_F,worst_F,no_late_decline (inconclusive: acquired_frac,late_vs_fresh) |

Paired differences, mean [95% CI] and category (rows: a; columns: a − cand-mech-layout and a − routeL at the same budget):

| a | − cand-mech-layout | − routeL (same budget) |
|---|---|---|
| 1M-replay | +0.013 [+0.001, +0.026] **advantage** | +0.004 [-0.011, +0.019] **tie-equivalent** |
| 16M-replay | +0.021 [+0.007, +0.035] **advantage** | -0.003 [-0.019, +0.014] **tie-equivalent** |
| 1M-replayL | +0.011 [+0.003, +0.019] **advantage** | +0.002 [-0.003, +0.007] **tie-equivalent** |
| 16M-replayL | +0.014 [+0.006, +0.022] **advantage** | -0.009 [-0.014, -0.004] **reversed** |
| 1M-derppL | -0.002 [-0.012, +0.008] **tie-equivalent** | -0.011 [-0.019, -0.004] **reversed** |
| 16M-derppL | -0.002 [-0.017, +0.013] **tie-equivalent** | -0.025 [-0.037, -0.014] **reversed** |
| 1M-knnL | -0.002 [-0.011, +0.007] **tie-equivalent** | -0.011 [-0.018, -0.004] **reversed** |
| 16M-knnL | +0.009 [+0.001, +0.017] **advantage** | -0.015 [-0.018, -0.011] **reversed** |
| 1M-routeL | +0.010 [+0.002, +0.017] **advantage** | – |
| 16M-routeL | +0.023 [+0.017, +0.030] **advantage** | – |
| 1M-routeL-ph | +0.007 [+0.001, +0.013] **advantage** | -0.003 [-0.008, +0.002] **tie-equivalent** |
| 16M-routeL-ph | +0.021 [+0.015, +0.027] **advantage** | -0.002 [-0.008, +0.003] **tie-equivalent** |
| 1M-pooledL | -0.843 [-0.977, -0.709] **reversed** | -0.852 [-0.985, -0.720] **reversed** |

<details><summary>Per-seed primary scores</summary>

| config | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
|---|---|---|---|---|---|---|---|---|---|---|
| cand-mech-layout | 0.961 | 0.929 | 0.965 | 0.947 | 0.945 | 0.933 | 0.884 | 0.948 | 0.916 | 0.956 |
| 1M-replay | 0.967 | 0.948 | 0.971 | 0.962 | 0.947 | 0.948 | 0.935 | 0.951 | 0.942 | 0.944 |
| 16M-replay | 0.969 | 0.959 | 0.974 | 0.964 | 0.960 | 0.953 | 0.947 | 0.959 | 0.955 | 0.953 |
| 1M-replayL | 0.964 | 0.947 | 0.983 | 0.965 | 0.960 | 0.946 | 0.904 | 0.951 | 0.901 | 0.972 |
| 16M-replayL | 0.969 | 0.953 | 0.984 | 0.967 | 0.961 | 0.952 | 0.909 | 0.953 | 0.903 | 0.974 |
| 1M-derppL | 0.956 | 0.926 | 0.974 | 0.953 | 0.930 | 0.944 | 0.883 | 0.946 | 0.883 | 0.970 |
| 16M-derppL | 0.955 | 0.933 | 0.977 | 0.959 | 0.935 | 0.941 | 0.894 | 0.944 | 0.859 | 0.966 |
| 1M-knnL | 0.949 | 0.934 | 0.970 | 0.957 | 0.952 | 0.920 | 0.891 | 0.939 | 0.889 | 0.964 |
| 16M-knnL | 0.961 | 0.950 | 0.979 | 0.963 | 0.960 | 0.944 | 0.900 | 0.945 | 0.900 | 0.970 |
| 1M-routeL | 0.965 | 0.951 | 0.978 | 0.967 | 0.958 | 0.950 | 0.888 | 0.954 | 0.904 | 0.963 |
| 16M-routeL | 0.976 | 0.964 | 0.991 | 0.977 | 0.980 | 0.961 | 0.902 | 0.965 | 0.920 | 0.982 |
| 1M-routeL-ph | 0.961 | 0.947 | 0.977 | 0.962 | 0.949 | 0.935 | 0.899 | 0.953 | 0.908 | 0.961 |
| 16M-routeL-ph | 0.972 | 0.961 | 0.989 | 0.970 | 0.970 | 0.946 | 0.914 | 0.964 | 0.925 | 0.981 |
| 1M-pooledL | -0.134 | -0.062 | 0.118 | 0.384 | 0.076 | 0.089 | 0.158 | 0.418 | -0.098 | 0.006 |

</details>

### POST HOC R7-DEC-1: E-B4 calib, re-tuned routeL / longer-optimised replayL (20 new sealed seeds)

![EB4PH](figures/EB4PH.png)

| config | group | n | primary | novel_comp | novelslot | bayes | F | Fw | bytes KiB (mean / max) | ok | CPU | bit | Level-3 | Level-3 post hoc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cand-mech-layout | candidate | 20 | 0.902 [0.887, 0.917] | 0.895 | 0.877 | 0.954 | 0.053 | 0.142 | 1521 / 1718 | yes | 5.4 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-replayL | layout-given | 20 | 0.875 [0.855, 0.895] | 0.871 | 0.845 | 0.954 | 0.014 | 0.050 | 2044 / 2044 | yes | 1.4 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-replayLx2-ph | layout-given | 20 | 0.904 [0.883, 0.925] | 0.900 | 0.876 | 0.954 | 0.011 | 0.034 | 2044 / 2044 | yes | 9.5 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-knnL | layout-given | 20 | 0.867 [0.843, 0.891] | 0.851 | 0.810 | 0.954 | 0.012 | 0.055 | 2035 / 2035 | yes | 0.0 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |
| 2M-routeL-ph | layout-given | 20 | 0.924 [0.908, 0.940] | 0.922 | 0.910 | 0.954 | 0.010 | 0.039 | 2033 / 2033 | yes | 0.2 | yes | fail: mean_F,worst_F | fail: mean_F,worst_F |

Paired differences, mean [95% CI] and category (rows: a; columns: a − cand-mech-layout and a − routeL at the same budget):

| a | − cand-mech-layout | − routeL (same budget) |
|---|---|---|
| 2M-replayL | -0.027 [-0.035, -0.020] **reversed** | -0.049 [-0.055, -0.043] **reversed** |
| 2M-replayLx2-ph | +0.001 [-0.006, +0.009] **tie-equivalent** | -0.020 [-0.027, -0.014] **reversed** |
| 2M-knnL | -0.035 [-0.047, -0.024] **reversed** | -0.057 [-0.068, -0.046] **reversed** |
| 2M-routeL-ph | +0.022 [+0.018, +0.026] **advantage** | – |

<details><summary>Per-seed primary scores</summary>

| config | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | s10 | s11 | s12 | s13 | s14 | s15 | s16 | s17 | s18 | s19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cand-mech-layout | 0.925 | 0.957 | 0.899 | 0.880 | 0.921 | 0.925 | 0.866 | 0.861 | 0.854 | 0.900 | 0.934 | 0.918 | 0.882 | 0.882 | 0.946 | 0.899 | 0.847 | 0.907 | 0.894 | 0.950 |
| 2M-replayL | 0.903 | 0.937 | 0.856 | 0.841 | 0.906 | 0.893 | 0.820 | 0.840 | 0.775 | 0.880 | 0.920 | 0.882 | 0.860 | 0.854 | 0.940 | 0.868 | 0.830 | 0.888 | 0.875 | 0.931 |
| 2M-replayLx2-ph | 0.946 | 0.969 | 0.905 | 0.875 | 0.931 | 0.923 | 0.834 | 0.846 | 0.813 | 0.908 | 0.942 | 0.923 | 0.900 | 0.886 | 0.966 | 0.886 | 0.845 | 0.926 | 0.894 | 0.959 |
| 2M-knnL | 0.916 | 0.942 | 0.880 | 0.830 | 0.881 | 0.898 | 0.804 | 0.801 | 0.757 | 0.841 | 0.892 | 0.891 | 0.878 | 0.817 | 0.947 | 0.853 | 0.812 | 0.894 | 0.870 | 0.938 |
| 2M-routeL-ph | 0.956 | 0.969 | 0.910 | 0.895 | 0.951 | 0.940 | 0.888 | 0.875 | 0.853 | 0.924 | 0.963 | 0.941 | 0.916 | 0.911 | 0.963 | 0.926 | 0.874 | 0.936 | 0.919 | 0.972 |

</details>

## 4. Secondary (not a prediction): calib seeds pooled across R6, R7 and the post-hoc experiment

Same arms, code, hyper-parameters and budget (2 MiB) in R6-CONF-EB4 (10 seeds), R7-CONF-EB4 (20) and R7-CONF-EB4PH (20; replay not run there); disjoint seed namespaces, so the paired differences are independent.

| cand-mech-layout − | R6 (n) | R7 (n) | R7 post hoc (n) | pooled (n) |
|---|---|---|---|---|
| 2M-replayL | +0.028 [+0.016, +0.040] **advantage** (10) | +0.021 [+0.014, +0.028] **advantage** (20) | +0.027 [+0.020, +0.035] **advantage** (20) | +0.025 [+0.021, +0.029] **advantage** (50) |
| 2M-knnL | +0.037 [+0.020, +0.055] **advantage** (10) | +0.031 [+0.018, +0.043] **advantage** (20) | +0.035 [+0.024, +0.047] **advantage** (20) | +0.034 [+0.027, +0.041] **advantage** (50) |
| 2M-replay | +0.202 [+0.172, +0.232] **advantage** (10) | +0.179 [+0.156, +0.201] **advantage** (20) | – (0) | +0.186 [+0.169, +0.204] **advantage** (30) |

## 4b. EXPLORATORY, POST HOC: why routeL's registered selection fails on some episodes

`experiments/R7-PLAN/diag_routes_dev.py` → `experiments/R7-PLAN/logs/diag_routes_dev.txt` (dev seeds only; the generator's private assignments and cue means are used for this analysis only, never by a learner):

- dev seeds 2000-2039 (n = 40), in process, dev split; routeL at the registered selection (tau 1.1) ends with 4-7 routes (median 6) for 6 mechanisms and has a route mixing two mechanisms (> 20 % each) on 18 / 40 episodes; mean score 0.873 (with a mixed route 0.779, without 0.950); correlation of the score with the smallest distance between two mechanisms' cue means 0.57.
- routeL − mech-layout per dev seed: tau 1.1 -0.042 [-0.073, -0.010]; tau 0.8 +0.017 [+0.014, +0.020] (routeL at tau 0.8 ahead on 38 / 40 seeds; mean scores tau 0.8 0.932, mech-layout 0.915).

## 5. Status and failures

- R7-CONF-EB4: 180 done, 0 failed, 0 pending
- R7-CONF-EB4H: 80 done, 0 failed, 0 pending
- R7-CONF-EB4HPH: 10 done, 0 failed, 0 pending
- R7-CONF-EB4LONG: 120 done, 0 failed, 0 pending
- R7-CONF-EB4LONGPH: 20 done, 0 failed, 0 pending
- R7-CONF-EB4PH: 100 done, 0 failed, 0 pending
