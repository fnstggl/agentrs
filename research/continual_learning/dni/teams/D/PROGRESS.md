# Team D progress (Compositional neural intelligence; RQ-C / Family 3 / Tier 2)

CPUs 54-55 only (`taskset -c 54` / `taskset -c 55`), one thread per process. Python `/workspace/venvs/clr/bin/python`,
`PYTHONPATH=src:.` from the research root.

## Status (2026-12-10)

- [x] Read preamble, charter, frontier, DIRECTIVE Part 7 §6/§9/§13/§14, E-B4 / E-B9 generators, R5 / R7 reports.
- [x] Literature deep-read (three helper read-outs of the primary sources and code; see SYNTHESIS.md).
- [x] Tier-2 generator `tier2/t2tape.py` (+ tests `tier2/test_t2tape.py`, 4 pass) + `tier2/TIER2.md` (calibration §5
      pending) + harness `tier2/harness.py`.
- [x] Controls `tier2/controls.py`: kNN / exact RF ridge (windows r=1..3, global), monolithic conv (fresh / joint /
      replay / ft, embedding-fit or full fine-tune adaptation), flat MLP, soft learned modularity (Mendez-style),
      ORACLE-LAYOUT NMN. Mono conv lightly tuned on seed-0 VAL of trained tasks (`tier2/tune_mono.py`,
      runs/tune_mono.json): lr 1e-3, 12k joint steps.
- [x] SYNTHESIS.md.
- [x] PROPOSAL_D1.md (written BEFORE the first full EGL result; predictions §6) + prototype `learner/egl.py`.
- [x] Calibration runs (controls, dev seeds 0-4 / 0-2) -> TIER2.md §5 + LOG.jsonl.
- [x] EGL main + ablations (r2, nodefer, nomacro, shuffled, mem3k, lowdata, big96, noisy, thresholds 0.5) and
      geometry discovery (`learner/geometry.py`, arm `eglg`) on scrambled -> LOG.jsonl (team D, 30+ records).
- [x] `big` (V 8, L 16, K 11, 256 tapes per task) seed 0: 1.000 on every group, 11/11 primitives, but 18.7 CPU-min
      (search cost is the next bottleneck; run 6bb56227a5f7).

## Process note

A first copy of the threshold-0.5 batch (`calib_egl4.sh`, waiting on CPU 55) was superseded by `calib_egl4b.sh` on
CPU 54. Killing its recorded wrapper PID did not stop the script. Its child script and python process (own
descendants) were killed at 07:11 UTC. They had not written any JSON: all recorded t05 results come from
`calib_egl4b.sh` (file times 06:49 / 06:58 / 07:03). The only effect was to slow the `big` seed-0 run by sharing
CPU 55.

## Next (recommended)

EGL v1 = MDL acceptance pooled over pending tasks with an explicit error model (H-C4). Run it on `noisy` / `lowdata` /
`big` first, then on the `mnist` render (H-C3): the perception module must be the first discovered mechanism, and
its errors act as noise. That is the link from Family 3 to learned nonlinear representations.

## How to resume

- Runner: `python -m dni.teams.D.run_t2 --arm <arm> --seeds 0 1 2 3 4 [--curve]` -> `runs/t2_<arm>_<preset>.json`;
  then `python -m dni.teams.D.record_json <json> <hyp> <decision> "<reason>"`.
- Control batch: `dni/teams/D/calib_controls.sh` (CPU 54).

## Design decisions (why)

1. Tier 2 = compositions of unknown measure-preserving local rewrite rules on token tapes (T2-TAPE). Rationale and
   E-B4 / E-B9 weaknesses addressed: TIER2.md §1.

## Results (2026-12-10, discovery mode, dev seeds; LOG.jsonl team D)

Table: `python dni/teams/D/summarize.py` (seed means; held-out = 8-shot adaptation on a copy). Copied below at the
end of the session (section "Table").

**Main finding (H-C1a, run 187d308d241c).** EGL on T2-TAPE calib, no layout, opaque context codes, 5 seeds.
- Held-out (8 shots): h2 0.986, h3 0.977, hmacro 0.972, hlate 0.971, hprim 0.995, h4macro 0.952.
- Trained: d1 0.997, d2 0.990, d3 0.976, late 0.979.
- Forgetting exactly 0 (average, worst and transient). BWT +0.105 (deferred tasks resolved later).
- 8 modules for 8 true primitives in every seed, all aligned ≥ 0.99. Held-out program recovery 1.0.
- 28.5 k parameters (3.6 k active per depth). 37-127 CPU-s per seed.

**Controls (TIER2 §5).**
- Memorisers (kNN / exact RF ridge, any radius, retrieval labelled): ≤ 0.005 on every held-out composite; they
  memorise depth-1 only.
- Monolithic conv (joint, replay, fine-tune-all adaptation) and flat MLP: they do not acquire trained composites
  (d2 ≤ 0.04) and score ≈ 0 held out.
- ORACLE-LAYOUT NMN: 0.99-1.00 everywhere.

**Capability vs library size (EGL, `--curve`, seed means at phase ends).**

| after | modules | macros | h2 | h3 | hmacro | hlate | hprim | h4macro |
|---|---|---|---|---|---|---|---|---|
| depth-1 phase | 4 | 0 | 0.46 | 0.26 | 0.00 | 0.00 | 0.01 | 0.00 |
| depth-2 phase | 6 | 0 | 0.99 | 0.98 | 0.97 | 0.00 | 0.50 | 0.00 |
| depth-3 phase | 6 | 1.4 | 0.99 | 0.98 | 0.97 | 0.00 | 0.50 | 0.95 |
| late phase | 8 | 1.4 | 0.99 | 0.98 | 0.97 | 0.97 | 1.00 | 0.95 |

Capability appears exactly when the mechanisms it needs are owned. Depth-4 programs become reachable when macros
appear.

**Ablations and stress tests.**

| Run | Result |
|---|---|
| nomacro | identical except h4macro 0.00 (by construction of the 3-symbol search; macros buy reach per search cost) |
| r2 (radius-2 modules) | 0 modules, all ≈ 0. A radius-2 module overfits one task: held-out 0.56 vs 0.996 for radius 1 (D-F7). |
| nodefer_v2 | pre-registered prediction refuted (D-F8). Held-out unchanged; deferred trained tasks lost (d2 0.85, late 0.82). |
| shuffled (no curriculum) | h3 0.848 seed mean; seed 2 fails (4/8 primitives) because the 512-tape deferral store evicts the only contexts of latent primitives (D-F5) → egl_mem3k run. |
| lowdata (32 tapes per task) | total failure, 0 modules. Per-task evidence < module description length (D-F4). |
| big96 | failure, same cause (D-F6). `big` (256 tapes per task) rerun. |
| scrambled geometry | EGL v0 ≈ 0. ORACLE-LAYOUT with hidden geometry is also ≈ 0, so geometry is part of the layout. **eglg** (geometry discovered from the first task by a collision-agreement test over position triples, then EGL) matches calib: h3 0.975, hprim 0.994, 8/8 primitives, 5/5 seeds (e07d163c6667). |
| shuffled + 3,072-tape deferral store (egl_mem3k) | h2 0.970, h3 0.915, hprim 0.988; failing seed 2 recovers (D-F5 confirmed, d085c61dc6f8). |
| noisy (5 % target noise) | EGL v0 h3 0.20, 2-3/8 primitives (D-F9). Thresholds 0.5: h2 0.874, h3 0.689, hprim 0.956, i.e. partial; noisy-trained modules compound errors. Thresholds 0.5 on clean calib: no regression. On lowdata they admit bad modules (h3 0.04). |
| soft learned modularity (3 seeds) | ≤ 0.007 on every held-out group, d1 0.13 (edb28f68352d). |

**Pre-registered predictions (PROPOSAL_D1 §6).**
- H-C1a: met.
- H-C1b: met (hprim 0.995; modules = K_true; 8/8 aligned).
- H-C1c: the r2 drop held, but via learnability, not absorption.
- H-C1d: refuted.
- Retention: met (0 forgetting; conv_replay does not even acquire).
- Curriculum: met on the seed mean (h3 0.848 ≥ 0.8), failed on 1/5 seeds.
- Compute: met (≤ 2.2 CPU-min per seed).

### Table (all runs; seed means; `python dni/teams/D/summarize.py`)

| preset | arm | seeds | d1 | d2 | d3 | late | h2 | h3 | hmacro | hlate | hprim | h4macro | avg forgetting | held-out program recovery | modules (aligned) | total params | CPU-s/seed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| big | egl | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 11.0 (11.0) | 43384 | 1120 |
| big96 | egl | 3 | 0.508 | 0.068 | 0.000 | 0.003 | 0.101 | 0.024 | 0.001 | -0.003 | -0.001 | -0.001 | 0.001 | 0.000 | 2.7 (0.0) | 7888 | 149 |
| calib | conv_fresh | 3 | 0.591 | 0.048 | 0.003 | 0.029 | 0.006 | 0.001 | -0.002 | -0.000 | 0.045 | 0.004 | - | - | - | 1681512 | 197 |
| calib | conv_joint | 3 | 0.385 | 0.033 | 0.005 | 0.020 | 0.002 | 0.003 | -0.004 | 0.002 | 0.000 | 0.002 | - | - | - | 60486 | 183 |
| calib | conv_joint_ftall | 3 | 0.385 | 0.033 | 0.005 | 0.020 | 0.006 | 0.001 | -0.003 | 0.001 | 0.037 | -0.003 | - | - | - | 60486 | 186 |
| calib | conv_replay | 3 | 0.252 | 0.011 | 0.002 | -0.001 | -0.001 | 0.003 | 0.001 | 0.002 | -0.003 | -0.002 | 0.056 | - | - | 60486 | 188 |
| calib | egl | 5 | 0.997 | 0.990 | 0.976 | 0.979 | 0.986 | 0.977 | 0.972 | 0.971 | 0.995 | 0.952 | 0.000 | 1.000 | 8.0 (8.0) | 28464 | 86 |
| calib | egl_nodefer | 5 | 0.997 | 0.851 | 0.971 | 0.817 | 0.985 | 0.975 | 0.965 | 0.971 | 0.995 | 0.942 | -0.014 | 1.000 | 8.0 (8.0) | 28464 | 58 |
| calib | egl_nomacro | 5 | 0.997 | 0.989 | 0.971 | 0.978 | 0.985 | 0.975 | 0.965 | 0.969 | 0.995 | -0.000 | 0.000 | 0.885 | 8.0 (8.0) | 28464 | 74 |
| calib | egl_r2 | 5 | 0.002 | -0.001 | 0.000 | 0.002 | -0.002 | -0.001 | -0.003 | 0.001 | -0.001 | 0.001 | 0.000 | - | 0.0 (0.0) | 0 | 9 |
| calib | egl_t05 | 3 | 0.997 | 0.988 | 0.963 | 0.973 | 0.979 | 0.967 | 0.954 | 0.959 | 0.993 | 0.925 | 0.000 | 1.000 | 8.0 (8.0) | 28464 | 100 |
| calib | knn_r1 | 5 | 0.998 | 0.010 | 0.001 | 0.009 | 0.003 | -0.001 | -0.005 | 0.002 | 0.297 | -0.001 | - | - | - | 0 | 1 |
| calib | knn_r2 | 5 | 0.533 | 0.150 | 0.002 | 0.082 | 0.005 | 0.002 | 0.001 | 0.001 | 0.124 | -0.002 | - | - | - | 0 | 1 |
| calib | knn_r3 | 5 | 0.312 | 0.074 | 0.002 | 0.042 | 0.004 | 0.001 | -0.001 | 0.003 | 0.087 | -0.003 | - | - | - | 0 | 1 |
| calib | mlp_joint | 5 | 0.002 | -0.001 | -0.002 | 0.000 | -0.001 | 0.000 | 0.003 | -0.003 | 0.002 | 0.002 | - | - | - | 138360 | 60 |
| calib | oracle_nmn | 5 | 1.000 | 1.000 | 1.000 | 0.992 | 1.000 | 1.000 | 1.000 | 0.992 | 0.998 | 1.000 | - | 1.000 | - | 46128 | 29 |
| calib | rf_global | 5 | 0.014 | -0.000 | 0.001 | 0.002 | 0.001 | -0.001 | 0.003 | -0.002 | 0.002 | -0.004 | - | - | - | 4128768 | 1 |
| calib | rf_r1 | 5 | 0.998 | 0.012 | -0.001 | 0.011 | 0.004 | 0.000 | -0.004 | 0.001 | 0.295 | 0.000 | - | - | - | 344064 | 20 |
| calib | rf_r2 | 5 | 0.585 | 0.156 | 0.003 | 0.083 | 0.005 | 0.000 | -0.004 | 0.000 | 0.092 | -0.003 | - | - | - | 344064 | 20 |
| calib | rf_r3 | 5 | 0.284 | 0.028 | 0.004 | 0.017 | 0.005 | 0.001 | -0.007 | -0.001 | 0.038 | -0.000 | - | - | - | 344064 | 20 |
| calib | soft_modular_joint | 3 | 0.133 | 0.002 | 0.002 | 0.002 | 0.001 | 0.001 | -0.000 | -0.002 | 0.007 | 0.003 | - | - | - | 36812 | 750 |
| lowdata | egl | 5 | 0.002 | -0.001 | 0.000 | 0.002 | -0.002 | -0.001 | -0.003 | 0.001 | -0.001 | 0.001 | 0.000 | - | 0.0 (0.0) | 0 | 5 |
| lowdata | egl_t05 | 3 | 0.814 | 0.255 | 0.081 | 0.030 | 0.197 | 0.040 | 0.020 | -0.003 | 0.106 | 0.004 | 0.001 | 0.000 | 4.7 (0.0) | 14232 | 188 |
| noisy | egl | 3 | 0.991 | 0.388 | 0.215 | 0.002 | 0.354 | 0.202 | 0.000 | -0.005 | 0.001 | -0.003 | 0.001 | 0.090 | 4.3 (2.3) | 14232 | 198 |
| noisy | egl_t05 | 3 | 0.991 | 0.872 | 0.705 | 0.743 | 0.874 | 0.688 | 0.688 | 0.660 | 0.956 | 0.474 | 0.000 | 0.090 | 8.0 (2.7) | 28464 | 122 |
| scrambled | egl | 3 | 0.002 | -0.000 | -0.001 | 0.003 | -0.000 | -0.003 | -0.001 | -0.002 | -0.000 | 0.006 | 0.000 | - | 0.0 (0.0) | 0 | 0 |
| scrambled | eglg | 5 | 0.997 | 0.988 | 0.970 | 0.978 | 0.984 | 0.975 | 0.959 | 0.968 | 0.994 | 0.946 | 0.000 | 1.000 | 8.0 (8.0) | 28464 | 75 |
| scrambled | knn_r3 | 3 | 0.011 | 0.001 | 0.002 | 0.002 | 0.003 | -0.000 | -0.002 | -0.005 | 0.006 | -0.002 | - | - | - | 0 | 1 |
| scrambled | oracle_nmn | 3 | 0.016 | -0.001 | 0.004 | 0.000 | 0.003 | 0.001 | -0.002 | -0.005 | -0.001 | 0.003 | - | 1.000 | - | 46128 | 29 |
| shuffled | egl | 5 | 0.995 | 0.791 | 0.720 | 0.869 | 0.876 | 0.848 | 0.847 | 0.763 | 0.891 | 0.550 | 0.000 | 0.708 | 7.8 (6.6) | 32022 | 194 |
| shuffled | egl_mem3k | 5 | 0.994 | 0.964 | 0.922 | 0.967 | 0.970 | 0.915 | 0.924 | 0.953 | 0.988 | 0.707 | 0.000 | 0.808 | 8.4 (7.2) | 32022 | 254 |
