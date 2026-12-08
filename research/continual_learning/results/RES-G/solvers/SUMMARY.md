# RES-G solver study (float64; dev seeds; reference = QR + long-double refinement)

Per group: max over seeds. relW = ||W - W_ref||_F / ||W_ref||_F; probe err = max |Z_probe (W - W_ref)| / max |Z_probe W_ref| (E-B1: span split; synth: 1,000 held-out rows). low-E R2: R2 on the E-B1 late low-energy unit probes vs the noise-free oracle (reference value in the header). Failures are listed, never dropped. [EMP-ours]

## EB1-calib|lam0.01  (d = 64, n = 1440, max cond(A) = 2.11e+04, reference low-E R2 = 0.008)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 1.7e+00 | 1.7e+00 | -1.468 | 0.002 | 5888 | omitted_rel_fro=0.76 |
| frequent_directions | approximate | 7.3e-01 | 7.0e-01 | -0.003 | 0.021 | 17920 | delta=51 |
| nystrom | approximate | 1.6e+03 | 1.5e+03 | 0.003 | 0.002 | 9728 | S_rel_err_fro=0.37 |
| truncated_eig | approximate | 1.1e+03 | 9.1e+02 | 0.008 | 0.002 | 9856 | discarded_spectral_fraction=0.21 |
| cholesky | exact | 1.2e-12 | 9.5e-13 | 0.008 | 0.002 | 34304 |  |
| incremental_qr | exact | 1.1e-14 | 9.8e-15 | 0.008 | 0.023 | 18176 |  |
| sparse_direct | exact | 1.2e-12 | 1.3e-12 | 0.008 | 0.054 | 50948 | density=1 |
| sqrt_rls_potter | exact | 2.7e-15 | 2.1e-15 | 0.008 | 0.052 | 34304 |  |
| woodbury_PB_block_nosym | exact | 1.7e-12 | 1.4e-12 | 0.008 | 0.005 | 34304 | sym_err_rel=5.4e-16, min_eig_P=0.0047 |
| woodbury_PB_block_sym | exact | 1.4e-12 | 9.7e-13 | 0.008 | 0.007 | 34304 | sym_err_rel=0, min_eig_P=0.0047 |
| woodbury_innov_block_nosym | exact | 2.2e-15 | 1.5e-15 | 0.008 | 0.006 | 34304 | sym_err_rel=5.4e-16, min_eig_P=0.0047 |
| woodbury_innov_block_sym | exact | 2.2e-15 | 1.3e-15 | 0.008 | 0.007 | 34304 | sym_err_rel=0, min_eig_P=0.0047 |
| woodbury_innov_sm_nosym | exact | 2.6e-15 | 1.8e-15 | 0.008 | 0.074 | 34304 | sym_err_rel=2.8e-16, min_eig_P=0.0047 |
| woodbury_innov_sm_sym | exact | 2.6e-15 | 2.1e-15 | 0.008 | 0.092 | 34304 | sym_err_rel=0, min_eig_P=0.0047 |
| pcg | exact-to-tol | 9.3e-08 | 6.4e-08 | 0.008 | 0.009 | 35840 | true_rel_residual=4.3e-11, W_err_bound_fro=3.4e-07, iterations=4e+02 |

## EB1-calib|lam1e-06  (d = 64, n = 1440, max cond(A) = 2.11e+08, reference low-E R2 = 1.000)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 1.7e+00 | 1.5e+00 | -1.478 | 0.002 | 5888 | omitted_rel_fro=0.76 |
| frequent_directions | approximate | 7.7e-01 | 8.3e-01 | -0.003 | 0.026 | 17920 | delta=51 |
| nystrom | approximate | 1.5e+07 | 1.4e+07 | -9472.899 | 0.003 | 9728 | S_rel_err_fro=0.37 |
| truncated_eig | approximate | 9.9e+06 | 8.5e+06 | -3039.049 | 0.002 | 9856 | discarded_spectral_fraction=0.21 |
| cholesky | exact | 9.5e-09 | 2.7e-10 | 1.000 | 0.002 | 34304 |  |
| incremental_qr | exact | 1.8e-11 | 2.7e-13 | 1.000 | 0.031 | 18176 |  |
| sparse_direct | exact | 7.8e-09 | 2.7e-10 | 1.000 | 0.061 | 50948 | density=1 |
| sqrt_rls_potter | exact | 1.8e-11 | 2.8e-13 | 1.000 | 0.057 | 34304 |  |
| woodbury_PB_block_nosym | exact | 1.6e-08 | 1.3e-08 | 1.000 | 0.006 | 34304 | sym_err_rel=6.9e-16, min_eig_P=0.0047 |
| woodbury_PB_block_sym | exact | 1.0e-08 | 7.6e-09 | 1.000 | 0.008 | 34304 | sym_err_rel=0, min_eig_P=0.0047 |
| woodbury_innov_block_nosym | exact | 1.8e-11 | 2.8e-13 | 1.000 | 0.006 | 34304 | sym_err_rel=6.9e-16, min_eig_P=0.0047 |
| woodbury_innov_block_sym | exact | 1.8e-11 | 2.8e-13 | 1.000 | 0.009 | 34304 | sym_err_rel=0, min_eig_P=0.0047 |
| woodbury_innov_sm_nosym | exact | 1.8e-11 | 2.8e-13 | 1.000 | 0.071 | 34304 | sym_err_rel=3.7e-16, min_eig_P=0.0047 |
| woodbury_innov_sm_sym | exact | 1.8e-11 | 2.8e-13 | 1.000 | 0.081 | 34304 | sym_err_rel=0, min_eig_P=0.0047 |
| pcg | exact-to-tol | 1.1e-03 | 2.3e-06 | 1.000 | 0.015 | 35840 | true_rel_residual=3.4e-11, W_err_bound_fro=0.0026, iterations=8.4e+02 |

## EB1-full|lam0.01  (d = 256, n = 6400, max cond(A) = 3.55e+04, reference low-E R2 = -0.000)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 3.1e+00 | 3.7e+00 | -3.047 | 0.084 | 25600 | omitted_rel_fro=0.91 |
| frequent_directions | approximate | 7.3e-01 | 7.2e-01 | -0.000 | 0.551 | 270336 | delta=14 |
| nystrom | approximate | 4.5e+02 | 4.1e+02 | -0.000 | 0.086 | 139264 | S_rel_err_fro=0.14 |
| truncated_eig | approximate | 2.3e+02 | 2.6e+02 | -0.000 | 0.092 | 139776 | discarded_spectral_fraction=0.056 |
| cholesky | exact | 3.3e-12 | 1.5e-12 | -0.000 | 0.086 | 532480 |  |
| incremental_qr | exact | 2.0e-14 | 1.1e-14 | -0.000 | 1.878 | 271360 |  |
| sparse_direct | exact | 3.2e-12 | 2.1e-12 | -0.000 | 1.586 | 795652 | density=1 |
| sqrt_rls_potter | exact | 6.9e-15 | 4.6e-15 | -0.000 | 1.307 | 532480 |  |
| woodbury_PB_block_nosym | exact | 3.9e-12 | 3.1e-12 | -0.000 | 0.129 | 532480 | sym_err_rel=7.7e-16, min_eig_P=0.0028 |
| woodbury_PB_block_sym | exact | 3.5e-12 | 2.3e-12 | -0.000 | 0.201 | 532480 | sym_err_rel=0, min_eig_P=0.0028 |
| woodbury_innov_block_nosym | exact | 5.6e-15 | 3.8e-15 | -0.000 | 0.138 | 532480 | sym_err_rel=7.7e-16, min_eig_P=0.0028 |
| woodbury_innov_block_sym | exact | 5.6e-15 | 3.8e-15 | -0.000 | 0.213 | 532480 | sym_err_rel=0, min_eig_P=0.0028 |
| woodbury_innov_sm_nosym | exact | 6.6e-15 | 5.0e-15 | -0.000 | 1.643 | 532480 | sym_err_rel=3.3e-16, min_eig_P=0.0028 |
| woodbury_innov_sm_sym | exact | 6.4e-15 | 4.9e-15 | -0.000 | 2.884 | 532480 | sym_err_rel=0, min_eig_P=0.0028 |
| pcg | exact-to-tol | 4.4e-08 | 2.5e-08 | -0.000 | 0.141 | 540672 | true_rel_residual=4.1e-11, W_err_bound_fro=4.4e-07, iterations=2.5e+03 |

## EB1-full|lam1e-06  (d = 256, n = 6400, max cond(A) = 3.55e+08, reference low-E R2 = 0.415)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 3.0e+00 | 3.6e+00 | -3.060 | 0.085 | 25600 | omitted_rel_fro=0.91 |
| frequent_directions | approximate | 7.4e-01 | 7.1e-01 | -0.000 | 0.539 | 270336 | delta=14 |
| nystrom | approximate | 4.4e+06 | 4.1e+06 | 0.397 | 0.087 | 139264 | S_rel_err_fro=0.14 |
| truncated_eig | approximate | 2.3e+06 | 2.6e+06 | 0.524 | 0.091 | 139776 | discarded_spectral_fraction=0.056 |
| cholesky | exact | 3.1e-08 | 1.2e-08 | 0.415 | 0.101 | 532480 |  |
| incremental_qr | exact | 5.0e-11 | 2.9e-11 | 0.415 | 2.185 | 271360 |  |
| sparse_direct | exact | 2.8e-08 | 1.1e-08 | 0.415 | 1.584 | 795652 | density=1 |
| sqrt_rls_potter | exact | 5.0e-11 | 2.9e-11 | 0.415 | 1.234 | 532480 |  |
| woodbury_PB_block_nosym | exact | 3.9e-08 | 2.6e-08 | 0.415 | 0.133 | 532480 | sym_err_rel=7.5e-16, min_eig_P=0.0028 |
| woodbury_PB_block_sym | exact | 3.9e-08 | 2.6e-08 | 0.415 | 0.201 | 532480 | sym_err_rel=0, min_eig_P=0.0028 |
| woodbury_innov_block_nosym | exact | 5.0e-11 | 2.9e-11 | 0.415 | 0.133 | 532480 | sym_err_rel=7.5e-16, min_eig_P=0.0028 |
| woodbury_innov_block_sym | exact | 5.0e-11 | 2.9e-11 | 0.415 | 0.201 | 532480 | sym_err_rel=0, min_eig_P=0.0028 |
| woodbury_innov_sm_nosym | exact | 5.0e-11 | 2.9e-11 | 0.415 | 1.608 | 532480 | sym_err_rel=3.7e-16, min_eig_P=0.0028 |
| woodbury_innov_sm_sym | exact | 5.0e-11 | 2.9e-11 | 0.415 | 2.737 | 532480 | sym_err_rel=0, min_eig_P=0.0028 |
| pcg | exact-to-tol | 7.5e-04 | 5.5e-04 | 0.415 | 0.167 | 540672 | true_rel_residual=4.5e-11, W_err_bound_fro=0.0047, iterations=3.7e+03 |

## sparse-routed|lam0.01  (d = 128, n = 1440, max cond(A) = 3.34e+03)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 2.9e-15 | 2.9e-15 | nan | 0.006 | 11776 | omitted_rel_fro=0 |
| frequent_directions | approximate | 8.6e-01 | 8.5e-01 | nan | 0.088 | 68608 | delta=1.9e+02 |
| nystrom | approximate | 4.4e+03 | 6.3e+03 | nan | 0.008 | 35840 | S_rel_err_fro=0.26 |
| truncated_eig | approximate | 2.7e+03 | 4.4e+03 | nan | 0.008 | 36096 | discarded_spectral_fraction=0.17 |
| cholesky | exact | 3.0e-15 | 2.9e-15 | nan | 0.005 | 134144 |  |
| incremental_qr | exact | 1.8e-15 | 2.0e-15 | nan | 0.086 | 69120 |  |
| sparse_direct | exact | 2.8e-15 | 3.2e-15 | nan | 0.056 | 28116 | density=0.12 |
| sqrt_rls_potter | exact | 1.3e-15 | 2.3e-15 | nan | 0.083 | 134144 |  |
| woodbury_PB_block_nosym | exact | 4.8e-11 | 8.6e-11 | nan | 0.018 | 134144 | sym_err_rel=6.8e-12, min_eig_P=0.0006 |
| woodbury_PB_block_sym | exact | 4.6e-13 | 1.3e-12 | nan | 0.022 | 134144 | sym_err_rel=0, min_eig_P=0.0006 |
| woodbury_innov_block_nosym | exact | 1.1e-11 | 2.4e-11 | nan | 0.011 | 134144 | sym_err_rel=6.8e-12, min_eig_P=0.0006 |
| woodbury_innov_block_sym | exact | 6.3e-14 | 1.9e-13 | nan | 0.015 | 134144 | sym_err_rel=0, min_eig_P=0.0006 |
| woodbury_innov_sm_nosym | exact | 1.2e-13 | 1.5e-13 | nan | 0.214 | 134144 | sym_err_rel=3.2e-14, min_eig_P=0.0006 |
| woodbury_innov_sm_sym | exact | 4.2e-14 | 8.8e-14 | nan | 0.238 | 134144 | sym_err_rel=0, min_eig_P=0.0006 |
| pcg | exact-to-tol | 3.3e-10 | 4.8e-10 | nan | 0.016 | 137216 | true_rel_residual=3.9e-11, W_err_bound_fro=5e-07, iterations=3.1e+02 |

## sparse-wta|lam0.01  (d = 512, n = 1440, max cond(A) = 1.10e+05)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 1.7e+00 | 1.5e+00 | nan | 0.114 | 47104 | omitted_rel_fro=0.85 |
| frequent_directions | approximate | 8.2e-01 | 6.2e-01 | nan | 0.309 | 1060864 | delta=59 |
| nystrom | approximate | 1.8e+03 | 1.9e+03 | nan | 0.114 | 536576 | S_rel_err_fro=0.27 |
| truncated_eig | approximate | 9.3e+02 | 6.9e+02 | nan | 0.152 | 537600 | discarded_spectral_fraction=0.19 |
| cholesky | exact | 1.2e-14 | 1.1e-14 | nan | 0.107 | 2109440 |  |
| incremental_qr | exact | 3.5e-15 | 2.7e-15 | nan | 2.227 | 1062912 |  |
| sparse_direct | exact | 6.2e-15 | 4.8e-15 | nan | 0.104 | 1007784 | density=0.32 |
| sqrt_rls_potter | exact | 6.4e-15 | 5.7e-15 | nan | 1.771 | 2109440 |  |
| woodbury_PB_block_nosym | exact | 1.2e-11 | 9.0e-12 | nan | 0.162 | 2109440 | sym_err_rel=1.1e-13, min_eig_P=0.00091 |
| woodbury_PB_block_sym | exact | 5.9e-13 | 5.7e-13 | nan | 0.347 | 2109440 | sym_err_rel=0, min_eig_P=0.00091 |
| woodbury_innov_block_nosym | exact | 1.0e-12 | 9.2e-13 | nan | 0.250 | 2109440 | sym_err_rel=1.1e-13, min_eig_P=0.00091 |
| woodbury_innov_block_sym | exact | 6.5e-14 | 4.7e-14 | nan | 0.436 | 2109440 | sym_err_rel=0, min_eig_P=0.00091 |
| woodbury_innov_sm_nosym | exact | 1.4e-13 | 1.0e-13 | nan | 2.439 | 2109440 | sym_err_rel=3.4e-15, min_eig_P=0.00091 |
| woodbury_innov_sm_sym | exact | 1.4e-13 | 9.2e-14 | nan | 6.594 | 2109440 | sym_err_rel=0, min_eig_P=0.00091 |
| pcg | exact-to-tol | 7.5e-10 | 5.4e-10 | nan | 0.167 | 2121728 | true_rel_residual=3.8e-11, W_err_bound_fro=4.9e-07, iterations=5.4e+02 |

## synth|d64|kappa100|lam0.01  (d = 64, n = 20000, max cond(A) = 9.93e+01)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 1.1e+00 | 1.2e+00 | nan | 0.015 | 5888 | omitted_rel_fro=0.67 |
| frequent_directions | approximate | 7.7e-01 | 4.5e-01 | nan | 0.417 | 17920 | delta=1e+04 |
| nystrom | approximate | 2.9e+05 | 3.9e+05 | nan | 0.015 | 9728 | S_rel_err_fro=0.59 |
| truncated_eig | approximate | 2.0e+05 | 2.3e+05 | nan | 0.015 | 9856 | discarded_spectral_fraction=0.3 |
| cholesky | exact | 1.2e-14 | 3.4e-15 | nan | 0.014 | 34304 |  |
| incremental_qr | exact | 7.1e-15 | 5.5e-15 | nan | 0.210 | 18176 |  |
| sparse_direct | exact | 1.3e-14 | 3.4e-15 | nan | 0.613 | 50948 | density=1 |
| sqrt_rls_potter | exact | 4.1e-15 | 6.2e-15 | nan | 0.715 | 34304 |  |
| woodbury_PB_block_nosym | exact | 3.3e-10 | 2.2e-10 | nan | 0.075 | 34304 | sym_err_rel=1.9e-10, min_eig_P=5e-05 |
| woodbury_PB_block_sym | exact | 1.2e-14 | 1.0e-14 | nan | 0.086 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_block_nosym | exact | 3.7e-14 | 2.3e-14 | nan | 0.083 | 34304 | sym_err_rel=1.9e-10, min_eig_P=5e-05 |
| woodbury_innov_block_sym | exact | 6.4e-16 | 8.6e-16 | nan | 0.092 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_sm_nosym | exact | 5.2e-15 | 6.2e-15 | nan | 1.089 | 34304 | sym_err_rel=9e-12, min_eig_P=5e-05 |
| woodbury_innov_sm_sym | exact | 4.0e-15 | 5.8e-15 | nan | 1.341 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| pcg | exact-to-tol | 4.4e-10 | 1.6e-10 | nan | 0.019 | 35840 | true_rel_residual=3.9e-11, W_err_bound_fro=0.00034, iterations=2.1e+02 |

## synth|d64|kappa100|lam1  (d = 64, n = 20000, max cond(A) = 9.88e+01)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 1.1e+00 | 1.2e+00 | nan | 0.012 | 5888 | omitted_rel_fro=0.67 |
| frequent_directions | approximate | 7.7e-01 | 4.5e-01 | nan | 0.285 | 17920 | delta=1e+04 |
| nystrom | approximate | 2.9e+03 | 3.9e+03 | nan | 0.012 | 9728 | S_rel_err_fro=0.59 |
| truncated_eig | approximate | 2.0e+03 | 2.3e+03 | nan | 0.012 | 9856 | discarded_spectral_fraction=0.3 |
| cholesky | exact | 1.2e-14 | 3.5e-15 | nan | 0.015 | 34304 |  |
| incremental_qr | exact | 8.0e-15 | 5.7e-15 | nan | 0.178 | 18176 |  |
| sparse_direct | exact | 1.3e-14 | 3.8e-15 | nan | 0.418 | 50948 | density=1 |
| sqrt_rls_potter | exact | 3.8e-15 | 5.6e-15 | nan | 0.676 | 34304 |  |
| woodbury_PB_block_nosym | exact | 9.7e-13 | 9.6e-13 | nan | 0.055 | 34304 | sym_err_rel=2.4e-13, min_eig_P=5e-05 |
| woodbury_PB_block_sym | exact | 9.4e-15 | 7.0e-15 | nan | 0.062 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_block_nosym | exact | 7.4e-16 | 1.1e-15 | nan | 0.075 | 34304 | sym_err_rel=2.4e-13, min_eig_P=5e-05 |
| woodbury_innov_block_sym | exact | 7.0e-16 | 1.2e-15 | nan | 0.084 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_sm_nosym | exact | 3.8e-15 | 6.1e-15 | nan | 0.813 | 34304 | sym_err_rel=7.9e-14, min_eig_P=5e-05 |
| woodbury_innov_sm_sym | exact | 3.7e-15 | 5.9e-15 | nan | 1.118 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| pcg | exact-to-tol | 4.1e-10 | 1.5e-10 | nan | 0.014 | 35840 | true_rel_residual=4.1e-11, W_err_bound_fro=3.2e-06, iterations=2.1e+02 |

## synth|d64|kappa1e+06|lam0.01  (d = 64, n = 20000, max cond(A) = 6.58e+05)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 2.5e+00 | 2.7e+00 | nan | 0.015 | 5888 | omitted_rel_fro=0.8 |
| frequent_directions | approximate | 8.6e-01 | 1.7e-01 | nan | 0.375 | 17920 | delta=9.6e+02 |
| nystrom | approximate | 4.0e+04 | 5.6e+04 | nan | 0.016 | 9728 | S_rel_err_fro=0.17 |
| truncated_eig | approximate | 1.2e+04 | 7.9e+03 | nan | 0.015 | 9856 | discarded_spectral_fraction=0.03 |
| cholesky | exact | 3.2e-11 | 2.0e-13 | nan | 0.011 | 34304 |  |
| incremental_qr | exact | 8.1e-14 | 5.3e-15 | nan | 0.172 | 18176 |  |
| sparse_direct | exact | 3.3e-11 | 2.0e-13 | nan | 0.620 | 50948 | density=1 |
| sqrt_rls_potter | exact | 7.7e-14 | 6.8e-15 | nan | 0.540 | 34304 |  |
| woodbury_PB_block_nosym | exact | 1.0e-09 | 3.1e-10 | nan | 0.080 | 34304 | sym_err_rel=4.6e-13, min_eig_P=5e-05 |
| woodbury_PB_block_sym | exact | 4.9e-11 | 3.7e-11 | nan | 0.089 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_block_nosym | exact | 1.4e-13 | 4.9e-14 | nan | 0.059 | 34304 | sym_err_rel=4.6e-13, min_eig_P=5e-05 |
| woodbury_innov_block_sym | exact | 7.6e-14 | 2.3e-15 | nan | 0.066 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_sm_nosym | exact | 8.9e-14 | 7.2e-15 | nan | 1.166 | 34304 | sym_err_rel=1.8e-15, min_eig_P=5e-05 |
| woodbury_innov_sm_sym | exact | 8.7e-14 | 9.8e-15 | nan | 1.380 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| pcg | exact-to-tol | 2.4e-06 | 1.4e-08 | nan | 0.041 | 35840 | true_rel_residual=4.6e-11, W_err_bound_fro=0.00023, iterations=1.4e+03 |

## synth|d64|kappa1e+06|lam1  (d = 64, n = 20000, max cond(A) = 1.95e+04)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 3.0e+00 | 2.7e+00 | nan | 0.011 | 5888 | omitted_rel_fro=0.8 |
| frequent_directions | approximate | 7.7e-01 | 1.7e-01 | nan | 0.350 | 17920 | delta=9.6e+02 |
| nystrom | approximate | 4.9e+02 | 5.6e+02 | nan | 0.013 | 9728 | S_rel_err_fro=0.17 |
| truncated_eig | approximate | 1.5e+02 | 7.9e+01 | nan | 0.012 | 9856 | discarded_spectral_fraction=0.03 |
| cholesky | exact | 1.9e-12 | 2.9e-14 | nan | 0.015 | 34304 |  |
| incremental_qr | exact | 2.5e-14 | 5.8e-15 | nan | 0.225 | 18176 |  |
| sparse_direct | exact | 1.9e-12 | 2.9e-14 | nan | 0.413 | 50948 | density=1 |
| sqrt_rls_potter | exact | 7.4e-15 | 5.4e-15 | nan | 0.852 | 34304 |  |
| woodbury_PB_block_nosym | exact | 1.9e-12 | 1.2e-12 | nan | 0.068 | 34304 | sym_err_rel=4.8e-16, min_eig_P=5e-05 |
| woodbury_PB_block_sym | exact | 1.8e-12 | 1.3e-12 | nan | 0.085 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_block_nosym | exact | 5.1e-15 | 8.4e-16 | nan | 0.086 | 34304 | sym_err_rel=4.8e-16, min_eig_P=5e-05 |
| woodbury_innov_block_sym | exact | 5.1e-15 | 1.0e-15 | nan | 0.096 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_sm_nosym | exact | 7.2e-15 | 5.8e-15 | nan | 1.401 | 34304 | sym_err_rel=2.6e-16, min_eig_P=5e-05 |
| woodbury_innov_sm_sym | exact | 7.0e-15 | 4.8e-15 | nan | 1.674 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| pcg | exact-to-tol | 7.9e-08 | 1.4e-09 | nan | 0.020 | 35840 | true_rel_residual=4.3e-11, W_err_bound_fro=2.1e-06, iterations=6.2e+02 |

## synth|d64|kappa1e+10|lam0.01  (d = 64, n = 20000, max cond(A) = 1.99e+06)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 4.9e+00 | 3.0e+00 | nan | 0.017 | 5888 | omitted_rel_fro=0.82 |
| frequent_directions | approximate | 7.7e-01 | 4.9e-02 | nan | 0.325 | 17920 | delta=96 |
| nystrom | approximate | 6.7e+03 | 4.7e+03 | nan | 0.017 | 9728 | S_rel_err_fro=0.029 |
| truncated_eig | approximate | 1.3e+03 | 2.8e+02 | nan | 0.019 | 9856 | discarded_spectral_fraction=0.0029 |
| cholesky | exact | 2.0e-10 | 2.0e-13 | nan | 0.018 | 34304 |  |
| incremental_qr | exact | 5.2e-13 | 5.9e-15 | nan | 0.278 | 18176 |  |
| sparse_direct | exact | 2.1e-10 | 2.0e-13 | nan | 0.645 | 50948 | density=1 |
| sqrt_rls_potter | exact | 5.3e-13 | 5.7e-15 | nan | 0.803 | 34304 |  |
| woodbury_PB_block_nosym | exact | 6.4e-10 | 3.4e-10 | nan | 0.084 | 34304 | sym_err_rel=2e-14, min_eig_P=5e-05 |
| woodbury_PB_block_sym | exact | 3.8e-10 | 2.0e-10 | nan | 0.091 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_block_nosym | exact | 5.4e-13 | 1.6e-14 | nan | 0.092 | 34304 | sym_err_rel=2e-14, min_eig_P=5e-05 |
| woodbury_innov_block_sym | exact | 5.2e-13 | 5.2e-15 | nan | 0.098 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_sm_nosym | exact | 5.3e-13 | 6.1e-14 | nan | 1.062 | 34304 | sym_err_rel=2.1e-16, min_eig_P=5e-05 |
| woodbury_innov_sm_sym | exact | 6.0e-13 | 8.9e-14 | nan | 1.172 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| pcg | exact-to-tol | 9.2e-06 | 9.7e-09 | nan | 0.045 | 35840 | true_rel_residual=4.2e-11, W_err_bound_fro=0.00017, iterations=1.3e+03 |

## synth|d64|kappa1e+10|lam1  (d = 64, n = 20000, max cond(A) = 1.99e+04)

| solver | label | relW (max) | probe err (max) | low-E R2 | time s (mean) | state bytes | diagnostics / failures |
|---|---|---|---|---|---|---|---|
| block_diagonal | approximate | 5.6e+00 | 3.0e+00 | nan | 0.014 | 5888 | omitted_rel_fro=0.82 |
| frequent_directions | approximate | 5.4e-01 | 4.3e-02 | nan | 0.350 | 17920 | delta=96 |
| nystrom | approximate | 8.6e+01 | 4.7e+01 | nan | 0.015 | 9728 | S_rel_err_fro=0.029 |
| truncated_eig | approximate | 1.7e+01 | 2.7e+00 | nan | 0.015 | 9856 | discarded_spectral_fraction=0.0029 |
| cholesky | exact | 2.8e-12 | 1.7e-14 | nan | 0.018 | 34304 |  |
| incremental_qr | exact | 3.9e-14 | 5.6e-15 | nan | 0.266 | 18176 |  |
| sparse_direct | exact | 2.7e-12 | 1.7e-14 | nan | 0.657 | 50948 | density=1 |
| sqrt_rls_potter | exact | 1.1e-14 | 4.1e-15 | nan | 0.921 | 34304 |  |
| woodbury_PB_block_nosym | exact | 3.6e-12 | 1.5e-12 | nan | 0.096 | 34304 | sym_err_rel=2.2e-16, min_eig_P=5e-05 |
| woodbury_PB_block_sym | exact | 3.6e-12 | 1.5e-12 | nan | 0.089 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_block_nosym | exact | 7.8e-15 | 1.0e-15 | nan | 0.107 | 34304 | sym_err_rel=2.2e-16, min_eig_P=5e-05 |
| woodbury_innov_block_sym | exact | 7.8e-15 | 7.7e-16 | nan | 0.118 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| woodbury_innov_sm_nosym | exact | 9.5e-15 | 3.5e-15 | nan | 1.071 | 34304 | sym_err_rel=1.2e-16, min_eig_P=5e-05 |
| woodbury_innov_sm_sym | exact | 9.5e-15 | 3.6e-15 | nan | 1.573 | 34304 | sym_err_rel=0, min_eig_P=5e-05 |
| pcg | exact-to-tol | 1.6e-07 | 1.2e-09 | nan | 0.023 | 35840 | true_rel_residual=3.9e-11, W_err_bound_fro=1.5e-06, iterations=4.6e+02 |

