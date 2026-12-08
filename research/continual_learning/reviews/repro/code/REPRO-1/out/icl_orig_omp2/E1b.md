# E1b — long-horizon drift of a sequentially grown basis (late novelty: new directions until task T)

clr_tasks late_novelty, T=1000, n=64, k=2, 16 samples/task of rank 2, r* in (48, 60); seeds [0, 1, 2]. angle_out = ||(I - E E^T) U||_2 (span forms) or ||E^T K||_2 (null form), E = true r*-dim input subspace: how far the learned span has drifted OUT of the true row space. spurious = rank ever exceeded the joint rank.

| variant | dtype | r* | spurious | missed (final) | angle_out final (median / max) | err_w max | pred_err max | retention max | floats |
|---|---|---|---|---|---|---|---|---|---|
| span-literal | float64 | 48 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 1.5e+00 | 7.2e-15 | 4.9e-14 | 3762 |
| span-safe | float64 | 48 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 3.5e-01 | 1.0e-11 | 2.2e-11 | 3234 |
| null-safe | float64 | 48 | 1.00 | 0.00 | 6.3e-12 / 6.2e-11 | 2.2e-01 | 1.4e-11 | 4.1e-11 | 1088 |
| span-gram | float64 | 48 | 0.00 | 0.00 | 8.2e-13 / 6.6e-12 | 9.9e-09 | 9.2e-09 | 6.8e-08 | 7264 |
| span-literal | float32 | 48 | 1.00 | 0.00 | 1.0e+00 / 1.3e+00 | 1.4e+01 | 8.1e+00 | 4.8e+01 | 4224 |
| span-safe | float32 | 48 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 6.6e-01 | 1.1e-04 | 4.5e-04 | 3234 |
| null-safe | float32 | 48 | 1.00 | 0.00 | 4.7e-04 / 5.3e-04 | 6.2e-01 | 1.9e-04 | 7.3e-04 | 1088 |
| span-gram | float32 | 48 | 0.00 | 0.00 | 3.8e-08 / 3.9e-08 | 3.7e-02 | 4.0e-02 | 1.2e-01 | 7264 |
| span-literal | float64 | 60 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 2.5e+01 | 2.2e+01 | 6.8e+01 | 4224 |
| span-safe | float64 | 60 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 1.6e+00 | 1.7e-10 | 1.6e-09 | 4026 |
| null-safe | float64 | 60 | 1.00 | 0.00 | 2.1e-10 / 1.3e-09 | 5.4e-01 | 9.0e-10 | 8.9e-09 | 320 |
| span-gram | float64 | 60 | 0.00 | 0.00 | 9.1e-13 / 3.3e-12 | 2.8e-07 | 1.6e-07 | 1.7e-06 | 8056 |
| span-literal | float32 | 60 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 2.4e+01 | 1.8e+01 | 5.9e+01 | 4224 |
| span-safe | float32 | 60 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 2.3e+00 | 1.8e-02 | 5.0e-02 | 4092 |
| null-safe | float32 | 60 | 1.00 | 0.00 | 1.5e-03 / 3.7e-03 | 1.5e+00 | 1.8e-03 | 8.6e-03 | 256 |
| span-gram | float32 | 60 | 0.00 | 0.00 | 3.0e-08 / 3.7e-08 | 8.4e-01 | 4.8e-01 | 4.9e+00 | 8056 |

Growth model (span-safe, float64, points before any spurious event): log(angle_out) = -35.0 + 0.102 * sum_s log(1 + kappa_s); corr 0.849, n=33. A slope > 0 means multiplicative (compounding) error growth with the number of accepted directions.

angle_out trajectory, seed 0, float64 (t: span-literal / span-safe / null-safe / span-gram):

- r*=48:; t=25: 4e-16 / 4e-16 / 1e+00 / 4e-16; t=50: 4e-16 / 4e-16 / 1e+00 / 3e-15; t=100: 7e-16 / 7e-16 / 1e+00 / 3e-14; t=200: 7e-16 / 7e-16 / 1e+00 / 2e-14; t=300: 2e-15 / 2e-15 / 1e+00 / 7e-14; t=500: 4e-01 / 1e-14 / 1e+00 / 6e-14; t=700: 8e-01 / 8e-01 / 1e+00 / 1e-09; t=1000: 1e+00 / 1e+00 / 5e-12 / 8e-13
- r*=60:; t=25: 6e-16 / 6e-16 / 1e+00 / 6e-16; t=50: 7e-16 / 7e-16 / 1e+00 / 1e-15; t=100: 7e-16 / 7e-16 / 1e+00 / 2e-15; t=200: 9e-16 / 9e-16 / 1e+00 / 3e-14; t=300: 2e-15 / 2e-15 / 1e+00 / 1e-12; t=500: 4e-01 / 5e-14 / 1e+00 / 2e-14; t=700: 8e-01 / 3e-01 / 1e+00 / 2e-12; t=1000: 1e+00 / 1e+00 / 1e-09 / 8e-13
