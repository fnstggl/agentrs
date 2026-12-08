# E1b — long-horizon drift of a sequentially grown basis (late novelty: new directions until task T)

clr_tasks late_novelty, T=1000, n=64, k=2, 16 samples/task of rank 2, r* in (48, 60); seeds [11, 12, 13]. angle_out = ||(I - E E^T) U||_2 (span forms) or ||E^T K||_2 (null form), E = true r*-dim input subspace: how far the learned span has drifted OUT of the true row space. spurious = rank ever exceeded the joint rank.

| variant | dtype | r* | spurious | missed (final) | angle_out final (median / max) | err_w max | pred_err max | retention max | floats |
|---|---|---|---|---|---|---|---|---|---|
| span-literal | float64 | 48 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 2.5e+00 | 8.4e-15 | 5.2e-14 | 3828 |
| span-safe | float64 | 48 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 2.3e-01 | 1.1e-09 | 4.8e-09 | 3234 |
| null-safe | float64 | 48 | 1.00 | 0.00 | 3.6e-10 / 6.6e-09 | 3.1e-01 | 8.4e-10 | 3.1e-09 | 1088 |
| span-gram | float64 | 48 | 0.00 | 0.00 | 3.5e-12 / 7.2e-12 | 2.2e-06 | 2.1e-06 | 6.8e-06 | 7264 |
| span-literal | float32 | 48 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 2.9e+00 | 7.4e-06 | 7.1e-05 | 3696 |
| span-safe | float32 | 48 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 8.2e-01 | 1.5e-03 | 1.1e-02 | 3300 |
| null-safe | float32 | 48 | 1.00 | 0.00 | 5.1e-04 / 7.1e-03 | 6.3e-01 | 2.4e-03 | 2.1e-02 | 1024 |
| span-gram | float32 | 48 | 0.00 | 0.00 | 4.6e-08 / 9.3e-08 | 5.4e+00 | 4.2e+00 | 1.8e+01 | 7264 |
| span-literal | float64 | 60 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 5.1e+00 | 3.0e+00 | 2.6e+01 | 4224 |
| span-safe | float64 | 60 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 3.1e+00 | 1.2e-10 | 5.6e-10 | 4026 |
| null-safe | float64 | 60 | 1.00 | 0.00 | 1.6e-10 / 2.1e-10 | 6.4e-01 | 3.4e-10 | 1.2e-09 | 320 |
| span-gram | float64 | 60 | 0.00 | 0.00 | 6.9e-13 / 3.7e-12 | 9.5e-09 | 1.0e-08 | 3.6e-08 | 8056 |
| span-literal | float32 | 60 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 1.3e+01 | 6.1e+00 | 5.7e+01 | 4224 |
| span-safe | float32 | 60 | 1.00 | 0.00 | 1.0e+00 / 1.0e+00 | 1.5e+00 | 2.2e-03 | 8.3e-03 | 4026 |
| null-safe | float32 | 60 | 1.00 | 0.00 | 4.3e-03 / 2.1e-02 | 6.5e-01 | 1.4e-02 | 6.0e-02 | 320 |
| span-gram | float32 | 60 | 0.00 | 0.00 | 3.1e-08 / 3.5e-08 | 1.3e-01 | 1.4e-01 | 4.9e-01 | 8056 |

Growth model (span-safe, float64, points before any spurious event): log(angle_out) = -35.3 + 0.141 * sum_s log(1 + kappa_s); corr 0.913, n=30. A slope > 0 means multiplicative (compounding) error growth with the number of accepted directions.

angle_out trajectory, seed 11, float64 (t: span-literal / span-safe / null-safe / span-gram):

- r*=48:; t=25: 6e-16 / 6e-16 / 1e+00 / 7e-16; t=50: 6e-16 / 6e-16 / 1e+00 / 3e-15; t=100: 7e-16 / 7e-16 / 1e+00 / 2e-14; t=200: 3e-15 / 3e-15 / 1e+00 / 6e-13; t=300: 4e-15 / 4e-15 / 1e+00 / 2e-13; t=500: 9e-01 / 9e-01 / 1e+00 / 5e-14; t=700: 1e+00 / 9e-01 / 1e+00 / 3e-13; t=1000: 1e+00 / 1e+00 / 7e-09 / 9e-13
- r*=60:; t=25: 6e-16 / 6e-16 / 1e+00 / 5e-16; t=50: 6e-16 / 6e-16 / 1e+00 / 1e-15; t=100: 7e-16 / 7e-16 / 1e+00 / 3e-15; t=200: 2e-15 / 2e-15 / 1e+00 / 1e-14; t=300: 4e-15 / 4e-15 / 1e+00 / 4e-14; t=500: 5e-01 / 4e-01 / 1e+00 / 1e-12; t=700: 8e-01 / 5e-01 / 1e+00 / 2e-12; t=1000: 1e+00 / 1e+00 / 2e-10 / 3e-13
