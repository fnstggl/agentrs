Seeds: [0, 1, 2]; segments: 100; seglen: 100; final checkpoint: 100

True mechanism versions visited (sum_j M_j): [18, 18, 18]; distinct joint contexts visited: [90, 91, 92]

| method | modules | stored floats (M) | current-ctx NMSE (last 10 seg) | past-ctx NMSE median | past mean | past worst | unseen-combo NMSE median | unseen mean | id-acc past | id-acc unseen | purity | learn wall-clock s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FML | 23.3 ± 3.9 | 0.85 ± 0.21 | 0.057 ± 0.040 | 0.025 ± 0.006 | 0.037 ± 0.016 | 0.276 ± 0.132 | 0.028 ± 0.008 | 0.060 ± 0.048 | 0.96 ± 0.02 | 0.97 ± 0.02 | 0.944 ± 0.032 | 340 ± 62 |
| TML | 83.3 ± 8.7 | 2.78 ± 0.29 | 0.131 ± 0.071 | 0.080 ± 0.021 | 0.128 ± 0.047 | 0.798 ± 0.303 | 0.297 ± 0.038 | 0.403 ± 0.052 | 0.92 ± 0.04 | 0.70 ± 0.04 | 0.915 ± 0.028 | 265 ± 22 |
| JointRidge | 6.0 ± 0.0 | 0.18 ± 0.00 | 0.329 ± 0.056 | 0.285 ± 0.033 | 0.316 ± 0.016 | 0.723 ± 0.202 | 0.295 ± 0.040 | 0.334 ± 0.017 | n/a | n/a | 0.444 ± 0.024 | 53 ± 1 |
| ForgetRidge | 6.0 ± 0.0 | 0.18 ± 0.00 | 0.114 ± 0.020 | 0.377 ± 0.025 | 0.455 ± 0.021 | 2.053 ± 0.867 | 0.429 ± 0.035 | 0.486 ± 0.057 | n/a | n/a | 0.444 ± 0.024 | 65 ± 1 |
| MLP+replay | 1.0 ± 0.0 | 0.09 ± 0.00 | 0.171 ± 0.018 | 0.188 ± 0.027 | 0.204 ± 0.016 | 0.548 ± 0.177 | 0.191 ± 0.023 | 0.227 ± 0.015 | n/a | n/a | n/a | 90 ± 2 |

Retention of contexts first visited in segments 1-10 (mean NMSE over those contexts, mean over seeds):

| method | ckpt 10 | ckpt 25 | ckpt 50 | ckpt 75 | ckpt 100 | max per-context degradation (NMSE at final - best earlier) | median per-context degradation |
|---|---|---|---|---|---|---|---|
| FML | 0.044 | 0.025 | 0.028 | 0.063 | 0.023 | 0.035 ± 0.040 | -0.000 ± 0.000 |
| TML | 0.090 | 0.094 | 0.093 | 0.083 | 0.088 | 0.467 ± 0.156 | 0.000 ± 0.000 |
| JointRidge | 0.210 | 0.241 | 0.269 | 0.266 | 0.280 | 0.156 ± 0.011 | 0.024 ± 0.014 |
| ForgetRidge | 0.276 | 0.463 | 0.400 | 0.480 | 0.427 | 1.737 ± 1.034 | 0.097 ± 0.037 |
| MLP+replay | 0.151 | 0.164 | 0.179 | 0.176 | 0.189 | 0.135 ± 0.012 | 0.024 ± 0.009 |

Planning on unseen (mechanism combination, objective) pairs. Score A = ratio of sums per seed, sum(R-R_random)/sum(R_oracle-R_random) over that seed's tasks (mean ± std over seeds); score B = median over all pooled tasks of the per-task normalised score (robust to tasks where oracle ~ random):

| checkpoint | n tasks | FML A / B | TML A / B | JointRidge A / B | ForgetRidge A / B | MLP+replay A / B | FQI-per-task(3000 labelled) A / B |
|---|---|---|---|---|---|---|---|
| 25 | 18 | 0.73 ± 0.20 / 0.79 | -0.02 ± 0.12 / 0.00 | 0.07 ± 0.19 / -0.06 | 0.17 ± 0.33 / 0.19 | 0.26 ± 0.03 / 0.13 | 0.65 ± 0.03 / 0.65 |
| 100 | 18 | 0.93 ± 0.05 / 0.98 | 0.36 ± 0.34 / 0.22 | 0.22 ± 0.19 / 0.05 | 0.13 ± 0.17 / 0.05 | 0.45 ± 0.12 / 0.13 | 0.62 ± 0.22 / 0.83 |

(raw mean returns over all tasks: oracle -17.60, random -47.12; FML -21.83, TML -41.77, JointRidge -43.23, ForgetRidge -42.30, MLP+replay -36.41, FQI-per-task(3000 labelled) -28.26)

