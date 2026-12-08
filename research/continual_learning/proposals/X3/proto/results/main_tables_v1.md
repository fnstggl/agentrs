Seeds: [0, 1, 2]; segments: 100; seglen: 100; final checkpoint: 100

True mechanism versions visited (sum_j M_j): [18, 18, 18]; distinct joint contexts visited: [90, 91, 92]

| method | modules | stored floats (M) | current-ctx NMSE (last 10 seg) | past-ctx NMSE median | past mean | past worst | unseen-combo NMSE median | unseen mean | id-acc past | id-acc unseen | purity | learn wall-clock s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FML | 35.0 ± 1.4 | 3.16 ± 0.41 | 0.080 ± 0.075 | 0.025 ± 0.006 | 0.034 ± 0.014 | 0.173 ± 0.102 | 0.029 ± 0.009 | 0.052 ± 0.033 | 0.96 ± 0.02 | 0.95 ± 0.02 | 0.940 ± 0.033 | 261 ± 14 |
| TML | 102.3 ± 12.7 | 3.42 ± 0.42 | 0.118 ± 0.045 | 0.087 ± 0.022 | 0.126 ± 0.048 | 0.820 ± 0.656 | 0.304 ± 0.091 | 0.387 ± 0.074 | 0.93 ± 0.02 | 0.71 ± 0.03 | 0.934 ± 0.024 | 244 ± 14 |
| JointRidge | 6.0 ± 0.0 | 0.18 ± 0.00 | 0.329 ± 0.056 | 0.285 ± 0.033 | 0.316 ± 0.016 | 0.723 ± 0.202 | 0.295 ± 0.040 | 0.334 ± 0.017 | n/a | n/a | 0.444 ± 0.024 | 56 ± 1 |
| ForgetRidge | 6.0 ± 0.0 | 0.18 ± 0.00 | 0.114 ± 0.020 | 0.377 ± 0.025 | 0.455 ± 0.021 | 2.053 ± 0.867 | 0.429 ± 0.035 | 0.486 ± 0.057 | n/a | n/a | 0.444 ± 0.024 | 67 ± 0 |
| MLP+replay | 1.0 ± 0.0 | 0.09 ± 0.00 | 0.171 ± 0.018 | 0.188 ± 0.027 | 0.204 ± 0.016 | 0.548 ± 0.177 | 0.191 ± 0.023 | 0.227 ± 0.015 | n/a | n/a | n/a | 94 ± 3 |

Retention of contexts first visited in segments 1-10 (mean NMSE over those contexts, mean over seeds):

| method | ckpt 10 | ckpt 25 | ckpt 50 | ckpt 75 | ckpt 100 | max per-context degradation (NMSE at final - best earlier) | median per-context degradation |
|---|---|---|---|---|---|---|---|
| FML | 0.055 | 0.025 | 0.040 | 0.023 | 0.031 | 0.084 ± 0.105 | 0.000 ± 0.000 |
| TML | 0.087 | 0.085 | 0.086 | 0.083 | 0.079 | 0.582 ± 0.558 | 0.000 ± 0.000 |
| JointRidge | 0.210 | 0.241 | 0.269 | 0.266 | 0.280 | 0.156 ± 0.011 | 0.024 ± 0.014 |
| ForgetRidge | 0.276 | 0.463 | 0.400 | 0.480 | 0.427 | 1.737 ± 1.034 | 0.097 ± 0.037 |
| MLP+replay | 0.151 | 0.164 | 0.179 | 0.176 | 0.189 | 0.135 ± 0.012 | 0.024 ± 0.009 |

Planning on unseen (mechanism combination, objective) pairs. Score A = ratio of sums per seed, sum(R-R_random)/sum(R_oracle-R_random) over that seed's tasks (mean ± std over seeds); score B = median over all pooled tasks of the per-task normalised score (robust to tasks where oracle ~ random):

| checkpoint | n tasks | FML A / B | TML A / B | JointRidge A / B | ForgetRidge A / B | MLP+replay A / B | FQI-per-task(3000 labelled) A / B |
|---|---|---|---|---|---|---|---|
| 25 | 18 | 0.78 ± 0.07 / 0.86 | 0.13 ± 0.20 / 0.09 | 0.07 ± 0.19 / -0.06 | 0.17 ± 0.33 / 0.19 | 0.26 ± 0.03 / 0.13 | 0.65 ± 0.03 / 0.65 |
| 100 | 18 | 0.82 ± 0.20 / 0.98 | 0.32 ± 0.06 / 0.07 | 0.22 ± 0.19 / 0.05 | 0.13 ± 0.17 / 0.05 | 0.45 ± 0.12 / 0.13 | 0.62 ± 0.22 / 0.83 |

(raw mean returns over all tasks: oracle -17.60, random -47.12; FML -23.17, TML -40.76, JointRidge -43.23, ForgetRidge -42.30, MLP+replay -36.41, FQI-per-task(3000 labelled) -28.26)

