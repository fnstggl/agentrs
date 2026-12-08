| mode | learner | seeds | final modules (total) | modules per variable (mean over seeds) | purity | current-ctx NMSE (last 10 seg) | past-ctx NMSE median | unseen-combo NMSE median |
|---|---|---|---|---|---|---|---|---|
| drift | FML | 3 | 22.7 ± 0.5 | [3.0, 3.3, 3.3, 3.0, 4.3, 5.7] | n/a | 0.082 ± 0.039 | n/a | n/a |
| drift | TML | 3 | 39.3 ± 0.9 | [39.3] | n/a | 0.171 ± 0.091 | n/a | n/a |
| drift | JointRidge | 3 | 6.0 ± 0.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | n/a | 0.377 ± 0.040 | n/a | n/a |

drift: FML var-2 (drifting) modules at segments 10/20/30/40/50: [[2, 3, 3, 4, 3], [3, 3, 3, 3, 3], [2, 3, 4, 4, 4]]

| coarse | FML | 3 | 31.0 ± 2.9 | [3.3, 3.7, 5.0, 5.7, 5.7, 7.7] | 0.939 ± 0.026 | 0.129 ± 0.080 | 0.066 ± 0.021 | 0.266 ± 0.268 |
| coarse | TML | 3 | 67.0 ± 16.3 | [67.0] | 0.938 ± 0.025 | 0.234 ± 0.082 | 0.133 ± 0.032 | 0.824 ± 0.230 |
| coarse | JointRidge | 3 | 6.0 ± 0.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | 0.474 ± 0.012 | 0.518 ± 0.133 | 0.344 ± 0.019 | 0.444 ± 0.045 |

coarse: 

| hidden | FML | 3 | 23.3 ± 5.8 | [3.3, 3.0, 3.0, 3.3, 10.7] | 0.872 ± 0.051 | 0.175 ± 0.122 | 0.056 ± 0.041 | 0.066 ± 0.045 |
| hidden | TML | 3 | 32.3 ± 6.2 | [32.3] | 0.887 ± 0.024 | 0.187 ± 0.107 | 0.120 ± 0.050 | 0.466 ± 0.008 |
| hidden | JointRidge | 3 | 5.0 ± 0.0 | [1.0, 1.0, 1.0, 1.0, 1.0] | 0.437 ± 0.018 | 0.377 ± 0.065 | 0.273 ± 0.033 | 0.343 ± 0.038 |

hidden: true (v4,v5) combinations visited: [9, 8, 8]; true versions per visible var: [3, 3, 3, 3, 3, 3]


T4 check, rule v2 (well-specified world, 6 variables x 5000 steps, 3 seeds per tau):

| tau_new | spawns under T4 null (window entirely from active mechanism) | T4 bound N*e^-tau (sum over vars) | duplicate spawns after a genuine change | true spawns / true new versions | final modules (sum; true 18) | purity |
|---|---|---|---|---|---|---|
| 3 | 0.0 ± 0.0 | 1493.61 | 0.0 ± 0.0 | 12.0 ± 0.0 / 12 | 18.0 ± 0.0 | 1.000 ± 0.000 |
| 6 | 0.0 ± 0.0 | 74.36 | 0.0 ± 0.0 | 12.0 ± 0.0 / 12 | 18.0 ± 0.0 | 1.000 ± 0.000 |
| 10 | 0.0 ± 0.0 | 1.36 | 0.0 ± 0.0 | 12.0 ± 0.0 / 12 | 18.0 ± 0.0 | 1.000 ± 0.000 |
