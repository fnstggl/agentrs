| mode | learner | seeds | final modules (total) | modules per variable (mean over seeds) | purity | current-ctx NMSE (last 10 seg) | past-ctx NMSE median | unseen-combo NMSE median |
|---|---|---|---|---|---|---|---|---|
| drift | FML | 3 | 28.3 ± 0.5 | [4.7, 4.7, 4.3, 3.7, 5.0, 6.0] | n/a | 0.107 ± 0.018 | n/a | n/a |
| drift | TML | 3 | 48.0 ± 0.8 | [48.0] | n/a | 0.159 ± 0.073 | n/a | n/a |
| drift | JointRidge | 3 | 6.0 ± 0.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | n/a | 0.377 ± 0.040 | n/a | n/a |

drift: FML var-2 (drifting) modules at segments 10/20/30/40/50: [[2, 3, 3, 4, 4], [5, 5, 5, 5, 5], [2, 3, 4, 4, 4]]

| coarse | FML | 3 | 50.3 ± 11.9 | [4.3, 5.0, 9.0, 6.3, 9.3, 16.3] | 0.945 ± 0.030 | 0.182 ± 0.066 | 0.064 ± 0.018 | 0.176 ± 0.134 |
| coarse | TML | 3 | 81.7 ± 16.9 | [81.7] | 0.956 ± 0.020 | 0.253 ± 0.105 | 0.132 ± 0.031 | 0.898 ± 0.167 |
| coarse | JointRidge | 3 | 6.0 ± 0.0 | [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | 0.474 ± 0.012 | 0.518 ± 0.133 | 0.344 ± 0.019 | 0.444 ± 0.045 |

coarse: 

| hidden | FML | 3 | 36.7 ± 12.1 | [4.7, 4.0, 4.7, 4.3, 19.0] | 0.892 ± 0.045 | 0.116 ± 0.081 | 0.061 ± 0.051 | 0.075 ± 0.047 |
| hidden | TML | 3 | 45.7 ± 0.5 | [45.7] | 0.911 ± 0.027 | 0.221 ± 0.156 | 0.116 ± 0.041 | 0.436 ± 0.029 |
| hidden | JointRidge | 3 | 5.0 ± 0.0 | [1.0, 1.0, 1.0, 1.0, 1.0] | 0.437 ± 0.018 | 0.377 ± 0.065 | 0.273 ± 0.033 | 0.343 ± 0.038 |

hidden: true (v4,v5) combinations visited: [9, 8, 8]; true versions per visible var: [3, 3, 3, 3, 3, 3]


T4 check, rule v2 (well-specified world, 6 variables x 5000 steps, 3 seeds per tau):

| tau_new | spawns under T4 null (window entirely from active mechanism) | T4 bound N*e^-tau (sum over vars) | duplicate spawns after a genuine change | true spawns / true new versions | final modules (sum; true 18) | purity |
|---|---|---|---|---|---|---|
| 3 | 0.0 ± 0.0 | 1493.61 | 0.0 ± 0.0 | 12.0 ± 0.0 / 12 | 18.0 ± 0.0 | 1.000 ± 0.000 |
| 6 | 0.0 ± 0.0 | 74.36 | 0.0 ± 0.0 | 12.0 ± 0.0 / 12 | 18.0 ± 0.0 | 1.000 ± 0.000 |
| 10 | 0.0 ± 0.0 | 1.36 | 0.0 ± 0.0 | 12.0 ± 0.0 / 12 | 18.0 ± 0.0 | 1.000 ± 0.000 |
