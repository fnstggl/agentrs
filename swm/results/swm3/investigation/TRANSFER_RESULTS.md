# Transfer between domains (workstream 8)

Written by `experiments/swm3/handoff/results.py`. Design, arms and expectations: `PREREG_TRANSFER.md`.

## Verdicts

| Claim | Result | Difference |
|---|---|---|
| practice in other domains helps before short practice on tables | SUPPORTED | +0.126 [+0.093, +0.159] |
| it is worth as much as equally long practice on tables | INCONCLUSIVE | +0.003 [-0.007, +0.014] |
| mixed practice is worth as much as practice on tables alone | UNSUPPORTED | +0.077 [+0.045, +0.109] |
| the lessons must be true | SUPPORTED | +0.050 [+0.015, +0.085] |
| the trained judge beats the best rule without practice | UNSUPPORTED | +0.002 [-0.007, +0.012] |

## A judge of computations, practised in one domain, used on held-out real tables

*6 registered training seeds, mean and 95% interval over them.*

Mean log loss against doing nothing; lower is better.

| Arm | 32 rows | 64 rows | 128 rows | mean |
|---|---|---|---|---|
| conventional | -0.035 [-0.056, -0.014] | -0.096 [-0.124, -0.069] | -0.086 [-0.116, -0.056] | -0.072 [-0.085, -0.060] |
| privileged | -0.327 [-0.375, -0.279] | -0.344 [-0.378, -0.311] | -0.313 [-0.349, -0.276] | -0.328 [-0.351, -0.305] |
| scrambled | -0.046 [-0.072, -0.021] | -0.112 [-0.137, -0.087] | -0.129 [-0.165, -0.093] | -0.096 [-0.109, -0.083] |
| none 0 | 0.419 [0.388, 0.450] | 0.098 [0.050, 0.146] | -0.061 [-0.100, -0.023] | 0.152 [0.132, 0.172] |
| none 150 | 0.341 [0.320, 0.363] | 0.010 [-0.033, 0.053] | -0.119 [-0.152, -0.086] | 0.077 [0.063, 0.091] |
| none 1500 | -0.055 [-0.079, -0.032] | -0.109 [-0.142, -0.076] | -0.135 [-0.172, -0.097] | -0.100 [-0.115, -0.084] |
| mixed | 0.079 [0.020, 0.138] | -0.042 [-0.077, -0.008] | -0.105 [-0.165, -0.046] | -0.023 [-0.054, 0.008] |
| tables 0 | -0.053 [-0.079, -0.027] | -0.112 [-0.146, -0.078] | -0.144 [-0.177, -0.111] | -0.103 [-0.117, -0.089] |
| tables 150 | -0.050 [-0.076, -0.024] | -0.104 [-0.138, -0.070] | -0.144 [-0.182, -0.106] | -0.099 [-0.111, -0.088] |
| tables 1500 | -0.051 [-0.080, -0.022] | -0.107 [-0.140, -0.074] | -0.137 [-0.169, -0.104] | -0.098 [-0.113, -0.084] |
| invented 0 | 0.178 [0.123, 0.232] | 0.021 [-0.014, 0.056] | -0.079 [-0.112, -0.046] | 0.040 [0.023, 0.056] |
| invented 150 | -0.016 [-0.037, 0.005] | -0.071 [-0.121, -0.021] | -0.090 [-0.141, -0.038] | -0.059 [-0.089, -0.028] |
| invented 1500 | -0.040 [-0.061, -0.018] | -0.106 [-0.127, -0.085] | -0.127 [-0.156, -0.097] | -0.091 [-0.103, -0.079] |
| physics 0 | 0.187 [0.111, 0.262] | -0.015 [-0.042, 0.011] | -0.103 [-0.134, -0.071] | 0.023 [-0.004, 0.049] |
| physics 150 | -0.021 [-0.069, 0.028] | -0.053 [-0.085, -0.022] | -0.079 [-0.107, -0.051] | -0.051 [-0.075, -0.027] |
| physics 1500 | -0.053 [-0.076, -0.029] | -0.119 [-0.159, -0.080] | -0.145 [-0.178, -0.112] | -0.106 [-0.124, -0.087] |
| others 0 | 0.226 [0.173, 0.279] | 0.027 [-0.019, 0.074] | -0.083 [-0.115, -0.051] | 0.057 [0.025, 0.088] |
| others 150 | -0.029 [-0.047, -0.011] | -0.050 [-0.111, 0.011] | -0.067 [-0.121, -0.013] | -0.048 [-0.085, -0.012] |
| others 1500 | -0.047 [-0.073, -0.021] | -0.106 [-0.141, -0.070] | -0.132 [-0.159, -0.105] | -0.095 [-0.111, -0.079] |
| shuffled 0 | 0.019 [0.006, 0.031] | 0.007 [0.000, 0.013] | -0.002 [-0.009, 0.006] | 0.008 [0.006, 0.010] |
| misled 0 | -0.009 [-0.027, 0.008] | -0.024 [-0.052, 0.004] | -0.013 [-0.044, 0.018] | -0.016 [-0.036, 0.005] |
| misled 150 | 0.001 [-0.002, 0.005] | 0.000 [-0.004, 0.004] | 0.003 [-0.001, 0.006] | 0.001 [-0.002, 0.004] |
| rank invented, stop tables | 0.064 [-0.057, 0.185] | -0.095 [-0.130, -0.061] | -0.130 [-0.162, -0.099] | -0.054 [-0.104, -0.003] |
| rank tables, stop invented | -0.046 [-0.070, -0.021] | -0.110 [-0.146, -0.074] | -0.132 [-0.168, -0.096] | -0.096 [-0.112, -0.079] |
| rank physics, stop tables | 0.023 [-0.074, 0.120] | -0.103 [-0.133, -0.073] | -0.143 [-0.179, -0.106] | -0.074 [-0.114, -0.035] |
| rank tables, stop physics | -0.043 [-0.067, -0.019] | -0.108 [-0.145, -0.072] | -0.133 [-0.171, -0.096] | -0.095 [-0.111, -0.079] |
| rank others, stop tables | 0.072 [-0.063, 0.207] | -0.095 [-0.123, -0.067] | -0.134 [-0.165, -0.102] | -0.052 [-0.107, 0.002] |
| rank tables, stop others | -0.047 [-0.071, -0.024] | -0.110 [-0.147, -0.072] | -0.132 [-0.171, -0.094] | -0.096 [-0.113, -0.080] |

### Without the table that contributes most (datasets/quakes: 12% of the problems, -0.071 of -0.098)

Zero = the linear reader alone, nothing added. Above zero: harm.

| Arm | all tables | without it | tables on which adding computations helps |
|---|---|---|---|
| tables 1500 | -0.098 [-0.113, -0.084] | -0.031 [-0.038, -0.023] | 6.0 of 16 |
| others 1500 | -0.095 [-0.111, -0.079] | -0.025 [-0.036, -0.013] | 4.7 of 16 |
| none 1500 | -0.100 [-0.115, -0.084] | -0.034 [-0.044, -0.023] | 7.2 of 16 |
| others 150 | -0.048 [-0.085, -0.012] | 0.026 [-0.011, 0.063] | 3.2 of 16 |
| misled 150 | 0.001 [-0.002, 0.004] | 0.002 [-0.001, 0.005] | 4.5 of 16 |
| none 150 | 0.077 [0.063, 0.091] | 0.141 [0.123, 0.159] | 2.3 of 16 |
| conventional | -0.072 [-0.085, -0.060] | -0.015 [-0.020, -0.010] | 3.3 of 16 |
| scrambled | -0.096 [-0.109, -0.083] | -0.030 [-0.038, -0.022] | 5.8 of 16 |
| privileged | -0.328 [-0.351, -0.305] | -0.246 [-0.265, -0.227] | 16.0 of 16 |

False lessons minus true lessons, both before 150 updates on tables: 0.050 [0.015, 0.085]; without that table -0.024 [-0.059, 0.011]. No lessons minus false lessons: 0.076 [0.064, 0.088]. **Most of the help comes with false lessons too, and what true ones add rests on one table.**

No first practice minus practice elsewhere, both before 150 updates, by number of rows: 32: 0.370 [0.343, 0.396]; 64: 0.060 [0.011, 0.109]; 128: -0.052 [-0.096, -0.009].

Practice elsewhere against practice on tables, by the amount of practice on tables that follows (above zero: tables were better):

| then | all tables | without that table |
|---|---|---|
| 0 updates | 0.160 [0.140, 0.180] | 0.175 [0.155, 0.196] |
| 150 updates | 0.051 [0.022, 0.080] | 0.062 [0.036, 0.089] |
| 1500 updates | 0.003 [-0.007, 0.014] | 0.006 [-0.006, 0.018] |

Update at which practice was stopped by kept-out states: mixed 1425, 1500, 1500, 1500, 1500, 1350; others 1500, 1125, 1425, 1200, 1125, 1275; tables 1500, 1500, 1350, 1500, 1500, 1050.

## Expectations learned from functions that never return

| Claim | Result | Difference |
|---|---|---|
| experience with functions that never return makes a better learner | SUPPORTED | +0.843 [+0.726, +0.961] |
| more experience, better learner | SUPPORTED | +0.239 [+0.210, +0.268] |
| it is knowledge of this domain | SUPPORTED | +0.901 [+0.784, +1.019] |
| the answers must be true | SUPPORTED | +0.752 [+0.657, +0.848] |
| beats the best of 31 usual kernels | SUPPORTED | +0.183 [+0.146, +0.220] |
| learning improves on the best usual kernel | SUPPORTED | +0.325 [+0.305, +0.344] |
| beats the best usual kernel picked for each task | SUPPORTED | +0.212 [+0.172, +0.252] |
| experience in four other domains helps in a new one | INCONCLUSIVE | +0.083 [-0.004, +0.171] |
| no harm where the given ones were right | SUPPORTED | +0.020 [-0.004, +0.044] |
| a better learner learns more from the same experience | SUPPORTED | +0.127 [+0.102, +0.152] |
| and once more | SUPPORTED | +0.071 [+0.043, +0.099] |
| a second reading is worth more than twice the experience | SUPPORTED | +0.045 [+0.018, +0.073] |
| the reader must know the domain | SUPPORTED | +0.107 [+0.079, +0.135] |

Mean log loss on new tasks, 12 seeds, lower is better:

|  | waves | rings | plaids | stripes | mean |
|---|---|---|---|---|---|
| given | -1.47 [-1.88, -1.06] | -1.14 [-1.42, -0.86] | -1.50 [-1.82, -1.18] | -1.02 [-1.08, -0.95] | -1.28 [-1.47, -1.10] |
| alone | -2.33 [-2.41, -2.25] | -1.49 [-1.62, -1.37] | -2.29 [-2.36, -2.21] | -1.55 [-1.58, -1.51] | -1.91 [-1.96, -1.87] |
| chosen | -2.43 [-2.50, -2.35] | -1.54 [-1.67, -1.41] | -2.38 [-2.45, -2.30] | -1.43 [-1.47, -1.39] | -1.94 [-1.99, -1.89] |
| learned 8 | -1.59 [-1.98, -1.19] | -1.19 [-1.46, -0.92] | -2.07 [-2.29, -1.85] | -1.30 [-1.39, -1.21] | -1.54 [-1.70, -1.37] |
| learned 32 | -1.82 [-2.13, -1.52] | -1.38 [-1.61, -1.15] | -2.45 [-2.58, -2.33] | -1.65 [-1.75, -1.56] | -1.83 [-1.95, -1.71] |
| learned 128 | -2.13 [-2.32, -1.93] | -1.70 [-1.86, -1.55] | -2.69 [-2.76, -2.62] | -1.98 [-2.05, -1.91] | -2.13 [-2.20, -2.05] |
| second | -2.14 [-2.32, -1.95] | -1.71 [-1.86, -1.55] | -2.69 [-2.76, -2.62] | -2.05 [-2.13, -1.96] | -2.15 [-2.22, -2.07] |
| both | -2.41 [-2.52, -2.30] | -1.85 [-1.96, -1.74] | -2.68 [-2.76, -2.61] | -2.13 [-2.18, -2.07] | -2.27 [-2.32, -2.21] |
| other | -1.45 [-1.77, -1.14] | -1.00 [-1.25, -0.75] | -1.41 [-1.69, -1.13] | -1.04 [-1.13, -0.94] | -1.22 [-1.40, -1.05] |
| broad | -1.51 [-1.75, -1.26] | -1.08 [-1.31, -0.85] | -1.72 [-1.96, -1.49] | -1.15 [-1.23, -1.07] | -1.37 [-1.49, -1.24] |
| exchanged | -1.54 [-1.89, -1.18] | -1.26 [-1.50, -1.01] | -1.58 [-1.85, -1.32] | -1.12 [-1.18, -1.06] | -1.37 [-1.54, -1.21] |
| true | -2.44 [-2.55, -2.34] | -2.02 [-2.14, -1.91] | -2.86 [-2.92, -2.81] | -2.43 [-2.45, -2.41] | -2.44 [-2.49, -2.39] |

Differences in every domain (positive: the second is better); verdicts above rest on the mean only:

|  | waves | rings | plaids | stripes | mean |
|---|---|---|---|---|---|
| given minus learned 128 | 0.66 [0.44, 0.88] | 0.56 [0.43, 0.69] | 1.19 [0.93, 1.44] | 0.97 [0.91, 1.03] | 0.84 [0.73, 0.96] |
| chosen minus learned 128 | -0.30 [-0.43, -0.16] | 0.16 [0.13, 0.20] | 0.31 [0.26, 0.37] | 0.55 [0.49, 0.61] | 0.18 [0.15, 0.22] |
| alone minus learned 128 | -0.20 [-0.35, -0.05] | 0.21 [0.17, 0.25] | 0.40 [0.35, 0.45] | 0.44 [0.37, 0.50] | 0.21 [0.17, 0.25] |
| chosen minus both | -0.02 [-0.06, 0.02] | 0.31 [0.29, 0.34] | 0.31 [0.26, 0.35] | 0.70 [0.64, 0.75] | 0.32 [0.30, 0.34] |
| given minus broad | 0.04 [-0.15, 0.23] | -0.06 [-0.14, 0.02] | 0.22 [0.09, 0.35] | 0.14 [0.08, 0.19] | 0.08 [-0.00, 0.17] |
| alone minus broad | -0.82 [-1.02, -0.63] | -0.41 [-0.53, -0.29] | -0.57 [-0.75, -0.38] | -0.39 [-0.45, -0.33] | -0.55 [-0.64, -0.46] |
| other minus learned 128 | 0.68 [0.50, 0.85] | 0.70 [0.60, 0.80] | 1.28 [1.05, 1.52] | 0.95 [0.88, 1.02] | 0.90 [0.78, 1.02] |
| exchanged minus learned 128 | 0.59 [0.42, 0.76] | 0.45 [0.35, 0.54] | 1.11 [0.91, 1.31] | 0.86 [0.80, 0.93] | 0.75 [0.66, 0.85] |


## Investigations of real network training, experience from made-up networks

| Claim | Result | Difference |
|---|---|---|
| experience with made-up problems makes investigations of unfamiliar networks cheaper | SUPPORTED | +0.152 [+0.133, +0.171] |
| choosing its own experiments teaches it more than random ones | SUPPORTED | +0.086 [+0.040, +0.131] |
| the outcomes must be true | SUPPORTED | +0.263 [+0.163, +0.363] |
| it still improves after 48 targets | SUPPORTED | +0.046 [+0.023, +0.070] |
| what it learns improves how it investigates | SUPPORTED | +0.041 [+0.002, +0.080] |
| as good as a person's plan for the same number of trainings | SUPPORTED | -0.016 [-0.038, +0.007] |
| adapting to the outcomes on the target beats its fixed list | UNSUPPORTED | +0.003 [-0.009, +0.016] |

Regret (mean log loss of the named update rule above the best of 256; mean after 1, 2, 4 and 8 experiments), 12 youths, lower is better:

| | table | digits | sequence |
|---|---|---|---|
| own | 0.205 | 0.209 | 0.243 |
| own small | 0.248 | 0.299 | 0.250 |
| random | 0.317 | 0.328 | 0.270 |
| frozen | 0.247 | 0.289 | 0.245 |
| exchanged | 0.301 | 0.800 | 0.345 |
| own, adapting | 0.198 | 0.212 | 0.238 |
| elimination | 0.189 | 0.181 | 0.241 |
| everything | 0.175 | 0.150 | 0.221 |
| no experience: random | 0.295 | 0.834 | 0.375 |
| no experience: usual list | 0.237 | 0.606 | 0.271 |
| no experience: Gaussian process | 0.856 | 1.340 | 0.545 |

Difference to `own`, interval over youths / over targets:

| | table | digits | sequence |
|---|---|---|---|
| own small | 0.043 [0.002, 0.084] / [0.016, 0.070] | 0.090 [0.034, 0.146] / [0.034, 0.145] | 0.006 [-0.019, 0.032] / [-0.016, 0.029] |
| random | 0.112 [0.044, 0.179] / [0.078, 0.146] | 0.119 [0.046, 0.192] / [0.062, 0.176] | 0.027 [-0.015, 0.068] / [-0.006, 0.060] |
| frozen | 0.041 [0.007, 0.076] / [0.019, 0.064] | 0.080 [0.004, 0.156] / [0.030, 0.130] | 0.001 [-0.037, 0.040] / [-0.024, 0.026] |
| exchanged | 0.096 [-0.008, 0.199] / [0.061, 0.130] | 0.591 [0.394, 0.787] / [0.414, 0.768] | 0.102 [0.042, 0.161] / [0.023, 0.180] |
| own, adapting | -0.007 [-0.017, 0.002] / [-0.015, 0.000] | 0.003 [-0.018, 0.023] / [-0.016, 0.021] | -0.006 [-0.020, 0.009] / [-0.021, 0.010] |
| elimination | -0.017 [-0.043, 0.010] / [-0.023, -0.010] | -0.028 [-0.072, 0.017] / [-0.048, -0.007] | -0.003 [-0.037, 0.032] / [-0.011, 0.006] |
| everything | -0.030 [-0.053, -0.007] / [-0.046, -0.015] | -0.059 [-0.104, -0.014] / [-0.101, -0.017] | -0.023 [-0.038, -0.007] / [-0.046, 0.001] |
| no experience: random | 0.090 [0.055, 0.125] / [0.049, 0.131] | 0.625 [0.557, 0.694] / [0.407, 0.843] | 0.132 [0.107, 0.156] / [0.025, 0.238] |
| no experience: usual list | 0.032 [0.008, 0.056] / [-0.015, 0.079] | 0.397 [0.352, 0.442] / [0.167, 0.626] | 0.027 [0.011, 0.044] / [-0.030, 0.085] |
| no experience: Gaussian process | 0.651 [0.627, 0.675] / [0.473, 0.829] | 1.131 [1.086, 1.176] / [0.866, 1.397] | 0.301 [0.285, 0.317] / [0.138, 0.464] |


## A search procedure edited in ladder worlds, used on targets it never practised on

*8 registered lineages, mean and 95% interval over them.*

| Procedure | flat | physics | tables |
|---|---|---|---|
| I0 | -0.86 [-1.00, -0.71] | -0.30 [-0.37, -0.23] | 0.16 [0.12, 0.20] |
| recursive 1 | -1.01 [-1.18, -0.84] | -0.34 [-0.42, -0.25] | 0.02 [-0.08, 0.12] |
| recursive 2 | -1.04 [-1.16, -0.92] | -0.34 [-0.42, -0.26] | 0.00 [-0.08, 0.09] |
| recursive 3 | -1.10 [-1.18, -1.01] | -0.30 [-0.37, -0.24] | -0.02 [-0.09, 0.05] |
| frozen 3 | -1.01 [-1.15, -0.88] | -0.33 [-0.41, -0.25] | 0.02 [-0.05, 0.09] |
| drift 3 | -0.97 [-1.20, -0.74] | -0.33 [-0.38, -0.28] | 0.09 [-0.04, 0.22] |
| learned 1 | -1.01 [-1.18, -0.84] | -0.34 [-0.42, -0.25] | 0.02 [-0.08, 0.12] |
| learned 3 | -1.15 [-1.29, -1.01] | -0.28 [-0.33, -0.23] | -0.04 [-0.06, -0.01] |
| carried 1 | -1.05 [-1.19, -0.92] | -0.33 [-0.41, -0.26] | -0.01 [-0.12, 0.10] |
| carried 3 | -1.09 [-1.19, -0.98] | -0.27 [-0.33, -0.21] | -0.01 [-0.06, 0.03] |
| misled 1 | -1.10 [-1.29, -0.91] | -0.31 [-0.37, -0.25] | 0.00 [-0.10, 0.11] |
| heir 1 | -1.10 [-1.20, -0.99] | -0.28 [-0.33, -0.24] | -0.04 [-0.07, -0.01] |
| heir 3 | -1.09 [-1.19, -0.99] | -0.28 [-0.33, -0.23] | -0.04 [-0.07, -0.01] |
