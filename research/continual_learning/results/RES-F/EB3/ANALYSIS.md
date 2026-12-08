# RES-F-EB3: generalisation under protected updates (E-B3 defaults, 30 tasks, dev seeds) [EMP-ours]

clr.evalx separate-process evaluator, BOUNDARIES setting (end_task at hidden segment ends — labelled boundary-aware; used only to decide when the 16 designated samples are protected). Scores are R² (higher is better). acq = score in the evaluation row after the capability was learned; F = max-previous minus final.

| learner | split | acq | acq first third of tasks | acq last third | final | worst final | F mean | F worst |
|---|---|---|---|---|---|---|---|---|
| eb3-analytic-rf1024 (3) | protected | 0.991 ± 0.007 | 0.997 ± 0.005 | 0.984 ± 0.008 | 0.980 ± 0.014 | 0.926 ± 0.110 | 0.011 ± 0.007 | 0.046 ± 0.079 |
| eb3-analytic-rf1024 (3) | sealed | 0.936 ± 0.048 | 0.957 ± 0.057 | 0.909 ± 0.036 | 0.918 ± 0.050 | 0.792 ± 0.148 | 0.022 ± 0.009 | 0.067 ± 0.027 |
| eb3-analytic-rf1024 (3) | boundary | 0.816 ± 0.129 | 0.849 ± 0.135 | 0.770 ± 0.107 | 0.791 ± 0.112 | 0.509 ± 0.145 | 0.045 ± 0.004 | 0.181 ± 0.144 |
| eb3-analytic-rf1024 (3) | unseen_region | 0.414 ± 0.657 | 0.325 ± 0.746 | 0.564 ± 0.360 | 0.632 ± 0.340 | -0.283 ± 0.517 | 0.075 ± 0.030 | 0.471 ± 0.170 |
| eb3-analytic-rf1024 | novel (zero-shot) | – | – | – | 0.574 ± 0.270 | – | – | – |
| eb3-ft (3) | protected | 0.898 ± 0.081 | 0.935 ± 0.046 | 0.875 ± 0.030 | -0.697 ± 0.338 | -1.000 ± 0.000 | 1.650 ± 0.317 | 1.984 ± 0.028 |
| eb3-ft (3) | sealed | 0.841 ± 0.095 | 0.875 ± 0.065 | 0.815 ± 0.110 | -0.696 ± 0.320 | -1.000 ± 0.000 | 1.590 ± 0.295 | 1.966 ± 0.016 |
| eb3-ft (3) | boundary | 0.655 ± 0.102 | 0.680 ± 0.114 | 0.614 ± 0.111 | -0.426 ± 0.459 | -1.000 ± 0.000 | 1.128 ± 0.374 | 1.821 ± 0.103 |
| eb3-ft (3) | unseen_region | -0.065 ± 0.523 | -0.019 ± 0.515 | -0.072 ± 0.546 | -0.365 ± 0.198 | -1.000 ± 0.000 | 0.703 ± 0.175 | 1.472 ± 0.396 |
| eb3-ft | novel (zero-shot) | – | – | – | -0.070 ± 0.239 | – | – | – |
| eb3-disp (3) | protected | -0.424 ± 0.142 | 0.544 ± 0.577 | -0.918 ± 0.222 | -0.424 ± 0.142 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-disp (3) | sealed | -0.462 ± 0.110 | 0.440 ± 0.474 | -0.940 ± 0.155 | -0.498 ± 0.083 | -1.000 ± 0.000 | 0.043 ± 0.031 | 0.365 ± 0.352 |
| eb3-disp (3) | boundary | -0.414 ± 0.101 | 0.376 ± 0.439 | -0.840 ± 0.430 | -0.461 ± 0.046 | -1.000 ± 0.000 | 0.066 ± 0.043 | 0.518 ± 0.505 |
| eb3-disp (3) | unseen_region | -0.412 ± 0.355 | -0.171 ± 0.226 | -0.434 ± 0.334 | -0.419 ± 0.274 | -1.000 ± 0.000 | 0.148 ± 0.110 | 1.201 ± 1.575 |
| eb3-disp | novel (zero-shot) | – | – | – | -0.447 ± 0.505 | – | – | – |
| eb3-both (3) | protected | 0.172 ± 0.270 | 0.957 ± 0.029 | -0.765 ± 0.539 | 0.172 ± 0.270 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-both (3) | sealed | 0.126 ± 0.307 | 0.896 ± 0.037 | -0.799 ± 0.580 | 0.102 ± 0.300 | -1.000 ± 0.000 | 0.027 ± 0.006 | 0.173 ± 0.147 |
| eb3-both (3) | boundary | 0.211 ± 0.445 | 0.751 ± 0.081 | -0.363 ± 0.876 | 0.185 ± 0.474 | -1.000 ± 0.000 | 0.043 ± 0.053 | 0.262 ± 0.550 |
| eb3-both (3) | unseen_region | -0.039 ± 0.941 | 0.068 ± 0.511 | -0.143 ± 1.237 | -0.044 ± 1.001 | -0.942 ± 0.250 | 0.144 ± 0.133 | 0.893 ± 0.762 |
| eb3-both | novel (zero-shot) | – | – | – | 0.179 ± 0.222 | – | – | – |
| eb3-both-cfhead (3) | protected | 0.023 ± 0.097 | 0.999 ± 0.004 | -1.000 ± 0.000 | 0.023 ± 0.097 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-both-cfhead (3) | sealed | -0.124 ± 0.231 | 0.878 ± 0.084 | -1.000 ± 0.000 | -0.732 ± 0.225 | -1.000 ± 0.000 | 0.630 ± 0.136 | 1.915 ± 0.156 |
| eb3-both-cfhead (3) | boundary | -0.397 ± 0.301 | 0.518 ± 0.274 | -1.000 ± 0.000 | -0.972 ± 0.086 | -1.000 ± 0.000 | 0.596 ± 0.242 | 1.814 ± 0.006 |
| eb3-both-cfhead (3) | unseen_region | -0.782 ± 0.182 | -0.354 ± 0.556 | -1.000 ± 0.000 | -1.000 ± 0.000 | -1.000 ± 0.000 | 0.264 ± 0.146 | 1.669 ± 0.515 |
| eb3-both-cfhead | novel (zero-shot) | – | – | – | -1.000 ± 0.000 | – | – | – |
| eb3-both-cfhead-lam1 (3) | protected | 0.180 ± 0.210 | 0.992 ± 0.010 | -0.840 ± 0.423 | 0.180 ± 0.210 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-both-cfhead-lam1 (3) | sealed | 0.135 ± 0.283 | 0.944 ± 0.056 | -0.828 ± 0.522 | 0.074 ± 0.310 | -1.000 ± 0.000 | 0.064 ± 0.033 | 0.632 ± 0.156 |
| eb3-both-cfhead-lam1 (3) | boundary | 0.109 ± 0.318 | 0.817 ± 0.133 | -0.698 ± 0.633 | -0.003 ± 0.375 | -1.000 ± 0.000 | 0.121 ± 0.050 | 0.868 ± 0.461 |
| eb3-both-cfhead-lam1 (3) | unseen_region | -0.036 ± 1.159 | 0.203 ± 0.513 | -0.273 ± 1.566 | -0.096 ± 1.627 | -1.000 ± 0.000 | 0.204 ± 0.465 | 0.930 ± 1.342 |
| eb3-both-cfhead-lam1 | novel (zero-shot) | – | – | – | -0.123 ± 1.618 | – | – | – |
| eb3-both-cfhead-grow (3) | protected | 0.336 ± 0.063 | 0.999 ± 0.001 | -0.916 ± 0.152 | 0.336 ± 0.063 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-both-cfhead-grow (3) | sealed | 0.032 ± 0.242 | 0.895 ± 0.110 | -1.000 ± 0.000 | -0.853 ± 0.392 | -1.000 ± 0.000 | 0.918 ± 0.242 | 1.959 ± 0.016 |
| eb3-both-cfhead-grow (3) | boundary | -0.340 ± 0.396 | 0.560 ± 0.399 | -1.000 ± 0.000 | -1.000 ± 0.000 | -1.000 ± 0.000 | 0.685 ± 0.408 | 1.846 ± 0.103 |
| eb3-both-cfhead-grow (3) | unseen_region | -0.679 ± 0.340 | -0.188 ± 0.599 | -0.978 ± 0.095 | -0.998 ± 0.010 | -1.000 ± 0.000 | 0.380 ± 0.378 | 1.640 ± 0.580 |
| eb3-both-cfhead-grow | novel (zero-shot) | – | – | – | -1.000 ± 0.000 | – | – | – |
| eb3-cfhead-frozen-trunk (3) | protected | 0.031 ± 0.021 | 1.000 ± 0.000 | -1.000 ± 0.000 | 0.031 ± 0.021 | -1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| eb3-cfhead-frozen-trunk (3) | sealed | -0.120 ± 0.204 | 0.905 ± 0.065 | -1.000 ± 0.000 | -0.886 ± 0.348 | -1.000 ± 0.000 | 0.792 ± 0.226 | 1.969 ± 0.031 |
| eb3-cfhead-frozen-trunk (3) | boundary | -0.357 ± 0.318 | 0.623 ± 0.322 | -1.000 ± 0.000 | -0.985 ± 0.039 | -1.000 ± 0.000 | 0.650 ± 0.294 | 1.872 ± 0.049 |
| eb3-cfhead-frozen-trunk (3) | unseen_region | -0.751 ± 0.168 | -0.289 ± 0.431 | -1.000 ± 0.000 | -1.000 ± 0.000 | -1.000 ± 0.000 | 0.367 ± 0.140 | 1.659 ± 0.408 |
| eb3-cfhead-frozen-trunk | novel (zero-shot) | – | – | – | -1.000 ± 0.000 | – | – | – |

## The key number: protected vs fresh / boundary / unseen (final scores, paired per seed)

| learner | protected - sealed | sealed - boundary | sealed - unseen | protected-split score change max | sealed F mean vs protected F mean | integrity (A) |
|---|---|---|---|---|---|---|
| eb3-analytic-rf1024 | 0.062 ± 0.037 | 0.127 ± 0.064 | 0.286 ± 0.366 | 8.3e-02 | 0.022 ± 0.009 vs 0.011 ± 0.007 | ['not applicable: the learner declares no protected computation'] |
| eb3-ft | -0.001 ± 0.044 | -0.269 ± 0.213 | -0.331 ± 0.274 | 2.0e+00 | 1.590 ± 0.295 vs 1.650 ± 0.317 | ['declared protected leaves unchanged at every check'] |
| eb3-disp | 0.073 ± 0.059 | -0.037 ± 0.063 | -0.079 ± 0.357 | 1.6e-13 | 0.043 ± 0.031 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-both | 0.070 ± 0.034 | -0.082 ± 0.207 | 0.146 ± 0.818 | 1.2e-14 | 0.027 ± 0.006 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-both-cfhead | 0.756 ± 0.137 | 0.240 ± 0.153 | 0.268 ± 0.225 | 5.0e-12 | 0.630 ± 0.136 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-both-cfhead-lam1 | 0.106 ± 0.115 | 0.076 ± 0.076 | 0.170 ± 1.454 | 1.1e-13 | 0.064 ± 0.033 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-both-cfhead-grow | 1.190 ± 0.330 | 0.147 ± 0.392 | 0.144 ± 0.396 | 1.9e-14 | 0.918 ± 0.242 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |
| eb3-cfhead-frozen-trunk | 0.917 ± 0.329 | 0.100 ± 0.309 | 0.114 ± 0.348 | 1.2e-14 | 0.792 ± 0.226 vs 0.000 ± 0.000 | ['declared protected leaves unchanged at every check'] |

Flags raised by the evaluator (per cell): eb3-analytic-rf1024: ['forgetting_above_L3', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-ft: ['forgetting_above_L3', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-disp: ['forgetting_above_L3', 'no_acquisition', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-both: ['forgetting_above_L3', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-both-cfhead: ['forgetting_above_L3', 'no_acquisition', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-both-cfhead-lam1: ['forgetting_above_L3', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-both-cfhead-grow: ['forgetting_above_L3', 'no_acquisition', 'plasticity_below_fresh', 'privileged_context_in_x']; eb3-cfhead-frozen-trunk: ['forgetting_above_L3', 'no_acquisition', 'plasticity_below_fresh', 'privileged_context_in_x']
