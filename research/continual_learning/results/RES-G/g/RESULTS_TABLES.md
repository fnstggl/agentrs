# RES-G-G results (Component G probe; dev seeds 0-1; clr.evalx; mean ± 95% t half-width) [EMP-ours]

## EB2 (E-B12 over E-B2: random associations, recall)

| memory | budget | sealed final accuracy | protected final | novel final | forgetting mean | forgetting worst | max bytes | within budget | diagnostics (seed 0) |
|---|---|---|---|---|---|---|---|---|---|
| hashmap | 16K | 0.458 ± 0.111 | 0.698 ± 0.016 | — | 0.185 ± 0.021 | 0.650 ± 0.381 | 16456 ± 0 | False | capacity=1336, entries=1336, evictions=595, overwrite_collisions=63, sig_bits=16 |
| hashmap | 64K | 0.606 ± 0.105 | 0.957 ± 0.133 | — | 0.027 ± 0.045 | 0.090 ± 0.127 | 21586 ± 2287 | True | capacity=6798, entries=1926, evictions=0, overwrite_collisions=66, sig_bits=16 |
| hashmap | 256K | 0.606 ± 0.105 | 0.957 ± 0.133 | — | 0.027 ± 0.045 | 0.090 ± 0.127 | 21586 ± 2287 | True | capacity=28643, entries=1926, evictions=0, overwrite_collisions=66, sig_bits=16 |
| hashmap | 1024K | 0.606 ± 0.105 | 0.957 ± 0.133 | — | 0.027 ± 0.045 | 0.090 ± 0.127 | 21586 ± 2287 | True | capacity=116024, entries=1926, evictions=0, overwrite_collisions=66, sig_bits=16 |
| knn | 16K | 0.161 ± 0.022 | 0.158 ± 0.070 | — | 0.117 ± 0.000 | 0.630 ± 0.127 | 16381 ± 0 | True | capacity=125, dropped=3875, stored=125 |
| knn | 64K | 0.325 ± 0.013 | 0.320 ± 0.035 | — | 0.248 ± 0.048 | 0.790 ± 0.381 | 65530 ± 0 | True | capacity=506, dropped=3494, stored=506 |
| knn | 256K | 0.788 ± 0.057 | 0.786 ± 0.060 | — | 0.167 ± 0.048 | 0.340 ± 0.000 | 262126 ± 0 | True | capacity=2030, dropped=1970, stored=2030 |
| knn | 1024K | 1.000 ± 0.000 | 1.000 ± 0.000 | — | 0.000 ± 0.000 | 0.000 ± 0.000 | 516256 ± 0 | True | capacity=8126, dropped=0, stored=4000 |
| replay | 16K | 0.145 ± 0.022 | 0.147 ± 0.010 | — | 0.054 ± 0.052 | 0.150 ± 0.381 | 13344 ± 0 | True |  |
| replay | 64K | 0.242 ± 0.124 | 0.247 ± 0.156 | — | 0.168 ± 0.000 | 0.570 ± 0.635 | 54672 ± 0 | True |  |
| replay | 256K | 0.390 ± 0.019 | 0.398 ± 0.029 | — | 0.220 ± 0.021 | 0.470 ± 0.127 | 213984 ± 0 | True |  |
| replay | 1024K | 0.501 ± 0.337 | 0.513 ± 0.314 | — | 0.354 ± 0.446 | 0.560 ± 0.762 | 846672 ± 0 | True |  |
| rfridge | 16K | 0.162 ± 0.003 | 0.165 ± 0.029 | — | 0.098 ± 0.048 | 0.520 ± 0.762 | 15768 ± 0 | True | D=28, effective_rank=29 |
| rfridge | 64K | 0.235 ± 0.029 | 0.233 ± 0.108 | — | 0.178 ± 0.069 | 0.700 ± 0.508 | 65272 ± 0 | True | D=84, effective_rank=85 |
| rfridge | 256K | 0.341 ± 0.073 | 0.342 ± 0.019 | — | 0.251 ± 0.014 | 0.740 ± 0.254 | 255832 ± 0 | True | D=204, effective_rank=205 |
| rfridge | 1024K | 0.578 ± 0.016 | 0.585 ± 0.079 | — | 0.253 ± 0.010 | 0.520 ± 0.254 | 1047384 ± 0 | True | D=460, effective_rank=461 |
| routed | 16K | 0.151 ± 0.130 | 0.149 ± 0.137 | — | 0.075 ± 0.175 | 0.290 ± 0.381 | 7880 ± 0 | True | D=16, b=16, cells_total=1, cells_touched=1, effective_rank_sum=16, load_max=4000, load_mean=4000.0, router_hazards=0, saturated_cells=1 |
| routed | 64K | 0.243 ± 0.073 | 0.259 ± 0.143 | — | 0.179 ± 0.021 | 0.660 ± 0.508 | 34296 ± 0 | True | D=128, b=16, cells_total=8, cells_touched=8, effective_rank_sum=128, load_max=582, load_mean=500.0, router_hazards=0, saturated_cells=8 |
| routed | 256K | 0.644 ± 0.238 | 0.770 ± 0.184 | — | 0.139 ± 0.024 | 0.300 ± 0.254 | 240248 ± 0 | True | D=1024, b=16, cells_total=64, cells_touched=64, effective_rank_sum=1002, load_max=126, load_mean=62.5, router_hazards=0, saturated_cells=55 |
| routed | 1024K | 0.761 ± 0.044 | 0.978 ± 0.060 | — | 0.036 ± 0.065 | 0.110 ± 0.127 | 896616 ± 46555 | True | D=4096, b=16, cells_total=256, cells_touched=242, effective_rank_sum=1888, load_max=64, load_mean=16.52892561983471, router_hazards=0, saturated_cells=18 |

## EB4 (E-B12 over E-B4: hidden mechanisms, generalisation)

| memory | budget | sealed final R2 | protected final | novel final | forgetting mean | forgetting worst | max bytes | within budget | diagnostics (seed 0) |
|---|---|---|---|---|---|---|---|---|---|
| hashmap | 16K | -0.256 ± 2.286 | — | -0.364 ± 3.014 | 0.087 ± 0.632 | 0.249 ± 2.262 | 16408 ± 0 | False | capacity=399, entries=399, evictions=2086, overwrite_collisions=75, sig_bits=20 |
| hashmap | 64K | -0.307 ± 2.428 | — | -0.407 ± 2.926 | 0.127 ± 0.881 | 0.344 ± 2.291 | 65560 ± 0 | False | capacity=1935, entries=1935, evictions=418, overwrite_collisions=207, sig_bits=20 |
| hashmap | 256K | -0.324 ± 2.291 | — | -0.426 ± 2.848 | 0.139 ± 0.804 | 0.381 ± 2.081 | 78936 ± 3659 | True | capacity=8079, entries=2344, evictions=0, overwrite_collisions=216, sig_bits=20 |
| hashmap | 1024K | -0.324 ± 2.291 | — | -0.426 ± 2.848 | 0.139 ± 0.804 | 0.381 ± 2.081 | 78936 ± 3659 | True | capacity=32655, entries=2344, evictions=0, overwrite_collisions=216, sig_bits=20 |
| knn | 16K | 0.085 ± 0.046 | — | -0.370 ± 2.757 | 0.201 ± 0.211 | 0.591 ± 3.242 | 16384 ± 0 | True | capacity=168, dropped=2392, stored=168 |
| knn | 64K | 0.303 ± 0.382 | — | -0.305 ± 3.404 | 0.124 ± 0.092 | 0.293 ± 0.306 | 65536 ± 0 | True | capacity=680, dropped=1880, stored=680 |
| knn | 256K | 0.511 ± 0.656 | — | -0.271 ± 3.642 | 0.035 ± 0.254 | 0.144 ± 1.289 | 246016 ± 0 | True | capacity=2728, dropped=0, stored=2560 |
| knn | 1024K | 0.511 ± 0.656 | — | -0.271 ± 3.642 | 0.035 ± 0.254 | 0.144 ± 1.289 | 246016 ± 0 | True | capacity=10920, dropped=0, stored=2560 |
| replay | 16K | 0.118 ± 0.497 | — | -0.309 ± 3.048 | 0.067 ± 0.439 | 0.241 ± 1.903 | 15700 ± 0 | True |  |
| replay | 64K | 0.421 ± 0.087 | — | -0.213 ± 2.370 | 0.091 ± 0.003 | 0.306 ± 0.988 | 62060 ± 0 | True |  |
| replay | 256K | 0.559 ± 0.325 | — | -0.220 ± 3.345 | 0.094 ± 0.013 | 0.387 ± 1.594 | 249828 ± 0 | True |  |
| replay | 1024K | 0.627 ± 0.077 | — | -0.117 ± 2.783 | 0.081 ± 0.099 | 0.332 ± 0.472 | 1002668 ± 0 | True |  |
| rfridge | 16K | 0.107 ± 0.360 | — | -0.279 ± 2.594 | 0.130 ± 0.324 | 0.322 ± 0.733 | 16152 ± 0 | True | D=40, effective_rank=41 |
| rfridge | 64K | 0.223 ± 0.136 | — | -0.319 ± 3.666 | 0.127 ± 0.047 | 0.356 ± 0.180 | 63912 ± 0 | True | D=100, effective_rank=101 |
| rfridge | 256K | 0.453 ± 0.197 | — | -0.182 ± 2.889 | 0.084 ± 0.213 | 0.257 ± 0.975 | 262056 ± 0 | True | D=228, effective_rank=229 |
| rfridge | 1024K | 0.574 ± 0.073 | — | -0.224 ± 3.391 | 0.050 ± 0.255 | 0.142 ± 0.974 | 1035192 ± 0 | True | D=480, effective_rank=480 |
| routed | 16K | -0.021 ± 0.015 | — | -0.400 ± 3.120 | 0.148 ± 0.137 | 0.423 ± 1.289 | 11488 ± 0 | True | D=32, b=32, cells_total=1, cells_touched=1, effective_rank_sum=32, load_max=2560, load_mean=2560.0, router_hazards=0, saturated_cells=1 |
| routed | 64K | 0.051 ± 0.235 | — | -0.479 ± 2.600 | 0.045 ± 0.125 | 0.159 ± 0.720 | 52424 ± 0 | True | D=256, b=32, cells_total=8, cells_touched=8, effective_rank_sum=256, load_max=590, load_mean=320.0, router_hazards=0, saturated_cells=8 |
| routed | 256K | -0.107 ± 0.805 | — | -0.723 ± 1.453 | 0.031 ± 0.008 | 0.220 ± 0.736 | 191384 ± 0 | True | D=1024, b=32, cells_total=32, cells_touched=32, effective_rank_sum=854, load_max=211, load_mean=80.0, router_hazards=0, saturated_cells=3 |
| routed | 1024K | -0.445 ± 0.413 | — | -0.938 ± 0.262 | 0.136 ± 0.677 | 0.352 ± 0.572 | 656688 ± 256864 | True | D=4096, b=32, cells_total=128, cells_touched=109, effective_rank_sum=1898, load_max=128, load_mean=23.486238532110093, router_hazards=0, saturated_cells=8 |

