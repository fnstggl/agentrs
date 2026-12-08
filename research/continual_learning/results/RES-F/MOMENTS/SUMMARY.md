# RES-F-MOMENTS: moment handling under exact projection (class-incremental Gaussians, 20 tasks, 3 seeds)

[EMP-ours]. BOUNDARIES setting (protection committed at end_task; labelled boundary-aware). jt = just-trained accuracy of task t after its own training; first/second half of the 20 tasks. Energy kept = per-site fraction of the proposed Adam displacement energy that survives the commit projection (sites: input, hidden, head), task 1 / task 19 (mean over seeds).

| variant | final ACC | jt mean | jt tasks 0-9 | jt tasks 10-19 | max anchor drift (rel) | bitwise anchors | rollbacks | disp energy kept t1 | t19 | grad energy removed t19 |
|---|---|---|---|---|---|---|---|---|---|---|
| none/reset | 0.139 ± 0.051 | 0.924 ± 0.051 | 0.977 ± 0.012 | 0.871 ± 0.111 | n/a (no anchors) | – | 0 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 0.00/0.00/0.00 |
| disp/reset | 0.085 ± 0.016 | 0.078 ± 0.012 | 0.155 ± 0.025 | 0.001 ± 0.001 | 4.3e-15 | 0.00 | 0 | 0.66/0.38/0.42 | 0.00/0.04/0.09 | 1.00/0.98/0.99 |
| disp/carry | 0.151 ± 0.034 | 0.115 ± 0.013 | 0.226 ± 0.035 | 0.005 ± 0.009 | 2.6e-15 | 0.00 | 0 | 0.67/0.41/0.47 | 0.00/0.03/0.11 | 1.00/0.98/0.99 |
| both/reset | 0.487 ± 0.033 | 0.508 ± 0.045 | 0.740 ± 0.091 | 0.276 ± 0.007 | 7.9e-16 | 0.00 | 0 | 0.93/0.97/0.98 | 0.00/0.83/0.82 | 1.00/0.98/0.98 |
| both/carry | 0.528 ± 0.052 | 0.427 ± 0.067 | 0.662 ± 0.127 | 0.193 ± 0.021 | 1.2e-15 | 0.00 | 0 | 0.95/0.98/0.94 | 0.00/0.77/0.74 | 1.00/0.98/0.99 |
| both/project | 0.269 ± 0.193 | 0.246 ± 0.099 | 0.410 ± 0.116 | 0.083 ± 0.088 | 1.3e-15 | 0.00 | 0 | 0.95/0.90/0.98 | 0.00/0.96/0.84 | 1.00/0.97/1.00 |
| grad/reset | 0.157 ± 0.077 | 0.280 ± 0.031 | 0.498 ± 0.058 | 0.062 ± 0.017 | 7.9e-01 | 0.00 | 0 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/0.98/0.99 |
| grad/txn | 0.050 ± 0.000 | 0.050 ± 0.000 | 0.100 ± 0.000 | 0.000 ± 0.000 | 3.6e-16 | 0.00 | 380 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/0.98/1.00 |
