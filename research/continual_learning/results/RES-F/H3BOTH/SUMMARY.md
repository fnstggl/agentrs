# RES-F-H3BOTH: H3 100-task streams, projection 'disp' (H3 published) vs 'both' (RES-F rerun)

Paired by (stream, learner, seed); identical config except the projection operator. [EMP-ours] for 'both'; 'disp' numbers recomputed here from H3's committed result files with clr.metrics.summarize. Setting: BOUNDARIES (boundary-aware, labelled). Values: disp -> both.

| stream | learner | seed | ACC final | worst task final | just-trained | jt first 20% | jt last 20% | forgetting max | probe max rel dev | head nullity 0 at task (both) |
|---|---|---|---|---|---|---|---|---|---|---|
| cig | kns-ridge-m2 | 0 | 0.888 -> 0.929 | 0.360 -> 0.680 | 0.918 -> 0.976 | 0.990 -> 0.990 | 0.704 -> 0.944 | 0.120 -> 0.270 | 2.5e-15 -> 2.1e-15 | None |
| cig | kns-ridge-m2 | 1 | 0.897 -> 0.920 | 0.370 -> 0.590 | 0.923 -> 0.976 | 0.989 -> 0.991 | 0.731 -> 0.948 | 0.140 -> 0.380 | 2.9e-15 -> 2.5e-15 | None |
| cig | kns-ridge-m2 | 2 | 0.889 -> 0.930 | 0.410 -> 0.700 | 0.920 -> 0.975 | 0.990 -> 0.990 | 0.714 -> 0.937 | 0.130 -> 0.300 | 3.0e-15 -> 2.4e-15 | None |
| cig | nsp-exact | 0 | 0.010 -> 0.015 | 0.000 -> 0.000 | 0.010 -> 0.015 | 0.050 -> 0.076 | 0.000 -> 0.000 | 0.000 -> 0.020 | 1.5e-14 -> 6.4e-16 | 5 |
| cig | nsp-exact | 1 | 0.010 -> 0.014 | 0.000 -> 0.000 | 0.010 -> 0.014 | 0.050 -> 0.070 | 0.000 -> 0.000 | 0.000 -> 0.000 | 4.0e-14 -> 5.8e-16 | 9 |
| cig | nsp-exact | 2 | 0.010 -> 0.015 | 0.000 -> 0.000 | 0.010 -> 0.015 | 0.050 -> 0.076 | 0.000 -> 0.000 | 0.000 -> 0.000 | 4.3e-14 -> 7.3e-16 | 9 |
| cig | nsp-probe | 0 | 0.015 -> 0.087 | 0.000 -> 0.000 | 0.014 -> 0.095 | 0.069 -> 0.466 | 0.000 -> 0.000 | 0.090 -> 0.200 | 8.9e-14 -> 1.5e-15 | 27 |
| cig | nsp-probe | 1 | 0.014 -> 0.085 | 0.000 -> 0.000 | 0.013 -> 0.089 | 0.063 -> 0.440 | 0.000 -> 0.000 | 0.040 -> 0.130 | 4.4e-14 -> 1.4e-15 | 25 |
| cig | nsp-probe | 2 | 0.014 -> 0.080 | 0.000 -> 0.000 | 0.013 -> 0.083 | 0.066 -> 0.414 | 0.000 -> 0.000 | 0.000 -> 0.220 | 5.7e-14 -> 1.5e-15 | 94 |
| cig | nsp-probe-m2 | 0 | 0.054 -> 0.132 | 0.000 -> 0.000 | 0.075 -> 0.529 | 0.364 -> 0.940 | 0.001 -> 0.139 | 0.470 -> 0.870 | 4.5e-14 -> 4.6e-15 | None |
| cig | nsp-probe-m2 | 1 | 0.047 -> 0.137 | 0.000 -> 0.000 | 0.063 -> 0.533 | 0.298 -> 0.935 | 0.001 -> 0.149 | 0.490 -> 0.830 | 2.2e-14 -> 4.2e-15 | None |
| cig | nsp-probe-m2 | 2 | 0.052 -> 0.117 | 0.000 -> 0.000 | 0.069 -> 0.494 | 0.332 -> 0.936 | 0.001 -> 0.093 | 0.420 -> 0.850 | 4.0e-14 -> 4.5e-15 | None |
| perm | kns-ridge-m2 | 0 | 0.752 -> 0.769 | 0.560 -> 0.575 | 0.900 -> 0.936 | 0.964 -> 0.964 | 0.787 -> 0.908 | 0.345 -> 0.395 | 9.9e-15 -> 1.3e-14 | None |
| perm | kns-ridge-m2 | 1 | 0.747 -> 0.770 | 0.520 -> 0.565 | 0.889 -> 0.927 | 0.947 -> 0.950 | 0.770 -> 0.895 | 0.300 -> 0.390 | 1.0e-14 -> 1.1e-14 | None |
| perm | kns-ridge-m2 | 2 | 0.723 -> 0.744 | 0.550 -> 0.560 | 0.869 -> 0.910 | 0.935 -> 0.938 | 0.741 -> 0.871 | 0.390 -> 0.385 | 1.3e-14 -> 1.1e-14 | None |
| perm | nsp-exact | 0 | 0.107 -> 0.107 | 0.010 -> 0.010 | 0.107 -> 0.107 | 0.152 -> 0.152 | 0.096 -> 0.096 | 0.000 -> 0.000 | 9.1e-14 -> 1.1e-14 | None |
| perm | nsp-probe | 0 | 0.144 -> 0.206 | 0.020 -> 0.025 | 0.161 -> 0.273 | 0.409 -> 0.866 | 0.115 -> 0.095 | 0.315 -> 0.445 | 3.7e-14 -> 5.3e-15 | None |
| perm | nsp-probe | 1 | 0.145 -> 0.202 | 0.015 -> 0.025 | 0.158 -> 0.268 | 0.406 -> 0.839 | 0.103 -> 0.109 | 0.270 -> 0.465 | 1.5e-14 -> 5.4e-15 | None |
| perm | nsp-probe | 2 | 0.142 -> 0.181 | 0.025 -> 0.015 | 0.156 -> 0.256 | 0.369 -> 0.799 | 0.105 -> 0.087 | 0.345 -> 0.510 | 2.6e-14 -> 7.2e-15 | None |
| perm | nsp-probe-m2 | 0 | 0.172 -> 0.296 | 0.035 -> 0.055 | 0.400 -> 0.856 | 0.899 -> 0.946 | 0.119 -> 0.730 | 0.810 -> 0.900 | 2.5e-14 -> 1.7e-14 | None |
| perm | nsp-probe-m2 | 1 | 0.147 -> 0.270 | 0.020 -> 0.040 | 0.380 -> 0.837 | 0.888 -> 0.939 | 0.133 -> 0.695 | 0.835 -> 0.915 | 4.0e-14 -> 2.3e-14 | None |
| perm | nsp-probe-m2 | 2 | 0.153 -> 0.298 | 0.045 -> 0.135 | 0.372 -> 0.816 | 0.843 -> 0.910 | 0.132 -> 0.686 | 0.805 -> 0.770 | 4.7e-14 -> 2.2e-14 | None |

## Paired differences (both - disp), mean ± 95% t half-width over seeds

| stream | learner | n | d ACC final | d just-trained | d jt last 20% | d forgetting max |
|---|---|---|---|---|---|---|
| cig | kns-ridge-m2 | 3 | +0.035 ± 0.026 | +0.055 ± 0.005 | +0.226 ± 0.030 | +0.187 ± 0.117 |
| cig | nsp-exact | 3 | +0.005 ± 0.001 | +0.005 ± 0.001 | +0.000 ± 0.000 | +0.007 ± 0.029 |
| cig | nsp-probe | 3 | +0.070 ± 0.008 | +0.076 ± 0.013 | +0.000 ± 0.000 | +0.140 ± 0.174 |
| cig | nsp-probe-m2 | 3 | +0.078 ± 0.032 | +0.450 ± 0.058 | +0.126 ± 0.074 | +0.390 ± 0.114 |
| perm | kns-ridge-m2 | 3 | +0.020 ± 0.008 | +0.039 ± 0.007 | +0.125 ± 0.012 | +0.045 ± 0.118 |
| perm | nsp-exact | 1 | +0.000 | +0.000 | +0.000 | +0.000 |
| perm | nsp-probe | 3 | +0.052 ± 0.029 | +0.107 ± 0.016 | -0.011 ± 0.036 | +0.163 ± 0.081 |
| perm | nsp-probe-m2 | 3 | +0.130 ± 0.031 | +0.452 ± 0.018 | +0.576 ± 0.077 | +0.045 ± 0.173 |

Monitors of 'both' (first seed of each pair; per site = input, hidden, head): gradient energy kept by the projection at task 1 and at the last task; committed/proposed displacement norm at the last task.

- cig kns-ridge-m2: grad kept t1 [0.932, 0.998, 0.996], last [0.0, 0.22, 0.198]; committed/proposed last [0.0, 0.892, 0.871]; final nullity [0, 57, 57]
- cig nsp-exact: grad kept t1 [0.0, 0.162, 0.071], last [0.0, 0.0, 0.0]; committed/proposed last [0.0, 0.0, 0.0]; final nullity [0, 0, 0]
- cig nsp-probe: grad kept t1 [0.631, 0.479, 0.198], last [0.0, 0.0, 0.0]; committed/proposed last [0.0, 0.0, 0.0]; final nullity [0, 0, 0]
- cig nsp-probe-m2: grad kept t1 [0.926, 0.757, 0.366], last [0.0, 0.023, 0.028]; committed/proposed last [0.0, 0.912, 0.905]; final nullity [0, 57, 57]
- perm kns-ridge-m2: grad kept t1 [0.99, 0.991, 0.995], last [0.0, 0.166, 0.222]; committed/proposed last [0.0, 0.912, 0.904]; final nullity [0, 57, 57]
- perm nsp-exact: grad kept t1 [0.1, 0.017, 0.001], last [0.0, 0.0, 0.0]; committed/proposed last [0.0, 0.0, 0.299]; final nullity [0, 0, 1]
- perm nsp-probe: grad kept t1 [0.727, 0.591, 0.329], last [0.0, 0.0, 0.0]; committed/proposed last [0.0, 0.0, 0.0]; final nullity [0, 0, 2]
- perm nsp-probe-m2: grad kept t1 [0.859, 0.713, 0.478], last [0.0, 0.021, 0.038]; committed/proposed last [0.0, 0.945, 0.941]; final nullity [0, 57, 57]
