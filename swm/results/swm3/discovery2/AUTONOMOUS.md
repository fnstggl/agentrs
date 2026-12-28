# Written by the system itself

Extracted from the records without selection by a person. Accepted and rejected candidates are both listed; hypotheses of the researcher are in `HYPOTHESES.md`.

## Programs invented from one surprise

| record | kind of world | invented | candidates looked at | error in the next world, mean over 1-12 experiments: without, with, with a random program |
|---|---|---|---|---|
| E3.surprise.longecho.0 | longecho | `delay(x0, 1.3)` | 2726 | -1.31, -3.45, -1.95 |
| E3.surprise.longecho.1 | longecho | `delay(x0, 1.61)` | 2901 | -2.11, -3.24, -2.11 |
| E3.surprise.longecho.2 | longecho | `delay(x0, 1.64)` | 2790 | -1.06, -2.61, -1.09 |
| E3.surprise.longecho.3 | longecho | `delay(x0, 1.53)` | 2773 | -0.97, -2.95, -1.13 |
| E3.surprise.longecho.4 | longecho | `delay(x0, 1.81)` | 2781 | -1.03, -2.59, -1.55 |
| E3.surprise.longecho.5 | longecho | `delay(x0, 1.82)` | 2862 | -1.22, -2.26, -1.56 |
| E3.surprise.longecho.6 | longecho | `delay(x0, 2.48)` | 2753 | -1.04, -2.67, -1.19 |
| E3.surprise.longecho.7 | longecho | `delay(x0, 1.57)` | 2786 | -0.97, -3.29, -1.11 |
| E3.surprise.switchyard.0 | switchyard | nothing passed | 1276 | -0.62, -0.62, -0.59 |
| E3.surprise.switchyard.1 | switchyard | nothing passed | 1335 | 0.09, 0.09, 0.08 |
| E3.surprise.switchyard.2 | switchyard | nothing passed | 1258 | -0.11, -0.11, -0.03 |
| E3.surprise.switchyard.3 | switchyard | `(x0 - delay(x1, 0.56))`, `(sq(x0) * (x1 - delay(x1, 0.336)))` | 2877 | 0.13, 0.14, 0.16 |
| E3.surprise.switchyard.4 | switchyard | nothing passed | 1287 | -0.32, -0.32, -0.32 |
| E3.surprise.switchyard.5 | switchyard | nothing passed | 1289 | -0.82, -0.82, -0.82 |
| E3.surprise.tripwire.0 | tripwire | `sq(latch(x0, 0.441, -0.358))`, `(x0 * sq(latch(x1, 0.511, -0.47)))` | 2930 | -0.52, -2.06, -0.40 |
| E3.surprise.tripwire.1 | tripwire | `gate(gt(x0, x1), latch(x0, 0.243, -0.525))`, `(latch(x0, 0.385, -0.454) * x1)` | 2896 | -0.69, -0.67, -0.64 |
| E3.surprise.tripwire.2 | tripwire | `latch(x0, 0.567, -0.144)` | 2843 | -1.02, -1.53, -0.98 |
| E3.surprise.tripwire.3 | tripwire | `abs(latch(x0, 0.387, -0.308))`, `(x0 / abs(latch(x1, 0.387, -0.308)))` | 2945 | 0.38, -1.21, 0.46 |
| E3.surprise.tripwire.4 | tripwire | `latch(x0, 0.593, -0.724)`, `latch(x0, 0.471, -0.576)` | 2955 | -0.33, -1.44, -0.33 |
| E3.surprise.tripwire.5 | tripwire | `latch(x0, 0.421, -0.203)` | 2824 | -0.83, -1.65, -0.82 |
| E3.surprise.tripwire.6 | tripwire | `latch(x0, 0.389, -0.00476)` | 2758 | -0.66, -0.57, -0.73 |
| E3.surprise.tripwire.7 | tripwire | `latch(x0, 0.407, -0.305)` | 2788 | -0.49, -0.80, -0.49 |
| E3.surprise_after_life.longecho.0 | longecho | `delay(x0, 1.28)` | 449519 | -3.39, -3.37, -3.35 |
| E3.surprise_after_life.longecho.1 | longecho | nothing passed | 446762 | -2.84, -2.84, -2.84 |
| E3.surprise_after_life.longecho.2 | longecho | nothing passed | 446852 | -2.46, -2.46, -2.40 |
| E3.surprise_after_life.longecho.3 | longecho | nothing passed | 449509 | -3.19, -3.19, -3.17 |
| E3.surprise_after_life.switchyard.0 | switchyard | nothing passed | 446775 | -0.49, -0.49, -0.48 |
| E3.surprise_after_life.switchyard.1 | switchyard | nothing passed | 446852 | -0.12, -0.12, -0.09 |
| E3.surprise_after_life.switchyard.2 | switchyard | nothing passed | 446801 | 0.07, 0.07, -0.04 |
| E3.surprise_after_life.switchyard.3 | switchyard | `(x0 - delay(x0, 0.409))`, `(leak(x0, 3) * sq(x1))` | 449528 | 0.16, 0.22, 0.08 |
| E3.surprise_after_life.tripwire.0 | tripwire | `latch(x0, 0.474, -0.431)` | 449575 | -0.39, -1.53, -0.28 |
| E3.surprise_after_life.tripwire.1 | tripwire | `sq(latch(x0, 0.339, -0.357))`, `min(leak(x0, 8.48), (delay(x1, 0.854) - x1))` | 449579 | -0.76, -0.61, -0.48 |
| E3.surprise_after_life.tripwire.2 | tripwire | `sin(latch(x0, 0.556, -1.77))` | 449564 | -1.11, -2.14, -1.52 |
| E3.surprise_after_life.tripwire.3 | tripwire | nothing passed | 446857 | 0.18, 0.18, 0.31 |
| E3.surprise_few.2.longecho.0 | longecho | nothing passed | 1399 | -1.31, -1.31, -1.95 |
| E3.surprise_few.2.longecho.1 | longecho | nothing passed | 1319 | -2.11, -2.11, -2.11 |
| E3.surprise_few.2.longecho.2 | longecho | nothing passed | 1349 | -1.06, -1.06, -1.09 |
| E3.surprise_few.2.longecho.3 | longecho | nothing passed | 1343 | -0.97, -0.97, -1.13 |
| E3.surprise_few.2.longecho.4 | longecho | nothing passed | 1296 | -1.03, -1.03, -1.55 |
| E3.surprise_few.2.longecho.5 | longecho | nothing passed | 1248 | -1.22, -1.22, -1.56 |
| E3.surprise_few.2.longecho.6 | longecho | nothing passed | 1284 | -1.04, -1.04, -1.19 |
| E3.surprise_few.2.longecho.7 | longecho | nothing passed | 1316 | -0.97, -0.97, -1.11 |
| E3.surprise_few.2.switchyard.0 | switchyard | nothing passed | 1263 | -0.62, -0.62, -0.59 |
| E3.surprise_few.2.switchyard.1 | switchyard | nothing passed | 1296 | 0.09, 0.09, 0.08 |
| E3.surprise_few.2.switchyard.2 | switchyard | nothing passed | 1277 | -0.11, -0.11, -0.03 |
| E3.surprise_few.2.switchyard.3 | switchyard | nothing passed | 1256 | 0.13, 0.13, 0.09 |
| E3.surprise_few.2.switchyard.4 | switchyard | nothing passed | 1258 | -0.32, -0.32, -0.32 |
| E3.surprise_few.2.switchyard.5 | switchyard | nothing passed | 1307 | -0.82, -0.82, -0.82 |
| E3.surprise_few.2.tripwire.0 | tripwire | nothing passed | 1266 | -0.52, -0.52, -0.40 |
| E3.surprise_few.2.tripwire.1 | tripwire | nothing passed | 1360 | -0.69, -0.69, -0.74 |
| E3.surprise_few.2.tripwire.2 | tripwire | nothing passed | 1364 | -1.02, -1.02, -0.98 |
| E3.surprise_few.2.tripwire.3 | tripwire | nothing passed | 1248 | 0.38, 0.38, 0.36 |
| E3.surprise_few.2.tripwire.4 | tripwire | nothing passed | 1366 | -0.33, -0.33, -0.34 |
| E3.surprise_few.2.tripwire.5 | tripwire | nothing passed | 1278 | -0.83, -0.83, -0.82 |
| E3.surprise_few.2.tripwire.6 | tripwire | nothing passed | 1297 | -0.66, -0.66, -0.73 |
| E3.surprise_few.2.tripwire.7 | tripwire | nothing passed | 1241 | -0.49, -0.49, -0.49 |
| E3.surprise_few.4.longecho.0 | longecho | `delay(x0, 1.25)` | 2755 | -1.31, -3.45, -1.95 |
| E3.surprise_few.4.longecho.1 | longecho | `delay(x0, 1.76)`, `delay(x0, 1.84)` | 2831 | -2.11, -3.19, -1.81 |
| E3.surprise_few.4.longecho.2 | longecho | `delay(x0, 1.52)` | 2895 | -1.06, -2.58, -1.09 |
| E3.surprise_few.4.longecho.3 | longecho | nothing passed | 1385 | -0.97, -0.97, -1.13 |
| E3.surprise_few.4.longecho.4 | longecho | `delay(x0, 1.67)` | 2828 | -1.03, -2.69, -1.55 |
| E3.surprise_few.4.longecho.5 | longecho | nothing passed | 1381 | -1.22, -1.22, -1.56 |
| E3.surprise_few.4.longecho.6 | longecho | nothing passed | 1262 | -1.04, -1.04, -1.19 |
| E3.surprise_few.4.longecho.7 | longecho | nothing passed | 1402 | -0.97, -0.97, -1.11 |
| E3.surprise_few.4.switchyard.0 | switchyard | nothing passed | 1322 | -0.62, -0.62, -0.59 |
| E3.surprise_few.4.switchyard.1 | switchyard | nothing passed | 1291 | 0.09, 0.09, 0.08 |
| E3.surprise_few.4.switchyard.2 | switchyard | nothing passed | 1300 | -0.11, -0.11, -0.03 |
| E3.surprise_few.4.switchyard.3 | switchyard | nothing passed | 1241 | 0.13, 0.13, 0.09 |
| E3.surprise_few.4.switchyard.4 | switchyard | nothing passed | 1363 | -0.32, -0.32, -0.32 |
| E3.surprise_few.4.switchyard.5 | switchyard | nothing passed | 1303 | -0.82, -0.82, -0.82 |
| E3.surprise_few.4.tripwire.0 | tripwire | nothing passed | 1245 | -0.52, -0.52, -0.40 |
| E3.surprise_few.4.tripwire.1 | tripwire | `(latch(x0, 0.29, -0.398) * x1)` | 2825 | -0.69, -0.82, -0.74 |
| E3.surprise_few.4.tripwire.2 | tripwire | `sign((x0 + x1))` | 2761 | -1.02, -0.97, -0.98 |
| E3.surprise_few.4.tripwire.3 | tripwire | `latch(x0, 0.39, -0.303)`, `(x0 / latch(x1, 0.39, -0.303))` | 2871 | 0.38, -1.36, 0.46 |
| E3.surprise_few.4.tripwire.4 | tripwire | nothing passed | 1204 | -0.33, -0.33, -0.34 |
| E3.surprise_few.4.tripwire.5 | tripwire | nothing passed | 1337 | -0.83, -0.83, -0.82 |
| E3.surprise_few.4.tripwire.6 | tripwire | nothing passed | 1286 | -0.66, -0.66, -0.73 |
| E3.surprise_few.4.tripwire.7 | tripwire | nothing passed | 1292 | -0.49, -0.49, -0.49 |
| E3.surprise_grown.longecho.0 | longecho | `delay(x0, 1.3)` | 2826 | -1.35, -2.73, -1.69 |
| E3.surprise_grown.longecho.1 | longecho | `delay(x0, 1.61)` | 2876 | -1.93, -2.37, -1.93 |
| E3.surprise_grown.longecho.2 | longecho | `delay(x0, 1.64)` | 2890 | -1.47, -2.03, -1.59 |
| E3.surprise_grown.longecho.3 | longecho | `delay(x0, 1.58)` | 2771 | -1.27, -2.97, -1.29 |
| E3.surprise_grown.longecho.4 | longecho | `delay(x0, 1.81)` | 2831 | -1.43, -2.10, -1.61 |
| E3.surprise_grown.longecho.5 | longecho | `delay(x0, 1.82)` | 2862 | -1.12, -2.41, -1.12 |
| E3.surprise_grown.longecho.6 | longecho | `delay(x0, 2.02)` | 2747 | -1.09, -1.51, -1.00 |
| E3.surprise_grown.longecho.7 | longecho | `(delay(x0, 1.59) + x1)` | 2927 | -1.05, -0.92, -1.09 |
| E3.surprise_grown.switchyard.0 | switchyard | nothing passed | 1351 | -0.09, -0.09, -0.19 |
| E3.surprise_grown.switchyard.1 | switchyard | `((cos(x0) * x1) * x0)`, `(relu(x0) * x1)` | 2799 | 0.13, 0.07, 0.21 |
| E3.surprise_grown.switchyard.2 | switchyard | `(relu(x0) * x1)` | 2722 | -0.02, -0.15, -0.07 |
| E3.surprise_grown.switchyard.3 | switchyard | `(log(x0) * x1)`, `((-1.04 * x0) * (log(x0) * x1))` | 2737 | -0.12, -0.08, -0.16 |
| E3.surprise_grown.switchyard.4 | switchyard | `(x0 * sqrt(x1))` | 2834 | -0.19, -0.10, -0.19 |
| E3.surprise_grown.switchyard.5 | switchyard | nothing passed | 1289 | -0.31, -0.31, -0.31 |
| E3.surprise_grown.tripwire.0 | tripwire | `sq(latch(x0, 0.441, -0.358))`, `sq(latch(x0, 0.578, -0.358))` | 2930 | -0.49, -1.93, -0.49 |
| E3.surprise_grown.tripwire.1 | tripwire | `(latch(x0, 0.299, 0.0682) * x1)`, `latch(x0, 0.411, -0.508)` | 2882 | -1.43, -1.64, -1.26 |
| E3.surprise_grown.tripwire.2 | tripwire | `max(latch(x0, 0.539, -0.662), x1)` | 2903 | -1.11, -1.63, -1.12 |
| E3.surprise_grown.tripwire.3 | tripwire | nothing passed | 1416 | 0.08, 0.08, 0.10 |
| E3.surprise_grown.tripwire.4 | tripwire | `(latch(x0, 0.479, -0.701) * x1)`, `(cos(x0) * latch(x1, 0.495, -0.661))` | 2987 | -0.40, -0.45, -0.49 |
| E3.surprise_grown.tripwire.5 | tripwire | `latch(x0, 0.418, -0.207)` | 2847 | -0.77, -1.46, -0.87 |
| E3.surprise_grown.tripwire.6 | tripwire | `latch(x0, 0.432, -0.00859)` | 2790 | -0.74, -0.57, -0.74 |
| E3.surprise_grown.tripwire.7 | tripwire | `latch(x0, 0.407, -0.305)`, `(x0 / latch(x1, 0.407, -0.305))` | 2888 | -0.52, -0.71, -0.52 |
| E3.surprise_later.longecho.0 | longecho | `delay(x0, 1.3)` | 2726 | -1.35, -3.57, -2.12 |
| E3.surprise_later.longecho.1 | longecho | `delay(x0, 1.61)` | 2826 | -1.96, -3.07, -1.96 |
| E3.surprise_later.longecho.2 | longecho | `delay(x0, 1.64)` | 2815 | -1.47, -2.53, -1.60 |
| E3.surprise_later.longecho.3 | longecho | `delay(x0, 1.58)` | 2771 | -1.29, -3.39, -1.13 |
| E3.surprise_later.longecho.4 | longecho | `delay(x0, 1.81)` | 2806 | -1.43, -2.14, -1.62 |
| E3.surprise_later.longecho.5 | longecho | `delay(x0, 1.82)` | 2837 | -1.12, -2.60, -2.01 |
| E3.surprise_later.longecho.6 | longecho | `delay(x0, 2.02)` | 2847 | -1.10, -2.45, -1.19 |
| E3.surprise_later.longecho.7 | longecho | `(delay(x0, 1.59) + x1)` | 2902 | -1.07, -2.81, -1.10 |
| E3.surprise_later.switchyard.0 | switchyard | nothing passed | 1276 | -0.55, -0.55, -0.65 |
| E3.surprise_later.switchyard.1 | switchyard | `((cos(x0) * x1) * x0)`, `(relu(x0) * x1)` | 2799 | 0.17, -0.13, 0.17 |
| E3.surprise_later.switchyard.2 | switchyard | `((relu(x0) * x1) * x0)`, `(gate(gt(x0, -0.131), x1) - cos(x0))` | 2768 | -0.08, -0.21, -0.22 |
| E3.surprise_later.switchyard.3 | switchyard | `(log(x0) * x1)`, `((log(x0) * x0) * x1)` | 2737 | 0.00, -0.13, 0.00 |
| E3.surprise_later.switchyard.4 | switchyard | `(x0 * sqrt(x1))` | 2759 | -0.29, -0.25, -0.29 |
| E3.surprise_later.switchyard.5 | switchyard | nothing passed | 1289 | -0.95, -0.95, -0.95 |
| E3.surprise_later.tripwire.0 | tripwire | `sq(latch(x0, 0.441, -0.358))`, `sq(latch(x0, 0.578, -0.358))` | 2930 | -0.56, -2.07, -0.59 |
| E3.surprise_later.tripwire.1 | tripwire | `(latch(x0, 0.299, 0.0682) * x1)`, `latch(x0, 0.411, -0.508)` | 2882 | -1.40, -1.48, -1.23 |
| E3.surprise_later.tripwire.2 | tripwire | `max(latch(x0, 0.539, -0.662), x1)`, `max(latch(x0, 0.539, -0.662), min(gate(gt(x0, x1), x0), x1))` | 2903 | -1.15, -1.88, -1.17 |
| E3.surprise_later.tripwire.3 | tripwire | nothing passed | 1416 | 0.06, 0.06, 0.06 |
| E3.surprise_later.tripwire.4 | tripwire | `(latch(x0, 0.479, -0.701) * x1)`, `(cos(x0) * latch(x1, 0.479, -0.701))` | 2987 | -0.41, -1.15, -0.52 |
| E3.surprise_later.tripwire.5 | tripwire | `latch(x0, 0.418, -0.207)` | 2822 | -0.82, -1.80, -0.92 |
| E3.surprise_later.tripwire.6 | tripwire | `latch(x0, 0.432, -0.00859)` | 2790 | -0.74, -0.73, -0.74 |
| E3.surprise_later.tripwire.7 | tripwire | `latch(x0, 0.407, -0.305)`, `(x0 / latch(x1, 0.407, -0.305))` | 2888 | -0.55, -0.81, -0.52 |
| C3.adaptive.0 | adaptive | nothing passed | 1290 | -3.55, -3.55, -3.59 |
| C3.adaptive.1 | adaptive | nothing passed | 1343 | -2.60, -2.60, -2.38 |
| C3.bingham.0 | bingham | nothing passed | 1311 | -1.22, -1.22, -1.26 |
| C3.bingham.1 | bingham | nothing passed | 1273 | -0.83, -0.83, -1.51 |
| C3.clinic.0 | clinic | nothing passed | 1300 | -1.57, -1.57, -1.57 |
| C3.clinic.1 | clinic | nothing passed | 1275 | -2.21, -2.21, -2.22 |
| C3.confidence.0 | confidence | nothing passed | 1313 | 0.61, 0.61, 0.62 |
| C3.confidence.1 | confidence | nothing passed | 1355 | 0.19, 0.19, 0.33 |
| C3.crossgate.0 | crossgate | nothing passed | 1363 | -3.03, -3.03, -3.06 |
| C3.crossgate.1 | crossgate | nothing passed | 1250 | -2.82, -2.82, -2.66 |
| C3.crossgate.2 | crossgate | nothing passed | 1282 | -2.53, -2.53, -2.53 |
| C3.crossgate.3 | crossgate | nothing passed | 1293 | -2.74, -2.74, -2.66 |
| C3.crossgate.4 | crossgate | nothing passed | 1401 | -2.73, -2.73, -2.78 |
| C3.crossgate.5 | crossgate | nothing passed | 1249 | -2.30, -2.30, -2.03 |
| C3.crossgate.6 | crossgate | nothing passed | 1315 | -0.44, -0.44, -0.43 |
| C3.crossgate.7 | crossgate | nothing passed | 1295 | -2.80, -2.80, -2.72 |
| C3.crucible_scm_delay.0 | crucible_scm_delay | `(delay(x0, 3.8) / if(gt(0.397, x1), x0, x1))` | 2861 | 0.04, 0.09, -0.00 |
| C3.crucible_scm_delay.1 | crucible_scm_delay | nothing passed | 1311 | 0.06, 0.06, 0.06 |
| C3.crucible_scm_delay_gate.0 | crucible_scm_delay_gate | `sqrt((x0 / x1))` | 2746 | -0.97, -0.96, -0.91 |
| C3.crucible_scm_delay_gate.1 | crucible_scm_delay_gate | nothing passed | 1284 | -0.33, -0.33, -0.35 |
| C3.epidemic.0 | epidemic | nothing passed | 1298 | -3.57, -3.57, -3.60 |
| C3.epidemic.1 | epidemic | nothing passed | 1277 | -3.17, -3.17, -3.17 |
| C3.glycolysis.0 | glycolysis | nothing passed | 1261 | 0.48, 0.48, 0.70 |
| C3.glycolysis.1 | glycolysis | nothing passed | 1271 | -0.32, -0.32, -0.88 |
| C3.highwater.0 | highwater | `peak(log(x0))` | 2764 | -0.74, -1.04, -0.69 |
| C3.highwater.1 | highwater | `peak(sq(x0))` | 2678 | -2.20, -3.21, -2.14 |
| C3.highwater.2 | highwater | nothing passed | 1281 | -0.75, -0.75, -0.79 |
| C3.highwater.3 | highwater | nothing passed | 1248 | -1.54, -1.54, -1.69 |
| C3.highwater.4 | highwater | `peak(sqrt(x0))` | 2649 | -1.81, -2.32, -1.87 |
| C3.highwater.5 | highwater | `peak(abs(x0))` | 2672 | -1.00, -1.90, -1.10 |
| C3.highwater.6 | highwater | `peak(abs(x0))` | 2723 | -1.07, -2.05, -1.05 |
| C3.highwater.7 | highwater | `peak(sqrt(x0))` | 2807 | -1.18, -1.71, -1.18 |
| C3.lateproduct.0 | lateproduct | `delay(x0, 1.18)` | 2769 | -1.09, -1.97, -0.93 |
| C3.lateproduct.1 | lateproduct | `(delay(x0, 1.76) / (-1.58 + x1))`, `leak((x0 * x1), 3.11)` | 3051 | -2.51, -2.50, -2.46 |
| C3.lateproduct.2 | lateproduct | `min(0.262, delay(x0, 1.08))` | 2891 | -2.13, -2.41, -2.39 |
| C3.lateproduct.3 | lateproduct | `delay((x0 - (x0 * x1)), 0.906)` | 2917 | -1.68, -0.77, -1.49 |
| C3.lateproduct.4 | lateproduct | `delay(x0, 0.887)` | 2891 | -0.94, -1.69, -1.35 |
| C3.lateproduct.5 | lateproduct | nothing passed | 1355 | -1.20, -1.20, -1.23 |
| C3.lateproduct.6 | lateproduct | `delay((x0 - x1), 0.633)` | 2887 | -1.26, -1.39, -1.22 |
| C3.lateproduct.7 | lateproduct | `delay(x0, 0.87)` | 2736 | -1.59, -1.92, -1.54 |
| C3.leader.0 | leader | nothing passed | 1265 | -0.88, -0.88, -0.41 |
| C3.leader.1 | leader | nothing passed | 1260 | -2.30, -2.30, -2.32 |
| C3.liebig.0 | liebig | nothing passed | 1274 | -2.40, -2.40, -2.35 |
| C3.liebig.1 | liebig | nothing passed | 1331 | -2.04, -2.04, -1.76 |
| C3.old_budget.0 | old_budget | nothing passed | 1261 | -3.72, -3.72, -3.70 |
| C3.old_budget.1 | old_budget | nothing passed | 1277 | -3.37, -3.37, -3.19 |
| C3.old_gyro.0 | old_gyro | nothing passed | 1368 | -1.30, -1.30, -1.27 |
| C3.old_gyro.1 | old_gyro | nothing passed | 1216 | -1.25, -1.25, -1.27 |
| C3.old_thermal.0 | old_thermal | nothing passed | 1283 | -1.99, -1.99, -2.02 |
| C3.old_thermal.1 | old_thermal | nothing passed | 1307 | -3.45, -3.45, -3.31 |
| C3.pendulum2.0 | pendulum2 | nothing passed | 1323 | -0.03, -0.03, -0.03 |
| C3.pendulum2.1 | pendulum2 | `if(gt(x0, x1), 0.983, x1)` | 2918 | -0.24, -0.23, -0.15 |
| C3.phases.0 | phases | nothing passed | 1285 | -0.95, -0.95, -1.20 |
| C3.phases.1 | phases | nothing passed | 1326 | 0.21, 0.21, 0.12 |
| C3.queues.0 | queues | nothing passed | 1292 | -2.79, -2.79, -2.78 |
| C3.queues.1 | queues | nothing passed | 1275 | -2.09, -2.09, -2.09 |
| C3.ratio.0 | ratio | nothing passed | 1269 | -2.50, -2.50, -2.52 |
| C3.ratio.1 | ratio | nothing passed | 1254 | -2.75, -2.75, -2.72 |
| C3.routes.0 | routes | nothing passed | 1303 | -4.00, -4.00, -4.00 |
| C3.routes.1 | routes | nothing passed | 1291 | -3.89, -3.89, -3.75 |
| C3.scar.0 | scar | `peak(abs(x0))` | 2677 | -1.68, -2.39, -1.36 |
| C3.scar.1 | scar | `peak(log(x0))` | 2622 | -1.46, -2.24, -1.59 |
| C3.settling.0 | settling | `min(exp(x0), sign(x1))` | 2783 | 0.21, -0.22, 0.09 |
| C3.settling.1 | settling | `log(gate(gt(x0, x1), x0))` | 2774 | -0.06, -0.07, 0.03 |
| C3.turbulence.0 | turbulence | nothing passed | 1301 | -2.86, -2.86, -2.75 |
| C3.turbulence.1 | turbulence | nothing passed | 1298 | -2.03, -2.03, -1.90 |
| C3g.crossgate.0 | crossgate | nothing passed | 1388 | -3.22, -3.22, -3.15 |
| C3g.crossgate.1 | crossgate | nothing passed | 1325 | -2.67, -2.67, -2.74 |
| C3g.crossgate.2 | crossgate | nothing passed | 1382 | -2.43, -2.43, -2.57 |
| C3g.crossgate.3 | crossgate | nothing passed | 1393 | -2.85, -2.85, -2.88 |
| C3g.crossgate.4 | crossgate | nothing passed | 1401 | -2.54, -2.54, -2.65 |
| C3g.crossgate.5 | crossgate | nothing passed | 1274 | -2.21, -2.21, -2.32 |
| C3g.crossgate.6 | crossgate | nothing passed | 1265 | -0.48, -0.48, -0.48 |
| C3g.crossgate.7 | crossgate | nothing passed | 1320 | -2.76, -2.76, -2.80 |
| C3g.highwater.0 | highwater | `peak(log(x0))`, `peak(sq(x0))` | 2689 | -0.88, -2.01, -0.88 |
| C3g.highwater.1 | highwater | `peak(sq(x0))`, `(peak(sq(x0)) * x1)` | 2653 | -2.31, -3.23, -2.31 |
| C3g.highwater.2 | highwater | `peak(abs(x0))`, `(peak(abs(x0)) * x1)` | 2635 | -1.06, -2.44, -0.94 |
| C3g.highwater.3 | highwater | `peak(sq(x0))` | 2691 | -1.52, -1.44, -1.52 |
| C3g.highwater.4 | highwater | `peak(sq(x0))` | 2673 | -1.83, -2.52, -1.80 |
| C3g.highwater.5 | highwater | `peak(abs(x0))`, `(peak(abs(x0)) * x1)` | 2672 | -1.53, -2.92, -1.61 |
| C3g.highwater.6 | highwater | `peak(abs(x0))` | 2723 | -1.10, -1.69, -1.09 |
| C3g.highwater.7 | highwater | `peak(abs(x0))` | 2727 | -1.45, -2.16, -1.45 |
| C3g.lateproduct.0 | lateproduct | `delay(x0, 1.3)`, `delay((x0 * x1), 1.34)` | 2870 | -1.61, -2.44, -1.29 |
| C3g.lateproduct.1 | lateproduct | `delay(x0, 1.77)`, `delay((x0 * x1), 1.81)` | 2933 | -2.20, -2.03, -2.20 |
| C3g.lateproduct.2 | lateproduct | `min(0.229, delay(x0, 0.846))` | 2889 | -2.34, -2.38, -2.37 |
| C3g.lateproduct.3 | lateproduct | `delay(x0, 1.18)`, `(delay(x0, 1.18) * delay(x1, 1.18))` | 2921 | -1.68, -3.36, -1.71 |
| C3g.lateproduct.4 | lateproduct | `delay((2 * x0), 1.03)` | 2924 | -1.40, -1.15, -0.82 |
| C3g.lateproduct.5 | lateproduct | nothing passed | 1355 | -1.68, -1.68, -1.66 |
| C3g.lateproduct.6 | lateproduct | nothing passed | 1368 | -1.13, -1.13, -1.11 |
| C3g.lateproduct.7 | lateproduct | nothing passed | 1356 | -1.31, -1.31, -1.33 |
| C3h.crossgate.0 | crossgate | nothing passed | 1338 | -3.22, -3.22, -3.15 |
| C3h.crossgate.1 | crossgate | nothing passed | 1325 | -2.70, -2.70, -2.23 |
| C3h.crossgate.2 | crossgate | nothing passed | 1382 | -2.43, -2.43, -2.57 |
| C3h.crossgate.3 | crossgate | nothing passed | 1393 | -2.82, -2.82, -2.77 |
| C3h.crossgate.4 | crossgate | nothing passed | 1401 | -2.53, -2.53, -2.55 |
| C3h.crossgate.5 | crossgate | nothing passed | 1274 | -2.71, -2.71, -2.75 |
| C3h.crossgate.6 | crossgate | nothing passed | 1340 | -0.48, -0.48, -0.48 |
| C3h.crossgate.7 | crossgate | nothing passed | 1345 | -2.70, -2.70, -2.71 |
| C3h.highwater.0 | highwater | `peak(log(x0))` | 2739 | -0.89, -0.92, -0.83 |
| C3h.highwater.1 | highwater | `peak(sq(x0))` | 2653 | -2.31, -2.90, -2.33 |
| C3h.highwater.2 | highwater | `peak(abs(x0))`, `(peak(abs(x0)) * x1)` | 2635 | -1.06, -2.45, -0.88 |
| C3h.highwater.3 | highwater | `peak(sq(x0))`, `peak(sqrt(x0))` | 2641 | -1.51, -1.74, -1.51 |
| C3h.highwater.4 | highwater | `peak(sq(x0))` | 2723 | -1.74, -2.42, -1.74 |
| C3h.highwater.5 | highwater | `peak(abs(x0))` | 2672 | -1.49, -2.41, -1.47 |
| C3h.highwater.6 | highwater | `peak(abs(x0))` | 2748 | -1.07, -1.63, -1.06 |
| C3h.highwater.7 | highwater | `peak(abs(x0))` | 2702 | -1.45, -2.02, -1.45 |
| C3h.lateproduct.0 | lateproduct | `delay(x0, 1.3)` | 2770 | -1.37, -2.08, -1.36 |
| C3h.lateproduct.1 | lateproduct | `delay(x0, 1.77)`, `(delay(x0, 2.45) * x1)` | 2933 | -2.20, -2.30, -2.20 |
| C3h.lateproduct.2 | lateproduct | `min(0.229, delay(x0, 0.846))` | 2889 | -2.34, -2.42, -2.37 |
| C3h.lateproduct.3 | lateproduct | `delay(x0, 1.15)` | 2845 | -1.68, -1.99, -1.47 |
| C3h.lateproduct.4 | lateproduct | `delay((2 * x0), 1.03)` | 2924 | -1.41, -1.23, -1.38 |
| C3h.lateproduct.5 | lateproduct | nothing passed | 1355 | -1.65, -1.65, -1.65 |
| C3h.lateproduct.6 | lateproduct | nothing passed | 1368 | -1.13, -1.13, -1.03 |
| C3h.lateproduct.7 | lateproduct | nothing passed | 1356 | -1.21, -1.21, -1.08 |

## Edits of learners

Every line is one search. `kept` were adopted because practice improved; the gain is measured on worlds the search never saw.

- E8.trial.evolve.echo.0, replicate 0: tried 85, kept 1, gain -0.177: weigh := `tanh(x1)`
- E8.trial.evolve.echo.1, replicate 1: tried 104, kept 3, gain +0.015: unit := `max(2, x0)`; unit := `max(2.67, x0)`; unit := `max(2.67, (-1 * x2))`
- E8.trial.evolve.echo.2, replicate 2: tried 68, kept 2, gain -0.027: weigh := `2.37`; weigh := `4`
- E8.trial.evolve.echo.3, replicate 3: tried 110, kept 1, gain -0.022: weigh := `(1 - (-1 * x0))`
- E8.trial.evolve.fast.0, replicate 0: tried 84, kept 3, gain +0.247: write := `(0.117 * (x0 * x1))`; sense := `max(0, sin(x0))`; write := `(0.0968 * (x0 * x1))`
- E8.trial.evolve.fast.1, replicate 1: tried 92, kept 2, gain -0.022: write := `(0.175 * (x0 * x1))`; write := `min(if(gt(x1, x2), x5, x3), (0.175 * (x0 * x1)))`
- E8.trial.evolve.fast.2, replicate 2: tried 97, kept 2, gain +0.037: write := `(0.182 * (x0 * x1))`; write := `(0.192 * (x0 * x1))`
- E8.trial.evolve.fast.3, replicate 3: tried 62, kept 4, gain +0.159: sense := `x1`; write := `(0.105 * (x0 * x1))`; sense := `(1.71 * x1)`; write := `(-0.0001 + (0.105 * (x0 * x1)))`
- E8.trial.evolve.tracer.0, replicate 0: tried 70, kept 4, gain +0.013: trace := `-0.0438`; weigh := `9`; weigh := `4.19`; bound := `(0.962 * x0)`
- E8.trial.evolve.tracer.1, replicate 1: tried 126, kept 2, gain -0.013: weigh := `(1 / tanh(x0))`; weigh := `((1 / tanh(x0)) / abs(x2))`
- E8.trial.evolve.tracer.2, replicate 2: tried 119, kept 3, gain -0.124: weigh := `(1 / relu(x2))`; weigh := `((1 / relu(x2)) + min(x0, x2))`; weigh := `(((1 / relu(x2)) + min(x0, x2)) - (1 / x1))`
- E8.trial.evolve.tracer.3, replicate 3: tried 98, kept 3, gain +0.022: weigh := `1`; weigh := `1.47`; weigh := `1.84`
- E8.trial.evolve.training.0, replicate 0: tried 87, kept 3, gain -0.259: pace := `1.61`; pace := `3.5`; pace := `16`
- E8.trial.evolve.training.1, replicate 1: tried 58, kept 3, gain +0.272: update := `(-2.39 * x0)`; update := `(-4.19 * x0)`; update := `(-4.39 * x0)`
- E8.trial.evolve.training.2, replicate 2: tried 54, kept 4, gain +0.293: update := `(-1.9 * x0)`; update := `(-3.1 * x0)`; pace := `1.95`; update := `(-1.62 * x0)`
- E8.trial.evolve.training.3, replicate 3: tried 68, kept 4, gain -0.055: pace := `(1 - (-1 + x0))`; update := `(-1.12 * x0)`; pace := `(1 - (-1.93 + x0))`; pace := `(1 - (-2.7 + x0))`
- E8.trial.evolve.training_res.0, replicate 0: tried 43, kept 4, gain +0.180: pace := `1.31`; update := `(-2.86 * x0)`; update := `(-4.59 * x0)`; pace := `1.52`
- E8.trial.evolve.training_res.1, replicate 1: tried 29, kept 2, gain +0.143: update := `(-1.84 * x0)`; pace := `(1 - (-2 * x1))`
- E8.trial.evolve.training_res.2, replicate 2: tried 30, kept 4, gain +0.760: update := `min(1, (-1 * x0))`; update := `min(1, (-1 * (x0 + x1)))`; update := `min(1, (-2.07 * (x0 + x1)))`; pace := `2.47`
- E8.trial.evolve.training_res.3, replicate 3: tried 54, kept 2, gain +0.652: update := `(-1.99 * x0)`; pace := `(1 - log(x0))`
- E8.trial.improver.echo.0, replicate 0: tried 84, kept 0, gain +0.000: nothing
- E8.trial.improver.echo.1, replicate 1: tried 126, kept 1, gain +0.015: unit := `exp(x2)`
- E8.trial.improver.echo.2, replicate 2: tried 65, kept 3, gain -0.023: weigh := `1.02`; weigh := `2.07`; weigh := `3.6`
- E8.trial.improver.echo.3, replicate 3: tried 111, kept 3, gain -0.057: unit := `(0.566 * x0)`; unit := `min((0.566 * x0), tanh(x2))`; unit := `min((0.426 * x0), tanh(x2))`
- E8.trial.improver.fast.0, replicate 0: tried 83, kept 4, gain +0.256: write := `(0.103 * (x0 * x1))`; sense := `(-1 * x1)`; write := `(0.087 * (x0 * x1))`; sense := `x1`
- E8.trial.improver.fast.1, replicate 1: tried 85, kept 4, gain +0.366: sense := `(-1 * x1)`; sense := `x1`; sense := `sin((x1 - x0))`; write := `(0.121 * (x0 * x1))`
- E8.trial.improver.fast.2, replicate 2: tried 64, kept 5, gain +0.221: sense := `min(0, sin(x0))`; sense := `min(0.353, sin(x0))`; sense := `min(0.353, relu(x0))`; sense := `min(x0, x1)`; sense := `min((1.5 + x0), x1)`
- E8.trial.improver.fast.3, replicate 3: tried 48, kept 4, gain +0.347: sense := `min(exp(x0), x1)`; sense := `(1.78 * min(exp(x0), x1))`; write := `(0.0715 * (x0 * x1))`; sense := `(1.95 * min(exp(x0), x1))`
- E8.trial.improver.hybrid.0, replicate 0: tried 30, kept 1, gain +0.053: trust := `(-0.881 * (x0 * x2))`
- E8.trial.improver.hybrid.1, replicate 1: tried 45, kept 2, gain +0.230: odds := `((x3 + (log(((0.3 + x0) / (6 + x1))) - (0.428 * x2))) - (0.5 * x4))`; score := `(abs(x4) * (x2 + (x0 - (0.5 * log(x1)))))`
- E8.trial.improver.hybrid.2, replicate 2: tried 34, kept 2, gain +0.410: odds := `(x3 + (log(((0.3 + x0) / (6 + x1))) - (0.15 * x2)))`; odds := `((x3 + (log(((0.3 + x0) / (6 + x1))) - (0.15 * x2))) - (2 * x1))`
- E8.trial.improver.hybrid.3, replicate 3: tried 44, kept 1, gain +0.308: odds := `(((x3 + (log(((0.3 + x0) / (6 + x1))) - (0.15 * x2))) - (0.5 * x4)) - x1)`
- E8.trial.improver.programs.0, replicate 0: tried 15, kept 1, gain -0.038: score := `((x2 + (x0 - (0.5 * log(x1)))) + sin(x1))`
- E8.trial.improver.programs.1, replicate 1: tried 35, kept 1, gain -0.065: score := `(-1 * x1)`
- E8.trial.improver.programs.2, replicate 2: tried 21, kept 0, gain +0.000: nothing
- E8.trial.improver.programs.3, replicate 3: tried 32, kept 1, gain -0.045: score := `(x2 + (x0 - sin((0.5 * log(x1)))))`
- E8.trial.improver.tracer.0, replicate 0: tried 66, kept 3, gain -0.018: trace := `x0`; trace := `(x0 / sqrt(x0))`; weigh := `1.22`
- E8.trial.improver.tracer.1, replicate 1: tried 110, kept 1, gain +0.011: trace := `tanh(x0)`
- E8.trial.improver.tracer.2, replicate 2: tried 90, kept 2, gain -0.041: trace := `leak(x0, 0.803)`; trace := `leak(x0, 0.569)`
- E8.trial.improver.tracer.3, replicate 3: tried 70, kept 2, gain -0.070: trace := `sin(x0)`; trace := `(abs(x0) / inv(x0))`
- E8.trial.improver.training.0, replicate 0: tried 51, kept 3, gain -0.411: pace := `sqrt(x0)`; pace := `(sqrt(x0) - tanh(x0))`; pace := `(1.19 * (sqrt(x0) - tanh(x0)))`
- E8.trial.improver.training.1, replicate 1: tried 57, kept 4, gain +0.258: pace := `(1 + sin(x0))`; pace := `(1.57 + sin(x0))`; update := `(-1.58 * x0)`; update := `(-2.13 * x0)`
- E8.trial.improver.training.2, replicate 2: tried 68, kept 4, gain +0.108: pace := `1.3`; pace := `2.38`; pace := `2.97`; update := `(-1.34 * x0)`
- E8.trial.improver.training.3, replicate 3: tried 58, kept 3, gain +0.099: pace := `2.16`; pace := `3.19`; pace := `3.33`
- E8.trial.improver.training_res.0, replicate 0: tried 41, kept 2, gain +0.223: pace := `4.24`; update := `(-1.47 * x0)`
- E8.trial.improver.training_res.1, replicate 1: tried 54, kept 3, gain +0.214: pace := `1.78`; pace := `2.79`; pace := `3.32`
- E8.trial.improver.training_res.2, replicate 2: tried 36, kept 2, gain +0.531: pace := `2.87`; pace := `6.09`
- E8.trial.improver.training_res.3, replicate 3: tried 44, kept 2, gain +0.122: pace := `1.22`; pace := `1.43`
- E8.trial.menu.echo.0, replicate 0: tried 54, kept 1, gain -0.177: weigh := `tanh(x1)`
- E8.trial.menu.echo.1, replicate 1: tried 68, kept 2, gain +0.013: unit := `3`; unit := `0`
- E8.trial.menu.echo.2, replicate 2: tried 70, kept 2, gain -0.011: unit := `(-1 * x0)`; weigh := `3`
- E8.trial.menu.echo.3, replicate 3: tried 70, kept 1, gain -0.001: weigh := `3`
- E8.trial.menu.fast.0, replicate 0: tried 47, kept 1, gain +0.233: sense := `tanh(x1)`
- E8.trial.menu.fast.1, replicate 1: tried 47, kept 2, gain +0.127: sense := `tanh(x1)`; sense := `x1`
- E8.trial.menu.fast.2, replicate 2: tried 47, kept 3, gain +0.215: sense := `tanh(x1)`; sense := `(-1 * x1)`; sense := `x1`
- E8.trial.menu.fast.3, replicate 3: tried 47, kept 3, gain +0.231: sense := `(-1 * x0)`; sense := `(-1 * x1)`; sense := `x1`
- E8.trial.menu.tracer.0, replicate 0: tried 60, kept 3, gain +0.048: trace := `tanh(x0)`; weigh := `x1`; weigh := `1`
- E8.trial.menu.tracer.1, replicate 1: tried 59, kept 1, gain +0.011: trace := `tanh(x0)`
- E8.trial.menu.tracer.2, replicate 2: tried 60, kept 2, gain -0.163: trace := `tanh(x0)`; weigh := `tanh(x1)`
- E8.trial.menu.tracer.3, replicate 3: tried 60, kept 2, gain +0.050: trace := `tanh(x0)`; weigh := `3`
- E8.trial.menu.training.0, replicate 0: tried 47, kept 4, gain +0.910: update := `(-1 * (x0 + x1))`; pace := `(0.5 * x0)`; update := `(-1 * sign(x0))`; pace := `inv((1 + abs(x0)))`
- E8.trial.menu.training.1, replicate 1: tried 47, kept 2, gain +1.229: update := `(-1 * sign(x0))`; pace := `inv((1 + abs(x0)))`
- E8.trial.menu.training.2, replicate 2: tried 46, kept 1, gain +0.263: pace := `3`
- E8.trial.menu.training.3, replicate 3: tried 47, kept 3, gain +0.097: pace := `3`; update := `(-1 * x1)`; update := `(-1 * (x0 + x1))`
- E8.trial.menu.training_res.0, replicate 0: tried 44, kept 2, gain +0.201: update := `(-1 * (x0 / (0.1 + abs(x1))))`; pace := `exp((-1 * x0))`
- E8.trial.menu.training_res.1, replicate 1: tried 42, kept 2, gain +0.337: update := `(-1 * (x0 + x1))`; pace := `3`
- E8.trial.menu.training_res.2, replicate 2: tried 47, kept 3, gain +0.630: pace := `3`; update := `(-1 * x1)`; update := `(-1 * (x0 + x1))`
- E8.trial.menu.training_res.3, replicate 3: tried 37, kept 2, gain +0.577: update := `(-1 * sign(x0))`; pace := `exp((-1 * x1))`
- E8.trial.shuffled.echo.0, replicate 0: tried 132, kept 5, gain -1.847: bound := `(2.25 * x0)`; bound := `(2.25 * sign(x0))`; bound := `(2.25 * (sign(x0) * sq(x0)))`; bound := `(2.25 * gate(gt(3, x2), sqrt(abs(x0))))`; bound := `(2.25 * gate(gt(-3.09, x2), sqrt(abs(x0))))`
- E8.trial.shuffled.echo.1, replicate 1: tried 87, kept 5, gain -3.515: bound := `1`; bound := `relu(x0)`; bound := `cos((3.33 * x2))`; bound := `(max(x0, x1) * x0)`; bound := `gate(gt(x2, x1), -3)`
- E8.trial.shuffled.echo.2, replicate 2: tried 135, kept 5, gain -3.617: bound := `max(x0, sign(x2))`; bound := `max(-0.3, x0)`; bound := `max(-0.3, log(x0))`; bound := `min(x0, x2)`; bound := `min(-1, x0)`
- E8.trial.shuffled.echo.3, replicate 3: tried 116, kept 10, gain -2.082: weigh := `inv(x2)`; unit := `sq((2 / x2))`; weigh := `tanh(sqrt(x2))`; weigh := `log((x2 / x1))`; weigh := `min(x1, x2)`; weigh := `abs(gate(gt(-1.5, x1), x1))`; weigh := `max(x0, sign(x0))`; weigh := `gate(gt(x2, x1), 0.5)`; weigh := `gate(gt(2, x2), abs(x0))`; weigh := `0.0001`
- E8.trial.shuffled.fast.0, replicate 0: tried 137, kept 3, gain -2.289: write := `x0`; write := `(0.366 * x0)`; write := `min(3, exp(x4))`
- E8.trial.shuffled.fast.1, replicate 1: tried 107, kept 11, gain -0.432: sense := `-0.0166`; sense := `(-0.0166 / sq(x0))`; sense := `tanh(x1)`; sense := `(1 + tanh(x1))`; sense := `1.96`; sense := `tanh(tanh(x0))`; sense := `max(inv(x1), tanh(tanh(x0)))`; sense := `max(x0, x1)`; sense := `(2.79 * max(x0, x1))`; sense := `((2.79 * max(x0, x1)) * x1)`; sense := `((2.79 * max(max(0.5, x1), x0)) * x1)`
- E8.trial.shuffled.fast.2, replicate 2: tried 116, kept 2, gain -2.340: sense := `cos((0.667 * x1))`; write := `-1`
- E8.trial.shuffled.fast.3, replicate 3: tried 114, kept 7, gain -2.199: sense := `(exp(x1) + if(gt(x1, x1), 0.5, x1))`; sense := `exp(x1)`; sense := `(-1 * gate(gt(x0, x0), x1))`; sense := `(x0 - x1)`; sense := `(-2 / relu(x1))`; sense := `sq(x0)`; write := `x0`
- E8.trial.shuffled.hybrid.0, replicate 0: tried 26, kept 3, gain -0.081: row := `(1 + cos(x1))`; trust := `(-3 * log((x0 * x2)))`; trust := `log((x0 * x2))`
- E8.trial.shuffled.hybrid.1, replicate 1: tried 33, kept 4, gain -0.103: odds := `0.5`; odds := `0.193`; row := `exp(sq(x0))`; row := `sq(x0)`
- E8.trial.shuffled.hybrid.2, replicate 2: tried 34, kept 2, gain -0.207: score := `sign(x4)`; score := `(gate(gt(x4, x1), 1.5) + sign(x4))`
- E8.trial.shuffled.hybrid.3, replicate 3: tried 50, kept 2, gain -0.325: odds := `-1.9`; trust := `(max(x0, x1) * (-3 * (x0 * x2)))`
- E8.trial.shuffled.programs.0, replicate 0: tried 17, kept 4, gain +0.199: score := `(x2 + (x0 - (0.5 * log(cos(x0)))))`; row := `sin(tanh(x0))`; row := `sqrt(x0)`; score := `(-1 * (x2 + (x0 - (0.5 * log(cos(x0))))))`
- E8.trial.shuffled.programs.1, replicate 1: tried 30, kept 3, gain -0.810: trust := `x0`; trust := `((x2 / x3) * x0)`; row := `min(0.743, x2)`
- E8.trial.shuffled.programs.2, replicate 2: tried 9, kept 1, gain +0.113: score := `min((x2 + (x0 - (0.5 * log(x1)))), tanh(x0))`
- E8.trial.shuffled.programs.3, replicate 3: tried 30, kept 2, gain -0.863: trust := `20.1`; trust := `(20.1 * x0)`
- E8.trial.shuffled.tracer.0, replicate 0: tried 132, kept 5, gain -2.304: bound := `min(0.406, x0)`; bound := `1.73`; bound := `gate(gt(x0, x3), x3)`; bound := `sqrt(x1)`; bound := `gate(gt(-0.5, x2), x3)`
- E8.trial.shuffled.tracer.1, replicate 1: tried 112, kept 5, gain -2.259: weigh := `0`; weigh := `0.146`; weigh := `(0.146 - x2)`; weigh := `sqrt(abs(x2))`; bound := `min(abs(x0), sqrt(x3))`
- E8.trial.shuffled.tracer.2, replicate 2: tried 133, kept 6, gain -3.943: bound := `max(log(x1), x0)`; bound := `log(x1)`; bound := `(log(x1) / log(x3))`; bound := `max(cos(x0), (log(x1) / log(x3)))`; bound := `min(max(cos(x0), (log(x1) / log(x3))), (-1 * x3))`; bound := `(max(3, x3) + min(max(cos(x0), (log(x1) / log(min(x1, x2)))), (-1 * x3)))`
- E8.trial.shuffled.tracer.3, replicate 3: tried 89, kept 9, gain -3.205: trace := `if(gt(x0, -2), cos(x0), sqrt(x0))`; trace := `inv(x0)`; bound := `if(gt(x3, x3), abs(x2), x3)`; bound := `min(x0, x1)`; bound := `if(gt(x2, x0), (1.5 + x3), x2)`; bound := `x3`; bound := `(relu(x0) + sq(x2))`; bound := `log(if(gt(x3, x2), x3, x1))`; bound := `sq(x0)`
- E8.trial.shuffled.training.0, replicate 0: tried 83, kept 4, gain -2.751: update := `x0`; update := `sq(x0)`; update := `(x3 / sq(x0))`; update := `1.42`
- E8.trial.shuffled.training.1, replicate 1: tried 74, kept 3, gain -0.436: update := `((-1 * x0) + sin(x3))`; pace := `inv(x0)`; pace := `(inv(x0) * x1)`
- E8.trial.shuffled.training.2, replicate 2: tried 68, kept 5, gain -2.394: update := `(1.43 * x0)`; update := `x0`; update := `(exp(x1) * (-0.667 * x5))`; update := `cos(x0)`; update := `(1.22 * x7)`
- E8.trial.shuffled.training.3, replicate 3: tried 73, kept 6, gain -3.008: update := `relu(x6)`; update := `(gate(gt(x2, x5), relu(x6)) - (x0 / x1))`; update := `max((x6 / x4), (gate(gt(x2, x5), relu(x6)) - (x0 / x1)))`; update := `min(max((x6 / x4), (gate(gt(x2, x5), relu(x6)) - (x0 / x1))), max(x0, x5))`; update := `(exp(x6) * min(max((x6 / x4), (gate(gt(x2, x5), relu(x6)) - (x0 / x1))), max(x0, x5)))`; update := `(1.22 * (exp(x6) * min(max((x6 / x4), (gate(gt(x2, x5), relu(x6)) - (x0 / x1))), max(x0, x5))))`
- E8.trial.shuffled.training_res.0, replicate 0: tried 43, kept 7, gain -2.782: update := `((-0.859 * x0) + sin(x5))`; update := `(((-0.859 * x0) + sin(x5)) + max(x1, x7))`; update := `((inv(x2) + sin(x5)) + max(x1, x7))`; update := `(((inv(x2) + sin(x5)) + max(x1, x7)) * sin(x3))`; update := `min(-1.2, (((inv(x2) + sin(x5)) + max(x1, x7)) * sin(x3)))`; update := `(9 + min(-1.2, (((inv(x2) + sin(x5)) + max(x1, x7)) * sin(x3))))`; update := `min((-2 + x1), (9 + min(-1.2, (((inv(x2) + sin(x5)) + max(x1, x7)) * sin(x3)))))`
- E8.trial.shuffled.training_res.1, replicate 1: tried 47, kept 2, gain +0.014: update := `x0`; update := `(-1 * x1)`
- E8.trial.shuffled.training_res.2, replicate 2: tried 33, kept 1, gain -1.092: update := `-1`
- E8.trial.shuffled.training_res.3, replicate 3: tried 56, kept 1, gain -0.733: pace := `-0.895`
- E8.trial.taught.echo.0, replicate 0: tried 86, kept 1, gain -0.174: weigh := `sqrt(tanh(x1))`
- E8.trial.taught.echo.1, replicate 1: tried 139, kept 1, gain +0.015: unit := `sqrt(sign(x0))`
- E8.trial.taught.echo.2, replicate 2: tried 102, kept 3, gain -0.040: weigh := `2.73`; weigh := `(2.73 + abs(x0))`; weigh := `((2.73 + abs(x0)) / sqrt(x2))`
- E8.trial.taught.echo.3, replicate 3: tried 103, kept 0, gain +0.000: nothing
- E8.trial.taught.hybrid.0, replicate 0: tried 36, kept 1, gain +0.098: row := `(1 - log(x2))`
- E8.trial.taught.hybrid.1, replicate 1: tried 39, kept 3, gain +0.282: trust := `((-3 * (x0 * x2)) - (x2 + x3))`; score := `((x2 + (x0 - (0.5 * log(x1)))) * min(-1.5, x3))`; trust := `((-1.87 * (x0 * x2)) - (x2 + x3))`
- E8.trial.taught.hybrid.2, replicate 2: tried 38, kept 1, gain +0.183: row := `(1 - log(x2))`
- E8.trial.taught.hybrid.3, replicate 3: tried 37, kept 3, gain +0.319: odds := `(log(((0.3 + log(x0)) / (6 + x1))) - (0.15 * x2))`; odds := `(x0 * (log(((0.3 + log(x0)) / (6 + x1))) - (0.15 * x2)))`; row := `(1 + cos(x2))`
- E8.trial.taught.programs.0, replicate 0: tried 9, kept 0, gain +0.000: nothing
- E8.trial.taught.programs.1, replicate 1: tried 32, kept 1, gain -0.065: score := `(-1 * x1)`
- E8.trial.taught.programs.2, replicate 2: tried 32, kept 0, gain +0.000: nothing
- E8.trial.taught.programs.3, replicate 3: tried 18, kept 1, gain -0.045: score := `(x2 + (x0 - sin((0.5 * log(x1)))))`
- E8.trial.taught.training_res.0, replicate 0: tried 56, kept 1, gain +0.198: pace := `4.38`
- E8.trial.taught.training_res.1, replicate 1: tried 41, kept 1, gain +0.218: update := `(-3.47 * x0)`
- E8.trial.taught.training_res.2, replicate 2: tried 49, kept 3, gain +0.661: update := `(-4.72 * x0)`; update := `((-1 * x0) + (-4.72 * x0))`; update := `(((-1 * x0) + (-4.72 * x0)) - (-0.3 * x4))`
- E8.trial.taught.training_res.3, replicate 3: tried 56, kept 1, gain +0.503: pace := `3.9`
- E8.trial.uniform.echo.0, replicate 0: tried 71, kept 1, gain -0.170: weigh := `min(0.964, sqrt(x1))`
- E8.trial.uniform.echo.1, replicate 1: tried 100, kept 3, gain +0.013: unit := `(-1 * x0)`; unit := `sign(x1)`; unit := `x1`
- E8.trial.uniform.echo.2, replicate 2: tried 81, kept 1, gain -0.001: weigh := `1.41`
- E8.trial.uniform.echo.3, replicate 3: tried 51, kept 0, gain +0.000: nothing
- E8.trial.uniform.fast.0, replicate 0: tried 101, kept 1, gain +0.284: sense := `if(gt(x0, -1.5), (-1 * x1), relu(x0))`
- E8.trial.uniform.fast.1, replicate 1: tried 87, kept 2, gain +0.161: sense := `x1`; sense := `min(x1, sqrt(x1))`
- E8.trial.uniform.fast.2, replicate 2: tried 101, kept 2, gain +0.215: sense := `max(0, x1)`; sense := `x1`
- E8.trial.uniform.fast.3, replicate 3: tried 73, kept 3, gain +0.286: sense := `x0`; sense := `(-1 * gate(gt(x0, -1.5), x1))`; sense := `(-1.5 * x1)`
- E8.trial.uniform.hybrid.0, replicate 0: tried 37, kept 2, gain +0.113: row := `sqrt(x0)`; row := `inv(x0)`
- E8.trial.uniform.hybrid.1, replicate 1: tried 36, kept 1, gain +0.114: row := `cos(x2)`
- E8.trial.uniform.hybrid.2, replicate 2: tried 33, kept 2, gain +0.229: score := `tanh(sq(x4))`; row := `sqrt(inv(x2))`
- E8.trial.uniform.hybrid.3, replicate 3: tried 30, kept 2, gain +0.073: row := `(x2 / x0)`; row := `(-1 * min(x0, x2))`
- E8.trial.uniform.programs.0, replicate 0: tried 11, kept 0, gain +0.000: nothing
- E8.trial.uniform.programs.1, replicate 1: tried 25, kept 2, gain -0.083: score := `if(gt(x2, x1), x1, sqrt(x2))`; score := `(-1 * (x0 - x5))`
- E8.trial.uniform.programs.2, replicate 2: tried 20, kept 1, gain -0.048: row := `abs((-0.3 * x0))`
- E8.trial.uniform.programs.3, replicate 3: tried 21, kept 2, gain +0.147: score := `x2`; odds := `(x1 - abs(x2))`
- E8.trial.uniform.tracer.0, replicate 0: tried 70, kept 2, gain +0.052: trace := `x0`; trace := `(-1.5 * tanh(x0))`
- E8.trial.uniform.tracer.1, replicate 1: tried 70, kept 1, gain +0.011: trace := `tanh(x0)`
- E8.trial.uniform.tracer.2, replicate 2: tried 66, kept 4, gain -0.042: trace := `sin(x0)`; weigh := `20.1`; trace := `1`; weigh := `inv(abs(x2))`
- E8.trial.uniform.tracer.3, replicate 3: tried 80, kept 1, gain +0.022: trace := `x0`
- E8.trial.uniform.training.0, replicate 0: tried 53, kept 3, gain -0.733: pace := `(cos(x0) + x0)`; pace := `sq(x0)`; pace := `tanh(sq(x1))`
- E8.trial.uniform.training.1, replicate 1: tried 86, kept 1, gain +0.007: pace := `(sqrt(x0) / x1)`
- E8.trial.uniform.training.2, replicate 2: tried 95, kept 2, gain +0.169: pace := `(1 + x1)`; pace := `1.73`
- E8.trial.uniform.training.3, replicate 3: tried 86, kept 2, gain +0.293: pace := `2`; pace := `(3 + abs(x1))`
- E8.trial.uniform.training_res.0, replicate 0: tried 39, kept 0, gain +0.000: nothing
- E8.trial.uniform.training_res.1, replicate 1: tried 44, kept 1, gain +0.244: pace := `9`
- E8.trial.uniform.training_res.2, replicate 2: tried 48, kept 2, gain +0.350: pace := `exp(relu(x0))`; pace := `(3 + x0)`
- E8.trial.uniform.training_res.3, replicate 3: tried 33, kept 2, gain +0.096: pace := `exp(min(2, x1))`; pace := `exp(x0)`
- E9.trial.I0.echo.0, replicate 0: tried 44, kept 0, gain +0.000: nothing
- E9.trial.I0.echo.0, replicate 1: tried 48, kept 0, gain +0.000: nothing
- E9.trial.I0.echo.0, replicate 2: tried 48, kept 0, gain +0.000: nothing
- E9.trial.I0.echo.3, replicate 3: tried 21, kept 0, gain +0.000: nothing
- E9.trial.I0.echo.3, replicate 4: tried 41, kept 2, gain -0.021: weigh := `0.631`; weigh := `0.387`
- E9.trial.I0.echo.3, replicate 5: tried 38, kept 1, gain -0.322: unit := `sign(x0)`
- E9.trial.I0.training_res.0, replicate 0: tried 33, kept 3, gain +0.339: pace := `1.73`; pace := `4.1`; pace := `5.82`
- E9.trial.I0.training_res.0, replicate 1: tried 32, kept 3, gain +0.306: pace := `exp(x1)`; pace := `2.72`; pace := `4.83`
- E9.trial.I0.training_res.0, replicate 2: tried 28, kept 0, gain +0.000: nothing
- E9.trial.I0.training_res.3, replicate 3: tried 25, kept 3, gain +0.507: pace := `(1 + exp(x1))`; pace := `(3.45 + exp(x1))`; pace := `(3.52 + exp(x1))`
- E9.trial.I0.training_res.3, replicate 4: tried 16, kept 2, gain +0.406: update := `(-2.6 * x0)`; update := `(-4.05 * x0)`
- E9.trial.I0.training_res.3, replicate 5: tried 34, kept 2, gain +0.173: pace := `2.37`; pace := `7.92`
- E9.trial.fix3.s0.native.echo.0, replicate 0: tried 37, kept 0, gain +0.000: nothing
- E9.trial.fix3.s0.native.echo.0, replicate 1: tried 48, kept 0, gain +0.000: nothing
- E9.trial.fix3.s0.native.echo.0, replicate 2: tried 47, kept 0, gain +0.000: nothing
- E9.trial.fix3.s0.native.echo.3, replicate 3: tried 45, kept 1, gain +0.002: unit := `(0.599 * x0)`
- E9.trial.fix3.s0.native.echo.3, replicate 4: tried 29, kept 0, gain +0.000: nothing
- E9.trial.fix3.s0.native.echo.3, replicate 5: tried 40, kept 0, gain +0.000: nothing
- E9.trial.fix3.s0.native.training_res.0, replicate 0: tried 33, kept 3, gain +0.326: update := `(-2.72 * x0)`; update := `(-4.96 * x0)`; pace := `1.09`
- E9.trial.fix3.s0.native.training_res.0, replicate 1: tried 35, kept 2, gain +0.304: pace := `1.83`; pace := `5.64`
- E9.trial.fix3.s0.native.training_res.0, replicate 2: tried 33, kept 2, gain +0.240: update := `(-3.46 * x0)`; update := `(-2.72 * x0)`
- E9.trial.fix3.s0.native.training_res.3, replicate 3: tried 27, kept 4, gain +0.496: pace := `4.11`; pace := `5.75`; update := `(-2.32 * x0)`; pace := `4.01`
- E9.trial.fix3.s0.native.training_res.3, replicate 4: tried 25, kept 1, gain +0.264: pace := `2.57`
- E9.trial.fix3.s0.native.training_res.3, replicate 5: tried 24, kept 3, gain +0.180: update := `(-1.1 * x0)`; update := `(-3.03 * x0)`; update := `(-8.95 * x0)`
- E9.trial.fix3.s1.native.echo.0, replicate 0: tried 37, kept 0, gain +0.000: nothing
- E9.trial.fix3.s1.native.echo.0, replicate 1: tried 48, kept 0, gain +0.000: nothing
- E9.trial.fix3.s1.native.echo.0, replicate 2: tried 47, kept 0, gain +0.000: nothing
- E9.trial.fix3.s1.native.echo.3, replicate 3: tried 45, kept 1, gain +0.002: unit := `(0.599 * x0)`
- E9.trial.fix3.s1.native.echo.3, replicate 4: tried 29, kept 0, gain +0.000: nothing
- E9.trial.fix3.s1.native.echo.3, replicate 5: tried 40, kept 0, gain +0.000: nothing
- E9.trial.fix3.s1.native.training_res.0, replicate 0: tried 33, kept 3, gain +0.326: update := `(-2.72 * x0)`; update := `(-4.96 * x0)`; pace := `1.09`
- E9.trial.fix3.s1.native.training_res.0, replicate 1: tried 35, kept 2, gain +0.304: pace := `1.83`; pace := `5.64`
- E9.trial.fix3.s1.native.training_res.0, replicate 2: tried 33, kept 2, gain +0.240: update := `(-3.46 * x0)`; update := `(-2.72 * x0)`
- E9.trial.fix3.s1.native.training_res.3, replicate 3: tried 27, kept 4, gain +0.496: pace := `4.11`; pace := `5.75`; update := `(-2.32 * x0)`; pace := `4.01`
- E9.trial.fix3.s1.native.training_res.3, replicate 4: tried 25, kept 1, gain +0.264: pace := `2.57`
- E9.trial.fix3.s1.native.training_res.3, replicate 5: tried 24, kept 3, gain +0.180: update := `(-1.1 * x0)`; update := `(-3.03 * x0)`; update := `(-8.95 * x0)`
- E9.trial.rec3.s0.native.echo.0, replicate 0: tried 43, kept 1, gain -0.048: unit := `(1.23 * x0)`
- E9.trial.rec3.s0.native.echo.0, replicate 1: tried 38, kept 0, gain +0.000: nothing
- E9.trial.rec3.s0.native.echo.0, replicate 2: tried 31, kept 1, gain -0.015: unit := `(0.756 * x0)`
- E9.trial.rec3.s0.native.echo.3, replicate 3: tried 32, kept 1, gain +0.004: unit := `(0.764 * x0)`
- E9.trial.rec3.s0.native.echo.3, replicate 4: tried 49, kept 1, gain -0.009: weigh := `0.524`
- E9.trial.rec3.s0.native.echo.3, replicate 5: tried 27, kept 0, gain +0.000: nothing
- E9.trial.rec3.s0.native.training_res.0, replicate 0: tried 35, kept 2, gain +0.322: update := `(-2.72 * x0)`; update := `(-4.96 * x0)`
- E9.trial.rec3.s0.native.training_res.0, replicate 1: tried 27, kept 5, gain +0.324: pace := `1.83`; update := `(-1.54 * x0)`; update := `(-1.87 * x0)`; pace := `2.21`; update := `(-2.73 * x0)`
- E9.trial.rec3.s0.native.training_res.0, replicate 2: tried 33, kept 1, gain +0.213: pace := `2.53`
- E9.trial.rec3.s0.native.training_res.3, replicate 3: tried 31, kept 3, gain +0.584: pace := `4.11`; update := `(-1.4 * x0)`; pace := `5.75`
- E9.trial.rec3.s0.native.training_res.3, replicate 4: tried 21, kept 2, gain +0.346: pace := `2.57`; pace := `3.49`
- E9.trial.rec3.s0.native.training_res.3, replicate 5: tried 23, kept 3, gain +0.261: pace := `2.04`; pace := `4.18`; pace := `5.5`
- E9.trial.rec3.s1.native.echo.0, replicate 0: tried 43, kept 0, gain +0.000: nothing
- E9.trial.rec3.s1.native.echo.0, replicate 1: tried 43, kept 0, gain +0.000: nothing
- E9.trial.rec3.s1.native.echo.0, replicate 2: tried 43, kept 1, gain +0.006: weigh := `1.85`
- E9.trial.rec3.s1.native.echo.3, replicate 3: tried 19, kept 0, gain +0.000: nothing
- E9.trial.rec3.s1.native.echo.3, replicate 4: tried 49, kept 1, gain -0.002: weigh := `0.758`
- E9.trial.rec3.s1.native.echo.3, replicate 5: tried 34, kept 1, gain -0.166: unit := `exp(min(x2, sign(x0)))`
- E9.trial.rec3.s1.native.training_res.0, replicate 0: tried 36, kept 2, gain +0.321: pace := `2.72`; pace := `4.96`
- E9.trial.rec3.s1.native.training_res.0, replicate 1: tried 35, kept 2, gain +0.258: pace := `1.83`; pace := `4.55`
- E9.trial.rec3.s1.native.training_res.0, replicate 2: tried 20, kept 1, gain +0.182: pace := `2.14`
- E9.trial.rec3.s1.native.training_res.3, replicate 3: tried 33, kept 2, gain +0.539: pace := `4.11`; pace := `5.75`
- E9.trial.rec3.s1.native.training_res.3, replicate 4: tried 17, kept 2, gain +0.402: pace := `2.57`; pace := `3.89`
- E9.trial.rec3.s1.native.training_res.3, replicate 5: tried 22, kept 5, gain +0.223: pace := `1.1`; pace := `3.03`; pace := `4.81`; pace := `6.16`; update := `(-1.17 * x0)`

## Training rules

Long searches that start from the plain gradient. Inputs of `update`: gradient, its running mean, its running size, weight, last change, progress, trend of the loss, size in the layer; of `pace`: progress, steps / 100. After every round the result was checked on new practice problems; `taken` lists the rounds whose result replaced the rule.

| search | measurements | programs tried | gain on problems the search never saw | update | pace | rounds taken |
|---|---|---|---|---|---|---|
| search_fixed.tuned.0 | 1396 | 611 | +0.752 | `((-1 * x0) / max(x2, x3))` | `min(1.91, (0.945 - x1))` | 8, 13, 15, 18 of 20 |
| search_fixed.tuned.1 | 1396 | 614 | +0.805 | `sign((-1 * x0))` | `(2 * (abs(cos(x1)) - tanh(x0)))` | 7, 10, 11, 14 of 20 |
| search_fixed.tuned.2 | 1374 | 609 | +0.626 | `(-1 * sign(x0))` | `((1.5 - (2 * x0)) - (-1 * x1))` | 4, 8, 9, 12 of 20 |
| search_fixed.tuned.3 | 1374 | 614 | +0.609 | `(-1.53 * sign(tanh(x0)))` | `2.08` | 3, 7, 15, 17 of 20 |
| search_learn.tuned.0 | 1384 | 786 | +0.512 | `(min((-1.82 * min(x0, x6)), (-2.31 * x0)) / sqrt(x7))` | `min(2.93, sq((-1.56 + x0)))` | 6, 8, 15 of 20 |
| search_learn.tuned.1 | 1360 | 803 | +0.835 | `((-1.12 * gate(gt(x7, -2), sign(x0))) - tanh(x0))` | `(1.04 - min(2, x0))` | 6, 7, 9, 18 of 20 |
| search_learn.tuned.2 | 1349 | 771 | +0.668 | `(sign((-1 * x0)) - tanh(sign(x1)))` | `(0.98 * abs(log(inv(x1))))` | 4, 5, 6, 10, 13, 16, 17 of 20 |
| search_learn.tuned.3 | 1396 | 703 | +0.530 | `tanh((-16 * x0))` | `((-0.707 + ((4.48 / max(3, x0)) + gate(gt(x0, x1), 0.627))) - (x0 * x1))` | 4, 5, 8, 10, 15, 18 of 20 |
| search_long.tuned_full.0 | 3407 | 2067 | +0.700 | `(-1.43 * sign(x0))` | `(0.141 + log(inv(x0)))` | 0, 1, 5, 6, 13, 20, 26, 29, 32, 40, 48, 49 of 50 |
| search_long.tuned_full.1 | 3419 | 1960 | +0.361 | `sign((-1 * x0))` | `(0.0001 + sq(sq(cos(x1))))` | 1, 11, 14, 27, 30 of 50 |
| search_long.tuned_full.2 | 3323 | 1997 | +0.317 | `(-0.397 * sign(x0))` | `log((inv(x0) * max((-0.234 + (2.53 - sq(x0))), sq(x0))))` | 0, 7, 8, 11, 15, 21, 35 of 50 |
| search_long.tuned_full.3 | 3395 | 1734 | +0.596 | `min(6.39, tanh(((-1.69 * x0) / tanh(x7))))` | `((0.433 - tanh(x1)) - log(sq(x0)))` | 1, 5, 6, 9, 11, 14, 21, 26, 27, 31, 32, 47, 49 of 50 |
| search_taught.tuned.0 | 1324 | 716 | +0.759 | `(-1 * sign(x0))` | `sqrt(log(x0))` | 4, 5 of 20 |
| search_taught.tuned.1 | 1384 | 782 | +0.745 | `tanh(((-2.2 * x0) / sqrt(x0)))` | `(((4.19 - max(-1.5, x0)) - log(x1)) - sin(x1))` | 6, 10, 11, 15, 19 of 20 |
| search_taught.tuned.2 | 1373 | 622 | +0.626 | `(-1 * sign(x0))` | `((1.5 - (2 * x0)) - (-1 * x1))` | 4, 8, 9, 12 of 20 |
| search_taught.tuned.3 | 1337 | 733 | +0.692 | `max(-0.875, (-0.3 - sign(x0)))` | `((1.24 + (-0.262 * x0)) - sin(x1))` | 0, 1, 2, 3, 8, 11, 12, 17 of 20 |
| search_uniform.tuned.0 | 1300 | 664 | +0.006 | `(-1 * x1)` | `exp(x0)` | 11, 12, 17 of 20 |
| search_uniform.tuned.1 | 1265 | 624 | +0.050 | `min(0.3, (-2 * x1))` | `1` | 0 of 20 |
| search_uniform.tuned.2 | 1326 | 731 | +0.658 | `(-1 * sign(x0))` | `log(inv(x0))` | 1, 6, 12 of 20 |
| search_uniform.tuned.3 | 1240 | 732 | +0.215 | `tanh((-1 * x0))` | `cos(x0)` | 0, 7 of 20 |

## Edits of improvers

An improver works on its own six programs. `kept` passed its own rule of acceptance; the independent test (30 new problems, outside its reach) decided whether the next generation uses them.

- **E9.make.raw_self1.s0**: 45 edits measured; kept pick := `cos(exp(x3))` (+0.39 +- 0.26); screen := `(x0 + x1)` (+0.11 +- 0.07); independent test +0.399 +- 0.141: taken
  - not kept: grant := `((x0 + x1) - max(x0, x1))`; accept := `if(gt(x0, x1), -1, if(gt(x3, x0), x0, -3))`; screen := `min(0, gate(gt(1, x3), x1))`; credit := `log(x2)`; screen := `min(0, gate(gt(1, x3), min(-2, x2)))`; grant := `x0`; screen := `min(0, (-1 * x0))`; screen := `max(cos(x3), x0)`; grant := `sin(x0)`; pick := `x1`; grant := `log(x0)`; pick := `exp(x0)`; pick := `sin(max(x2, x3))`; credit := `0.296`; pick := `(cos(exp(x3)) - sqrt(x0))`; screen := `x0`; grant := `min(cos(x2), sign(x3))`; pick := `-1`; pick := `(x1 - sqrt(x0))`; pick := `exp(min(x0, x2))`; screen := `(-1 * exp(x1))`; grant := `((x0 + x1) + if(gt(-2, x2), x2, x1))`; pick := `cos(x4)`; pick := `(cos(exp(x3)) / gate(gt(x2, x4), x1))`; pick := `(cos(exp(x3)) * sin(x1))`; grant := `(x1 + x3)`; grant := `sq(gate(gt(-0.3, x2), x0))`; pick := `abs((1.5 + x4))`; grant := `(x0 + x3)`; grant := `(-1 * (x0 + x1))`; grant := `x1`; pick := `(cos(exp(x3)) - (x2 + x3))`; pick := `(cos(exp(x3)) - tanh(x0))`; grant := `min((x0 + x1), sin(x2))`; screen := `max(0, log(x1))`; move := `(9 * x2)`; pick := `gate(gt(x4, x3), sqrt(x1))`; pick := `cos(exp(sq(x3)))`; grant := `max(x0, x3)`; pick := `exp(x2)`; pick := `-0.841`; accept := `inv(x0)`; pick := `min(x3, x4)`
- **E9.make.raw_self1.s1**: 60 edits measured; kept nothing
  - not kept: grant := `x0`; credit := `sqrt(relu(x0))`; screen := `(-1 * (x0 * x1))`; grant := `max((x0 + x1), sqrt(x2))`; pick := `(x0 - (0.0223 * x1))`; move := `(1.41 * (0.5 * x1))`; move := `0.5`; grant := `((x0 + x1) / (x0 / x3))`; move := `max(0.548, (0.5 * x1))`; grant := `((x0 + x1) / log(x3))`; move := `x1`; credit := `(relu(x0) - tanh(x0))`; credit := `(relu(x0) - tanh(relu(x0)))`; screen := `min(min(x2, x3), x3)`; move := `(0.849 * x1)`; credit := `0.693`; pick := `gate(gt(x1, x1), x0)`; screen := `x0`; move := `(0.707 * x1)`; screen := `if(gt(-0.3, x3), 1.41, gate(gt(x3, x3), x2))`; accept := `min(-0.995, ((x0 - x1) - (0.002 * x3)))`; accept := `(0.002 * x3)`; move := `(0.203 * x1)`; credit := `(0.632 * relu(x0))`; pick := `sign(x4)`; screen := `min(min(gate(gt(-0.3, -3), x3), x2), x3)`; pick := `log(x1)`; screen := `(3 + x3)`; pick := `(0.05 * x1)`; grant := `sqrt(abs(x2))`; accept := `(((x0 - x1) - (0.002 * x3)) / (x3 - x2))`; move := `(1.1 * x1)`; pick := `(x0 - (0.0187 * x1))`; accept := `(x3 / x2)`; grant := `(2 * x0)`; screen := `(-1 * (exp(x0) * x1))`; move := `tanh(sqrt(x3))`; screen := `(3 + abs(x3))`; move := `max(log(x0), (0.5 * x1))`; pick := `(x3 - x1)`; grant := `x1`; screen := `gate(gt(x0, -2), 0.09)`; credit := `(1.43 * relu(x0))`; credit := `(-1.5 + x0)`; credit := `inv(sin(x1))`; move := `(0.883 * x1)`; credit := `max(inv(x1), relu(x0))`; accept := `(((x0 - x1) - (0.002 * x3)) - if(gt(-1.5, x1), x0, x2))`; credit := `(1.5 + x1)`; pick := `x1`; grant := `((x0 + x1) * sqrt(x0))`; credit := `(relu(x0) + sqrt(x0))`; pick := `(-1 * (x1 * x4))`; move := `(-1 * x2)`; accept := `x0`; accept := `(sq(x3) + ((x0 - x1) - (0.002 * x3)))`; credit := `(relu(x0) - sqrt(x2))`; accept := `x3`; credit := `(3.44 + x0)`; credit := `(if(gt(x1, x2), x2, x1) * sqrt(relu(x0)))`
- **E9.make.raw_self1.s2**: 37 edits measured; kept nothing
  - not kept: grant := `x0`; pick := `max(x2, sign(x3))`; grant := `((x0 + x1) / cos(x2))`; accept := `((x0 - sign(x1)) - (0.002 * x3))`; grant := `(-0.141 * (x0 + x1))`; grant := `relu((x0 / x3))`; grant := `sin(x3)`; grant := `min(inv(x3), x0)`; accept := `min(0.3, x1)`; accept := `(gate(gt(2, x2), x0) + x2)`; screen := `sq(x3)`; screen := `(-1 * x0)`; grant := `max((x0 + x1), x1)`; grant := `(0.3 / x3)`; pick := `(0.05 * x1)`; accept := `x1`; accept := `0.002`; accept := `sq(x3)`; move := `(-0.667 + sign(x0))`; accept := `exp(x1)`; grant := `(log(x1) + x0)`; accept := `abs(((x0 - x1) - (0.002 * x3)))`; grant := `x1`; accept := `((x0 - tanh(x2)) - (0.002 * x3))`; grant := `(x0 + x3)`; move := `sqrt((0.5 * x0))`; grant := `((x0 + x1) - inv(x0))`; screen := `sq((max(-3, x3) - x3))`; screen := `(max(-1.5, x1) / (-1 * x2))`; accept := `inv(x2)`; screen := `(max(-1.5, x1) / (-0.577 * x2))`; accept := `tanh(log(x2))`; screen := `(-1 * gate(gt(x3, x0), x0))`; accept := `(-1 * x1)`; screen := `(0.3 / (-0.577 * x2))`; accept := `(1 + ((x0 - x1) - (0.002 * x3)))`; pick := `relu((0.05 * x1))`
- **E9.make.raw_self2.s0**: 57 edits measured; kept nothing
  - not kept: grant := `x0`; grant := `x3`; move := `(2.17 * x1)`; screen := `exp(x1)`; move := `((0.5 * x1) / gate(gt(x1, x0), x1))`; credit := `(relu(x0) / gate(gt(x2, x2), x0))`; screen := `if(gt(x0, x2), x0, (-1 + x1))`; grant := `((x0 + x1) + x2)`; credit := `(8.12 * relu(x0))`; screen := `x1`; pick := `cos(exp((-1 + x3)))`; credit := `(3.62 * relu(x0))`; grant := `x1`; pick := `(0.197 * cos(exp(x3)))`; grant := `(abs(x2) + (x0 + x1))`; move := `(-0.707 * x1)`; screen := `sign((x0 + x1))`; move := `(x1 / x0)`; screen := `sign((x1 - x2))`; pick := `max(cos(exp(x3)), sign(x4))`; move := `(sqrt(x1) / relu(x3))`; move := `0.5`; screen := `if(gt(x0, x1), x0, (-1 + x1))`; credit := `inv(relu(x0))`; credit := `x1`; move := `exp(x1)`; credit := `(x2 / gate(gt(x1, x2), x0))`; credit := `(x2 / gate(gt(relu(x1), x2), x0))`; move := `((2 * x3) * x1)`; pick := `min(min(-2, x4), x2)`; move := `x1`; grant := `(min(x1, x2) + x0)`; pick := `cos((x2 + x4))`; move := `-5`; credit := `((-3.33 * x1) + relu(x0))`; move := `((0.5 * x1) / gate(gt(-2, x2), x3))`; credit := `(x2 / gate(gt(x0, x1), -0.3))`; credit := `(x2 / gate(gt(x2, x0), x1))`; screen := `x0`; credit := `(0.296 * relu(x0))`; grant := `gate(gt(x2, x1), x1)`; credit := `(min(-0.3, x1) / relu(x0))`; pick := `(cos(exp(x3)) * max(x0, x4))`; credit := `exp(sq(x1))`; pick := `sign(x3)`; pick := `cos((x0 + x4))`; pick := `cos((exp(x3) + x4))`; move := `(x3 / x2)`; pick := `(cos(exp(x3)) * max(x2, x4))`; grant := `((log(x0) + x1) + x0)`; grant := `min(min(x1, x2), (-0.3 * x1))`; move := `if(gt(x1, x3), x3, x1)`; pick := `cos((inv(x1) + x4))`; credit := `(0.6 + sq(x1))`; pick := `(0.0842 * cos(exp(x3)))`; screen := `((x0 + x1) + exp(x0))`; credit := `((x0 * x2) / relu(x0))`
- **E9.make.raw_self2.s1**: 44 edits measured; kept pick := `max(-0.693, inv(x1))` (+0.12 +- 0.08); pick := `0` (+0.27 +- 0.20); independent test -0.028 +- 0.095: not taken
  - not kept: accept := `((x0 - x1) - ((0.002 * x3) * (x0 - x3)))`; screen := `exp((2 * x1))`; accept := `x1`; screen := `abs((x2 / x1))`; pick := `(-3 + x1)`; move := `((0.5 * x1) + sign(x1))`; accept := `(1.5 + x1)`; grant := `gate(gt(x0, x3), sq(x1))`; screen := `((-0.667 * x1) - log(x2))`; credit := `log(x1)`; move := `0.5`; screen := `((2 * x3) + relu(x1))`; screen := `max(sq(x1), sq(x3))`; pick := `(-2 * x3)`; move := `if(gt(x2, x0), 0.5, 0)`; accept := `sin(sqrt(x0))`; move := `(x2 * sign(x3))`; screen := `gate(gt(x3, 0.5), max(x0, x2))`; grant := `((x0 + x1) - sq(x1))`; move := `min(-0.333, x2)`; accept := `tanh(x0)`; credit := `(relu(x0) - tanh(x0))`; credit := `cos(x2)`; grant := `((x0 + x1) - sq(x0))`; accept := `sin((x2 + x3))`; move := `sqrt(tanh(x1))`; grant := `(x1 + sin(x0))`; credit := `min(x0, x1)`; credit := `log(x0)`; move := `(1.27 * x1)`; pick := `abs(x2)`; accept := `(0.002 * x3)`; accept := `x0`; credit := `gate(gt(x1, x0), -1.5)`; accept := `if(gt(x0, x2), x1, 0.3)`; screen := `sqrt(abs(x2))`; credit := `sin((2 * x2))`; screen := `min(-1.5, sin(x1))`; credit := `(2.17 * relu(x0))`; credit := `3.33`; screen := `x2`; move := `sq(x2)`
- **E9.make.raw_self2.s2**: 41 edits measured; kept nothing
  - not kept: pick := `(2 - (0.05 * x1))`; screen := `sqrt(x1)`; grant := `(x1 + x3)`; grant := `x1`; credit := `-0.997`; move := `if(gt(x3, x0), x1, if(gt(x2, x1), x2, x3))`; credit := `max(min(x1, x2), relu(x0))`; credit := `(3.95 * relu(x0))`; accept := `(max((1 - x3), (x0 - x1)) - (0.002 * x3))`; move := `(1.11 * x1)`; accept := `min((-1 * x2), x3)`; credit := `sqrt(x0)`; credit := `sq(relu(x0))`; grant := `((x0 + x1) / (x2 / x0))`; move := `sqrt(x2)`; credit := `max(0.905, relu(x0))`; grant := `((x0 + x1) / (-1 * x1))`; credit := `0`; move := `(0.5 * abs(x0))`; credit := `(0.132 * relu(x0))`; credit := `(relu(x0) - (2 * x0))`; credit := `(0.478 * relu(x0))`; grant := `((x0 + x1) / (x2 / x3))`; credit := `(-1 * max(0.905, relu(x0)))`; grant := `(1 * sq(x2))`; pick := `(x0 - (0.05 * exp(x1)))`; pick := `(relu(x0) - (0.05 * exp(x1)))`; credit := `relu(sign(x0))`; grant := `max((x0 + x1), (x2 + x3))`; pick := `(cos(x0) - (0.05 * x1))`; grant := `relu((x3 / x1))`; credit := `max(max(x0, x2), relu(x0))`; grant := `cos((x0 + x1))`; credit := `sign(x2)`; pick := `((x0 - (0.05 * x1)) - x1)`; grant := `((x0 + x1) * (2 * x1))`; grant := `(x0 + sign(x1))`; credit := `inv((-1 * x0))`; move := `if(gt(x3, x0), x1, relu(if(gt(x2, x1), x2, x3)))`; credit := `relu(x1)`; credit := `max(1.22, relu(x0))`
- **E9.make.raw_self3.s0**: 65 edits measured; kept nothing
  - not kept: credit := `(if(gt(x0, x1), x1, x0) / (x2 / x1))`; credit := `sq(inv(x0))`; move := `(exp(x1) * (2 * x0))`; credit := `exp(x1)`; move := `x1`; move := `(min(-0.5, x0) / log(x0))`; grant := `sign((x1 + x2))`; move := `((-1 * x0) * sq(x1))`; move := `(x2 - x3)`; credit := `(1.99 * relu(x0))`; screen := `(abs(x0) * (x0 + x1))`; grant := `(max(x1, sign(x1)) + x0)`; credit := `(relu(x0) - (1 + x0))`; move := `0.5`; screen := `x0`; credit := `(inv(x1) + relu(x0))`; credit := `(4 * relu(x0))`; screen := `relu(x1)`; credit := `(4.23 * relu(x0))`; move := `((0.5 * x1) / gate(gt(x0, x2), 3))`; grant := `(x2 + (x0 - x1))`; pick := `relu(x4)`; move := `((0.5 * sin(x1)) / gate(gt(x0, x2), 3))`; screen := `x1`; move := `(1.5 / x0)`; move := `(0.045 * x1)`; credit := `if(gt(x0, x2), relu(x0), (x0 + x1))`; pick := `x3`; grant := `x0`; credit := `(5.26 * relu(x0))`; pick := `exp(x3)`; credit := `3`; credit := `(x0 - x1)`; credit := `(1 + gate(gt(2, x1), x1))`; credit := `(-1 * if(gt(x1, -1.5), x2, -0.5))`; screen := `min((x0 + x1), log(x3))`; credit := `(x1 - (1 + gate(gt(2, x1), x1)))`; credit := `(1 + x2)`; credit := `(relu(x0) / sq(x1))`; credit := `(-1 + relu(x0))`; credit := `(relu(x0) + sin(x1))`; pick := `cos(if(gt(x2, x1), x4, x0))`; pick := `(cos(exp(x3)) / (-3 + x1))`; pick := `(4.98 * cos(exp(x3)))`; screen := `min((x0 + x1), log((x2 * x3)))`; credit := `(5.97 * relu(x0))`; credit := `(relu(x0) / (2 - x0))`; move := `(cos(x2) / gate(gt(x0, x2), 3))`; grant := `min((x0 + x1), gate(gt(x0, x1), x0))`; move := `(0.5 * exp(x3))`; pick := `(abs(x3) + exp(x4))`; screen := `min((x0 + x1), relu(x0))`; move := `((0.5 * x1) / exp(x1))`; credit := `(0.56 * relu(x0))`; pick := `(2.7 * cos(exp(x3)))`; move := `((0.5 * x1) / gate(gt(x3, 1.5), x0))`; move := `sq(exp(x3))`; screen := `max(inv(
- **E9.make.raw_self3.s1**: 48 edits measured; kept nothing
  - not kept: grant := `x1`; grant := `-2`; pick := `(0.3 * (x0 - (0.05 * x1)))`; accept := `x1`; accept := `x0`; pick := `(if(gt(x2, x1), x2, x3) * (x0 - (0.05 * x1)))`; move := `0.5`; pick := `(x0 - (-0.0379 * x1))`; screen := `(-1 * if(gt(x3, x3), x1, x0))`; screen := `min(0, min(-2, x2))`; screen := `tanh(x2)`; screen := `min((-1 * if(gt(x3, x3), x1, x0)), (-1 * x3))`; screen := `((1.5 - x0) - sq(x3))`; accept := `gate(gt(x3, x0), x2)`; accept := `cos(x0)`; pick := `exp(x2)`; accept := `(0.002 * x3)`; pick := `(relu(x1) + (x0 - (0.05 * x1)))`; move := `log(x0)`; accept := `(log(x0) * ((x0 - x1) - (0.002 * x3)))`; accept := `max(sin(x3), ((x0 - x1) - (0.002 * x3)))`; screen := `if(gt(x2, x1), x3, tanh(x0))`; pick := `(sq(x0) - (0.05 * x1))`; move := `log((x1 * x2))`; pick := `((if(gt(x2, x1), x2, x3) * (x0 - (0.05 * x1))) / (x2 * x4))`; move := `relu(x1)`; move := `tanh(x0)`; pick := `(0.05 * x1)`; pick := `(x2 / (x4 - x1))`; pick := `(x0 - (x2 / (0.05 * x1)))`; move := `(1.04 * x1)`; move := `x1`; accept := `max(abs(sin(x3)), ((x0 - x1) - (0.002 * x3)))`; move := `sq(x1)`; accept := `((x0 - max((x2 / x1), x1)) - (0.002 * x3))`; move := `gate(gt(x0, x1), x2)`; pick := `cos((x0 / x3))`; screen := `max(0, (x0 - x3))`; move := `(1.05 * x1)`; screen := `(-1 * if(gt(x3, x3), x1, sin(x0)))`; pick := `sq(x3)`; credit := `relu(tanh(x2))`; pick := `(x0 - (0.139 * x1))`; accept := `((x0 - x1) - (0.002 * (x3 - x2)))`; pick := `gate(gt(x4, x2), (-1 / x2))`; move := `cos(x3)`; move := `-0.6`; pick := `((x0 - (0.05 * x1)) / (x3 / x0))`
- **E9.make.raw_self3.s2**: 61 edits measured; kept screen := `(relu(x3) + x0)` (+0.24 +- 0.19); independent test +0.436 +- 0.130: taken
  - not kept: pick := `sin(x0)`; grant := `x0`; credit := `0.878`; move := `(inv(x0) * (0.5 * x1))`; move := `0.5`; credit := `log(sign(x1))`; credit := `(-1 * abs(x2))`; credit := `sign(x1)`; screen := `x3`; move := `((0.5 * x1) / sq(x2))`; screen := `((relu(x3) + x0) * tanh(x0))`; accept := `sign(log(x2))`; move := `(-1 * x2)`; pick := `(if(gt(x1, x0), x1, x0) + (x0 - (0.05 * x1)))`; credit := `min(-0.479, relu(x0))`; pick := `(x0 - (0.05 * (inv(x4) / x1)))`; move := `(0.5 * if(gt(x3, x1), -0.3, x1))`; screen := `tanh(x3)`; screen := `if(gt(x3, x3), 2, x2)`; move := `x3`; pick := `(x0 - x4)`; grant := `(x1 + sin(x0))`; pick := `(0.05 * x1)`; screen := `((relu(x3) + x0) - x0)`; screen := `relu(x3)`; pick := `(x0 - (0.0407 * x1))`; accept := `(0.002 * x3)`; pick := `x4`; pick := `(x0 - (0.155 * x1))`; pick := `tanh(x3)`; pick := `max(gate(gt(x0, -1.5), x0), (x3 - x4))`; move := `exp(x0)`; pick := `(2 * x2)`; credit := `(0.249 * relu(x0))`; accept := `(x0 - x1)`; move := `1`; screen := `((relu(x3) + x0) / (x1 * x3))`; pick := `inv(x4)`; pick := `(x0 - (0.0821 * x1))`; pick := `0.05`; move := `x1`; grant := `inv(x0)`; credit := `(1.78 * relu(x0))`; pick := `36`; accept := `0.002`; credit := `(0.741 * relu(x0))`; accept := `min(exp(x3), x3)`; pick := `0.0196`; accept := `min(3, x2)`; move := `gate(gt(x0, x1), x3)`; grant := `x1`; pick := `log(exp(x1))`; move := `(0.227 * x1)`; move := `(0.0001 * (0.5 * x1))`; move := `(0.327 * x1)`; credit := `(0.322 * relu(x0))`; screen := `((x2 / x0) + gate(gt(x0, x0), x1))`; pick := `(x0 - tanh((0.05 * x1)))`; pick := `x3`; credit := `(2 * x1)`
- **E9.make.rec1.s0**: 38 edits measured; kept nothing
  - not kept: move := `(0.365 * x1)`; credit := `(max(-3, x1) * relu(x0))`; grant := `(relu(x0) * x0)`; credit := `(1.98 * relu(x0))`; move := `(0.46 * x1)`; accept := `max(0.3, x0)`; pick := `(cos(x0) * (x0 - (0.05 * x1)))`; pick := `(x0 - (0.0183 * x1))`; pick := `(-0.333 * (x0 - (0.05 * x1)))`; credit := `max((x2 / x1), inv(x2))`; move := `(-0.156 * x1)`; accept := `((x0 - x1) - (0.00166 * x3))`; grant := `(1.18 * (x0 + x1))`; grant := `(0.811 * (x0 + x1))`; grant := `gate(gt(x2, x0), 0.5)`; credit := `min((-0.5 * x2), relu(x0))`; move := `(1.19 * x1)`; credit := `relu((inv(x1) * x0))`; pick := `(relu(x2) - (0.05 * x1))`; credit := `1`; grant := `(1.5 + x1)`; grant := `gate(gt(x2, x0), 0.571)`; pick := `x1`; pick := `(2 * x0)`; grant := `x1`; grant := `(2.74 * (x0 + x1))`; pick := `(0.05 * x1)`; credit := `(2.45 * relu(x0))`; credit := `x0`; credit := `(1.52 * relu(x0))`; pick := `((x0 - (0.05 * x1)) / sqrt(x2))`; pick := `x0`; grant := `(1.11 * (x0 + x1))`; accept := `((x0 - x1) - (0.00209 * x3))`; grant := `(2.26 * (x0 + x1))`; credit := `min((-1 * x1), relu(x0))`; pick := `(x0 - (0.0196 * x1))`; accept := `abs((2 * x1))`
- **E9.make.rec1.s1**: 26 edits measured; kept pick := `(inv(x3) - (0.05 * x1))` (+0.04 +- 0.03)
  - not kept: credit := `x0`; credit := `(5.24 * relu(x0))`; accept := `((x0 - x1) - (0.002 * inv(x3)))`; credit := `(abs(x2) * x2)`; grant := `(x3 + sin(x1))`; accept := `((x0 - x1) - (0.0035 * x3))`; screen := `x2`; pick := `(x0 - (0.103 * x1))`; pick := `(x0 - (0.0498 * x1))`; grant := `(0.274 * (x0 + x1))`; grant := `(2.51 * (x0 + x1))`; accept := `((if(gt(-3, x1), 3, x0) - x1) - (0.002 * x3))`; accept := `(x2 * sign(x1))`; move := `min((0.5 * x1), relu(x3))`; accept := `(x0 - x1)`; accept := `((x0 - x1) - (0.00398 * x3))`; move := `(1.06 * x1)`; grant := `(0.772 * (x0 + x1))`; accept := `((x0 - x1) - (0.00189 * x3))`; move := `x1`; move := `(0.444 * x1)`; grant := `x0`; move := `(0.634 * x1)`; pick := `(inv(x3) - tanh(x3))`; move := `(-0.137 * x1)`
- **E9.make.rec2.s0**: 36 edits measured; kept pick := `(x0 - (0.0663 * x1))` (+0.06 +- 0.06)
  - not kept: move := `min((0.5 * x1), sqrt(x2))`; accept := `0.002`; accept := `((x0 - x1) - (0.0013 * x3))`; credit := `x0`; pick := `(x0 - (0.053 * x1))`; accept := `((x0 - x1) - (0.000974 * x3))`; move := `min((0.423 * x1), sqrt(x2))`; grant := `(0.885 * (x0 + x1))`; pick := `(x0 - (0.133 * x1))`; move := `x1`; move := `0.5`; accept := `((x0 - x1) - (0.00158 * x3))`; accept := `((x0 - x1) - (0.00438 * x3))`; grant := `(1.19 * (x0 + x1))`; grant := `(2.49 * (x0 + x1))`; credit := `max(max(x0, x1), relu(x0))`; accept := `max((-1 * x3), ((x0 - x1) - (0.002 * x3)))`; grant := `x3`; pick := `x0`; move := `exp(sin(x2))`; move := `max(x1, x3)`; pick := `(x0 - (0.0471 * x1))`; accept := `(0.002 * x3)`; grant := `(0.843 * (x0 + x1))`; move := `(0.601 * x1)`; pick := `(x0 - (0.0526 * x1))`; move := `(0.318 * x1)`; grant := `(2.32 * (x0 + x1))`; grant := `(2.5 * (x0 + x1))`; grant := `(0.752 * (x0 + x1))`; grant := `(1.72 * (x0 + x1))`; grant := `(1.08 * (x0 + x1))`; move := `(0.434 * x1)`; grant := `sq(cos(x3))`; move := `exp(x2)`
- **E9.make.rec2.s1**: 38 edits measured; kept nothing
  - not kept: screen := `-0.436`; screen := `-0.187`; screen := `-0.025`; credit := `x0`; screen := `abs(x2)`; move := `sign(x1)`; screen := `0.166`; accept := `((x0 - x1) - (0.002 * tanh(x3)))`; screen := `max(0, x1)`; move := `(0.56 * x1)`; screen := `max(gate(gt(-0.5, x3), x2), gate(gt(x1, x1), -1))`; screen := `0.159`; screen := `x3`; screen := `-0.307`; screen := `-0.141`; screen := `0.6`; screen := `-0.0597`; screen := `0.52`; screen := `0.146`; screen := `0.344`; credit := `(1.11 * relu(x0))`; screen := `0.5`; credit := `(1.38 * relu(x0))`; screen := `-0.325`; screen := `0.238`; screen := `(-1 * x1)`; screen := `0.157`; screen := `max(0, cos(x1))`; screen := `-0.573`; screen := `0.433`; screen := `0.37`; credit := `(relu(x0) / (x0 * x1))`; screen := `0.264`; screen := `-0.129`; screen := `0.682`; screen := `-0.228`; screen := `-0.765`; screen := `-0.00796`
- **E9.make.rec3.s0**: 37 edits measured; kept nothing
  - not kept: credit := `(1.42 * relu(x0))`; pick := `(x0 - (0.049 * x1))`; move := `(0.185 * x1)`; accept := `((x0 - x1) - (0.00236 * x3))`; move := `1.5`; accept := `x0`; grant := `(1.26 * (x0 + x1))`; move := `(0.798 * x1)`; pick := `(x0 - (0.0539 * x1))`; accept := `((x0 - x1) - (0.00444 * x3))`; accept := `((x0 - x1) - (0.000549 * x3))`; accept := `((x0 - x1) - (0.00263 * x3))`; accept := `(max(x1, x2) / inv(x3))`; credit := `sign((1.42 * relu(x0)))`; accept := `((x0 - x1) - (0.00582 * x3))`; accept := `((x0 - x1) - (0.00227 * x3))`; move := `(0.205 * x1)`; grant := `(relu(x1) + x0)`; accept := `((x0 - x1) - (0.00119 * x3))`; accept := `((x0 - x1) - (0.00114 * x3))`; grant := `(0.901 * (x0 + x1))`; accept := `(gate(gt(-1.5, x3), -0.5) + ((x0 - x1) - (0.002 * x3)))`; credit := `min(inv(x0), (x1 - x2))`; accept := `((x0 - x1) - (0.00207 * x3))`; accept := `((x0 - x1) - (0.00234 * x3))`; move := `tanh(x3)`; credit := `(1.35 * relu(x0))`; pick := `(x0 - (0.0224 * x1))`; grant := `(0.0646 * (x0 + x1))`; grant := `min(cos(x0), inv(x2))`; grant := `(1.63 * (x0 + x1))`; grant := `1.41`; grant := `(0.717 * (x0 + x1))`; pick := `(x0 - (0.0248 * x1))`; accept := `((x0 - x1) - (0.00453 * x3))`; accept := `(log(x3) * ((x0 - x1) - (0.002 * x3)))`; credit := `min(inv(sq(x0)), (x1 - x2))`
- **E9.make.rec3.s1**: 38 edits measured; kept nothing
  - not kept: grant := `(1.32 * (x0 + x1))`; screen := `0.499`; screen := `0.245`; move := `(0.889 * x1)`; screen := `0.562`; screen := `-0.566`; screen := `0.0537`; screen := `-0.129`; grant := `(1.31 * (x0 + x1))`; screen := `0.147`; screen := `-0.355`; screen := `0.0229`; screen := `0.0601`; screen := `-0.213`; screen := `-0.067`; credit := `(1.51 * relu(x0))`; screen := `0.513`; credit := `(0.959 * relu(x0))`; credit := `(2.17 * relu(x0))`; screen := `0.104`; screen := `-0.356`; screen := `0.84`; screen := `-0.199`; screen := `abs(x3)`; screen := `-0.178`; screen := `-0.148`; screen := `-0.117`; screen := `0.248`; screen := `0.336`; screen := `-0.137`; screen := `0.0857`; screen := `0.0395`; screen := `0.317`; credit := `(0.775 * relu(x0))`; screen := `-0.337`; screen := `0.115`; move := `x1`; screen := `-0.563`
- **E9.make.self1.s0**: 58 edits measured; kept nothing
  - not kept: move := `(3.33 * (0.5 * x1))`; move := `x1`; grant := `sin((-1 * x2))`; pick := `x0`; credit := `sqrt(x2)`; move := `(3.33 * (-0.3 / (0.5 * x1)))`; pick := `(x3 * tanh(x0))`; screen := `sqrt(sin(x1))`; pick := `x1`; pick := `x2`; screen := `sqrt(x2)`; credit := `relu(sign(x1))`; credit := `(relu(x0) / (-3 + x0))`; pick := `(x1 + x3)`; accept := `(((x0 - x1) - (0.002 * x3)) - relu(x1))`; pick := `((x0 - (0.05 * x1)) - max(x1, x3))`; pick := `(7.39 - (0.05 * x1))`; pick := `(if(gt(x3, x3), x4, x2) + (x0 - (0.05 * x1)))`; pick := `abs((x3 * tanh(x0)))`; credit := `(if(gt(x0, -1.5), x1, x0) * relu(x0))`; credit := `abs((x1 + x2))`; accept := `(((x0 - x1) - x2) - relu(x1))`; move := `(1.17 * x1)`; credit := `-0.99`; move := `exp(x1)`; move := `(-3 * x3)`; move := `(3.33 * (-0.673 / (0.5 * x1)))`; pick := `0.05`; pick := `sign(x1)`; pick := `0.057`; move := `sq(min(-2, x1))`; screen := `(min(0.3, x1) * x0)`; accept := `gate(gt(x2, x0), x3)`; move := `min(inv(x2), x2)`; accept := `if(gt(x3, -3), -1.5, ((x0 - x1) - (0.002 * x3)))`; move := `0.5`; credit := `(0.662 * relu(x0))`; pick := `((x0 / x4) + (x0 - (0.05 * x1)))`; pick := `((x2 / x0) * (x0 - (0.05 * x1)))`; move := `if(gt(x0, 3), x0, x1)`; credit := `abs(x2)`; credit := `(exp(x2) * relu(x0))`; credit := `sin(x0)`; move := `max(inv(x3), (0.5 * x1))`; pick := `(sign(x1) * (x0 - (0.05 * x1)))`; pick := `(2 + x4)`; move := `(0.6 * x1)`; credit := `(relu(x0) / (1.52 + x0))`; move := `((0.5 * x1) / max(x0, x1))`; move := `(7.39 * (0.5 * x1))`; pick := `(x0 - (0.0394 * x1))`; screen := `((x1 * x3) * x0)`; credit := `1.73`; move := `min((x0 / x2), sign(x2))`; pick := `(x0 + (x0 - (0.05 * x1)))`; move := `(0.246 * x1)`; move := `sqrt(min((x0 / x2), sign(x2)))`; move := `(0.627 * x1)`
- **E9.make.self1.s1**: 48 edits measured; kept move := `if(gt(x3, x2), inv(x2), x2)` (+0.16 +- 0.12); screen := `relu(x0)` (+0.05 +- 0.05); independent test +0.057 +- 0.069: not taken
  - not kept: move := `x2`; grant := `((x0 + x1) * sqrt(x2))`; credit := `log(max(x1, x2))`; grant := `sqrt((x0 + x1))`; pick := `(0.05 * x1)`; accept := `relu(x1)`; move := `exp(x2)`; grant := `sqrt((x0 + sin(x1)))`; grant := `if(gt(x3, x0), sign(x1), 1.5)`; credit := `(1.19 * relu(x0))`; move := `tanh(sin(x3))`; pick := `min(if(gt(x1, x3), 3, x0), (-1 - x2))`; credit := `(max(-0.5, x0) * x0)`; credit := `(0.58 * relu(x0))`; screen := `(relu(x0) / (-0.5 / x1))`; accept := `exp(sq(x3))`; accept := `min(-0.296, ((x0 - x1) - (0.002 * x3)))`; screen := `(x0 + tanh(x1))`; screen := `(gate(gt(x3, x3), 0.5) * x1)`; accept := `cos(log(x0))`; accept := `cos(log(x1))`; move := `min(1, if(gt(x3, x2), inv(x2), x2))`; grant := `(abs(x2) + (x0 + x1))`; accept := `((x0 - x1) - cos((0.002 * x3)))`; move := `(2 + x1)`; credit := `sign(relu(x0))`; credit := `(x2 / (x1 / x2))`; move := `if(gt(x3, x2), x2, inv(x3))`; move := `min(if(gt(x3, x2), inv(x2), x2), (x3 - x1))`; screen := `inv(x3)`; move := `relu(x1)`; credit := `log(max(x0, x1))`; accept := `((x0 * x1) - max(x1, x2))`; accept := `gate(gt(0.3, 0.3), x3)`; credit := `x1`; grant := `((x0 + x1) * relu(x0))`; credit := `x2`; screen := `x0`; move := `relu(x0)`; move := `cos(x2)`; grant := `x1`; move := `sin(cos(x1))`; grant := `(-1 * x1)`; grant := `tanh(log(x0))`; grant := `max((x0 + x1), inv(x1))`; accept := `sin((0.3 * x1))`
- **E9.make.self1.s2**: 55 edits measured; kept grant := `sin(x2)` (+0.09 +- 0.03); grant := `(sin(x2) / x0)` (+0.05 +- 0.04); move := `(inv(x0) * (0.5 * x1))` (+0.04 +- 0.02); independent test -0.057 +- 0.078: not taken
  - not kept: grant := `sq(x1)`; grant := `((-1 * x2) + sin(x2))`; move := `0.5`; credit := `(x0 - x1)`; screen := `(x0 / max(x0, x1))`; pick := `0.05`; screen := `(x0 / (-1 * x1))`; move := `(0.264 * x1)`; credit := `-0.997`; pick := `0.0476`; move := `inv(x3)`; pick := `-0.0387`; move := `((0.5 * x1) + x0)`; accept := `x1`; pick := `min(1, tanh(x3))`; move := `(1.59 * x1)`; move := `0.27`; move := `(0.338 * x1)`; pick := `((x0 - (0.05 * x1)) + (x4 - x1))`; credit := `(0.494 * relu(x0))`; accept := `exp(x0)`; move := `cos(x1)`; move := `max(exp(x2), (0.5 * x1))`; grant := `x2`; move := `(0.753 * x1)`; grant := `(max(x1, x2) / x0)`; move := `min((-1 * x3), (0.5 * x1))`; move := `((0.5 * x1) * x3)`; move := `(gate(gt(1, x1), x3) * (0.5 * x1))`; pick := `0.061`; credit := `(relu(x0) - log(x1))`; pick := `((x0 - (0.05 * x1)) / max(x0, x3))`; move := `min(-2, (0.5 * x1))`; move := `x1`; accept := `exp(x1)`; screen := `max(cos(x2), x0)`; move := `-0.672`; screen := `sq(sin(x2))`; pick := `((x0 - (0.05 * x1)) / x3)`; move := `((0.5 * x1) + sq(x2))`; accept := `inv(x3)`; credit := `sqrt(x0)`; move := `((0.5 * x1) / x3)`; credit := `abs(x1)`; move := `sign(x1)`; pick := `((x0 - (0.05 * x1)) - abs(x0))`; move := `(-0.393 * x1)`; credit := `(1.5 * relu(x0))`; credit := `-6.06`; move := `x2`; screen := `x3`; credit := `abs(x0)`
- **E9.make.self2.s0**: 8 edits measured; kept nothing
  - not kept: grant := `(-1 * x1)`; screen := `((x1 * x3) * x0)`; screen := `sign(x0)`; screen := `((x1 * x3) * tanh(x0))`; credit := `max(relu(x0), sign(x1))`; credit := `0.955`; screen := `-0.693`; screen := `((x1 * sq(x2)) * tanh(x0))`
- **E9.make.self2.s1**: 43 edits measured; kept grant := `x0` (+0.06 +- 0.05); move := `inv(x2)` (+0.03 +- 0.01); independent test +0.027 +- 0.051: not taken
  - not kept: screen := `(relu(x0) * x0)`; accept := `(sqrt(x3) * ((x0 - x1) - (0.002 * x3)))`; move := `0.5`; move := `x1`; accept := `(abs(x2) + ((x0 - x1) - (0.002 * x3)))`; credit := `(x0 * sqrt(x2))`; credit := `tanh(x0)`; credit := `(x0 + tanh(x0))`; credit := `(x0 + tanh(sqrt(x0)))`; accept := `tanh(x1)`; credit := `sign(relu(x0))`; move := `max(1, x3)`; credit := `(1.38 * relu(x0))`; pick := `x1`; move := `0.997`; move := `(inv(x1) * (0.5 * x1))`; pick := `0.05`; pick := `(0.05 * x1)`; credit := `(0.862 * relu(x0))`; move := `(sqrt(x0) - (0.5 * x1))`; credit := `relu(sin(x0))`; accept := `x1`; move := `max((0.5 * x1), x3)`; credit := `(x1 + tanh(x0))`; credit := `((x0 + x2) * relu(x0))`; move := `max((0.5 * x1), sqrt(x0))`; move := `max((0.5 * x1), relu(x3))`; credit := `sq(relu(x0))`; accept := `x3`; credit := `(1.02 * relu(x0))`; credit := `(x0 + tanh(gate(gt(x2, x0), sqrt(x0))))`; move := `max((0.5 * x1), sign(x3))`; move := `max(inv(x1), sqrt(x1))`; move := `inv(x1)`; accept := `(0.548 + ((x0 - x1) - (0.002 * x3)))`; move := `relu(inv(x1))`; credit := `(0.99 * relu(x0))`; move := `x2`; credit := `min(relu(x0), sqrt(x0))`; pick := `0.369`; credit := `(1.03 * relu(x0))`
- **E9.make.self2.s2**: 43 edits measured; kept nothing
  - not kept: grant := `(inv(x0) * min(0.5, x2))`; grant := `(x0 + x2)`; grant := `x1`; move := `x1`; credit := `(relu(x0) - (-0.333 * x0))`; credit := `(1.41 * relu(x0))`; credit := `(relu(x0) - (-0.463 * x0))`; credit := `((log(x0) * relu(x0)) - (-0.463 * x0))`; grant := `sin(sin(x2))`; credit := `sin(sin(x0))`; grant := `x0`; move := `(min(x0, x2) + x1)`; move := `(0.638 * x1)`; move := `(0.734 * x1)`; move := `0.5`; move := `1.5`; pick := `0.05`; screen := `min(cos(x2), x0)`; move := `0.691`; pick := `(0.05 * x1)`; grant := `(abs(x0) * (x0 + x1))`; credit := `min(relu(x0), tanh(x0))`; move := `(0.742 * x1)`; screen := `min(gate(gt(x1, x1), 0.3), x0)`; credit := `(1.48 * relu(x0))`; accept := `x1`; credit := `(0.99 + relu(x0))`; move := `(0.738 * x1)`; grant := `((0.3 + x0) + x0)`; move := `(0.737 * x1)`; move := `sign(sqrt(x2))`; credit := `max(cos(x0), relu(x0))`; move := `cos((0.3 * x0))`; move := `2.16`; credit := `(x0 / sin(x0))`; grant := `(-0.5 + x0)`; accept := `x3`; screen := `min(x0, tanh(x2))`; grant := `min((x0 + x1), min(-1.5, x1))`; credit := `exp(cos(x0))`; screen := `min(x0, tanh(cos(x2)))`; grant := `((x0 + x1) + (-1 * x1))`; move := `(0.704 * x1)`
- **E9.make.self3.s0**: 41 edits measured; kept credit := `max(0.5, relu(x0))` (+0.06 +- 0.04); independent test +0.005 +- 0.014: not taken
  - not kept: accept := `((x0 - x1) - (0.000582 * x3))`; accept := `((x0 - x1) - (-0.000899 * x3))`; accept := `(x0 - x1)`; accept := `x1`; accept := `((x0 - x1) - (-0.006 * x3))`; accept := `((x0 + x2) - x1)`; accept := `((x0 - x1) - (0.000552 * x3))`; accept := `((x0 - x1) - (-0.00611 * x3))`; accept := `(((x0 - x1) - (0.002 * x3)) + tanh(x2))`; accept := `((x0 - (-1 * x1)) - (0.002 * x3))`; accept := `((x0 - x1) - (-0.00611 * relu(x3)))`; accept := `x0`; move := `x1`; accept := `(0.002 * x3)`; pick := `(x0 - (-0.109 * x1))`; grant := `(x1 + sin(x0))`; move := `(1.05 * x1)`; screen := `sin(x0)`; accept := `x3`; pick := `(x0 - (-0.109 * gate(gt(x2, x2), x2)))`; pick := `inv(inv(x2))`; grant := `(x1 + sin(tanh(x0)))`; accept := `0.002`; screen := `tanh(sin(x0))`; move := `(0.947 * x1)`; move := `sign(sq(x2))`; credit := `min(0.667, sqrt(x2))`; accept := `0.00468`; pick := `(0.3 + (x0 - (-0.109 * gate(gt(x2, x2), x2))))`; move := `2`; move := `sqrt(x1)`; credit := `max(0.5, max(log(x2), relu(x0)))`; credit := `max(0.5, max(relu(x0), sign(log(x2))))`; move := `0.223`; credit := `relu(x0)`; pick := `(0.05 * x1)`; credit := `(-0.09 + max(0.5, relu(x0)))`; accept := `(-0.002 * x3)`; grant := `x1`; move := `1.45`
- **E9.make.self3.s1**: 30 edits measured; kept nothing
  - not kept: accept := `(-0.368 + x1)`; pick := `tanh(x2)`; screen := `relu(x0)`; move := `cos(sqrt(x2))`; screen := `max(0.296, x0)`; screen := `sin(relu(x0))`; move := `abs(cos(sqrt(x2)))`; screen := `max(gate(gt(-3, x2), -0.3), x0)`; grant := `(x0 + tanh(x1))`; grant := `(x0 + sin(tanh(x1)))`; pick := `0.05`; pick := `(gate(gt(x2, x4), x2) - (0.05 * x1))`; grant := `(sin(x0) + sin(tanh(x1)))`; move := `sin(exp(x2))`; grant := `(x0 + sin(sin(tanh(x1))))`; pick := `if(gt(x2, x4), x0, gate(gt(x2, x3), x3))`; pick := `min(2, gate(gt(x4, x3), x0))`; move := `max(cos(x2), (0.5 * x1))`; grant := `(x0 + sin(relu(sin(tanh(x1)))))`; pick := `x1`; grant := `sin(x0)`; screen := `sin(relu(sin(x0)))`; grant := `x0`; grant := `(2 * x0)`; screen := `sin(relu(gate(gt(x1, x2), x0)))`; screen := `min(x0, sq(x3))`; grant := `(if(gt(x0, 0.5), x0, tanh(x1)) + x0)`; accept := `(relu(x2) + ((x0 - x1) - (0.002 * x3)))`; accept := `(x0 - x1)`; screen := `sin(x0)`
- **E9.make.self3.s2**: 35 edits measured; kept nothing
  - not kept: screen := `(x0 - inv(x1))`; accept := `x0`; grant := `relu(x2)`; grant := `(2 * x0)`; accept := `log(x0)`; grant := `(3.23 * x0)`; credit := `2`; accept := `((x0 - x1) - exp((0.002 * x3)))`; screen := `(x0 - relu(x0))`; move := `(0.765 * x1)`; credit := `max(3, x0)`; move := `(cos(x2) + (0.5 * x1))`; pick := `x1`; credit := `(1.17 * relu(x0))`; move := `(1 + cos(x2))`; move := `(cos(x2) + (0.5 * x2))`; pick := `(0.05 * x1)`; pick := `x0`; accept := `((x0 - x1) - (0.00587 * x3))`; move := `x1`; grant := `(gate(gt(x1, x0), -2) + x0)`; screen := `0`; accept := `((x0 - x1) - (0.0132 * x3))`; credit := `9`; credit := `relu(if(gt(x2, x2), x2, 2))`; accept := `((x0 - x1) - (0.00895 * x3))`; screen := `sin(x0)`; move := `0.5`; pick := `relu(x0)`; grant := `((x0 + x1) - gate(gt(-0.3, -2), x1))`; pick := `(-1 * x0)`; screen := `(x0 + sin(x1))`; pick := `0.05`; pick := `max((2 * x0), (x0 - (0.05 * x1)))`; screen := `(x0 - sqrt(relu(x0)))`
