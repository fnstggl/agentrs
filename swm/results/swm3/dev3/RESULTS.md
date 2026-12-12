# RESULTS — follow-up D3 (PREREG.md in this directory, amendment 1)

Same 35 probe tasks x 2 repetitions as D2, frozen, no new learning: four new arms on the store learned in D2. All 280
units completed after the rerun of 79 episodes lost to a host network outage (amendment 1; those rows are kept,
labelled `infra_error`, and not counted). Reference arms are D2's (not interleaved in time). DeepSeek spend $2.37.

| arm | score | success | actions | api_search | errors | prompt tok | $/task |
|---|---|---|---|---|---|---|---|
| plain (D2) | 0.733 | 0.357 | 35.5 | 13.3 | 2.8 | 430k | 0.0080 |
| fresh2 (D2) | 0.786 | 0.457 | 37.4 | 13.7 | 2.6 | 475k | 0.0086 |
| notes (D2) | 0.826 | 0.571 | 32.7 | 9.3 | 1.4 | 307k | 0.0065 |
| r2 (D2: learned store as originally served) | 0.734 | 0.429 | 34.3 | 9.6 | 1.5 | 329k | 0.0069 |
| r1ctl (D2: earlier store) | 0.823 | 0.514 | 36.8 | 10.5 | 2.2 | 402k | 0.0075 |
| nr: store present, nothing served | 0.768 | 0.400 | 33.1 | 12.2 | 2.1 | 378k | 0.0076 |
| r2g: gate fix, procedure channel off | 0.788 | 0.557 | 40.0 | 10.6 | 2.1 | 404k | 0.0078 |
| r2gp: r2g + principles preamble | 0.818 | 0.529 | 43.6 | 10.8 | 2.5 | 470k | 0.0087 |
| pre: preamble only | 0.806 | 0.486 | 42.6 | 13.9 | 3.4 | 504k | 0.0091 |

| hypothesis | difference [CI95] | verdict by the registered rule |
|---|---|---|
| H1 nr − r2 (store as served was harmful) | +0.034 [−0.036, +0.108] | NOT SUPPORTED |
| H2 r2g − r2 (gate fix removes the harm) | +0.053 [+0.001, +0.110] | SUPPORTED (lower bound barely above 0) |
| H3a r2gp − r2g (principles add) | +0.031 [−0.042, +0.113] | NOT SUPPORTED |
| H3b pre − plain | +0.074 [−0.015, +0.170] | INCONCLUSIVE |
| H4a r2gp − fresh2 | +0.032 [−0.027, +0.097] | NOT SUPPORTED |
| H4b r2gp − plain | +0.086 [−0.001, +0.183] | INCONCLUSIVE |
| H5 r2gp − notes (descriptive) | −0.007 [−0.070, +0.059] | no difference shown |
| H5 pre − notes (descriptive) | −0.019 [−0.098, +0.069] | no difference shown |

Not pre-registered: r2gp − r2 +0.084 [+0.008, +0.170]; r2gp − r1ctl −0.005 [−0.061, +0.060];
success rate r2g − plain +0.200 [+0.057, +0.343], r2gp − plain +0.171 [+0.029, +0.314].

Reading: with the gate fix, the procedure channel off and a nine-line principles preamble, the same learned store
moves from 0.734 to 0.818, level with the notes baseline (0.826) and the earlier store (0.823). The registered
decision rule for scaling (H4 SUPPORTED on both comparisons) is NOT met: against fresh2 the gain is small and
against plain the interval's lower bound is −0.001. The repaired arms also lost the efficiency advantage: they take
more actions and tokens than plain (43.6 actions, 470k tokens, $0.0087 per task for r2gp vs 32.7, 307k, $0.0065
for notes) — turning the "stop reading, make the writes" procedures off removed the action savings together with
the harm. No scaling on AutomationBench; the work moves to ServeLearnBench (primary benchmark) and to skills.
