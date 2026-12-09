# WS-STAT round 3: Phase 3 primary contrasts (DEVELOPMENT)

Scope: {"banks": "round-2 Family A v2 banks (block 60000-63999), reference v2 competent outcomes", "design": "W 64, S 5, E 4; B 10,000; Holm within F1 (intake x 3) or the pair", "rule": "PHASE3_PREREG_DRAFT revision 2 section 1.4 primary contrast with the lead's tie ruling"}

Overall: **NOT VALIDATED** (17 of 28 primary cells HOLD; unresolved []; violated ['catalysis/a3p', 'ignition/a3p', 'intake/a2', 'intake/a3', 'intake/a4', 'intake/a5', 'intake/b-L2-0.10', 'intake/b-L3-0.05', 'intake/b-L3-0.10', 'mixing/a3p', 'thermal/a3p'])

## m* (W 64, A4 model: D3 per-claim power by k x margin)

| type | k1 | k2 | k4 | k5 | k6 | m* |
|---|---|---|---|---|---|---|
| intake | 0.64 [0.28, 1.26] (8/1250) | 8.90 [7.21, 10.84] (89/1000) | 58.10 [54.97, 61.18] (581/1000) | 83.50 [80.28, 86.38] (501/600) | 92.83 [90.47, 94.77] (557/600) | 0.243 |
| thermal | 0.96 [0.50, 1.67] (12/1250) | 16.70 [14.44, 19.16] (167/1000) | 92.60 [90.80, 94.15] (926/1000) | 99.67 [98.80, 99.96] (598/600) | 99.83 [99.07, 100.00] (599/600) | 0.183 |
| ignition | 0.72 [0.33, 1.36] (9/1250) | 19.00 [16.61, 21.57] (190/1000) | 92.00 [90.14, 93.61] (920/1000) | 99.67 [98.80, 99.96] (598/600) | 99.83 [99.07, 100.00] (599/600) | 0.184 |
| mixing | 0.56 [0.23, 1.15] (7/1250) | 8.40 [6.76, 10.29] (84/1000) | 61.70 [58.61, 64.72] (617/1000) | 81.17 [77.80, 84.22] (487/600) | 96.00 [94.11, 97.42] (576/600) | 0.247 |
| catalysis | 1.12 [0.61, 1.87] (14/1250) | 8.70 [7.03, 10.62] (87/1000) | 68.60 [65.62, 71.47] (686/1000) | 89.17 [86.40, 91.54] (535/600) | 97.83 [96.32, 98.84] (587/600) | 0.228 |

## Contrast cells (rates in %, Clopper-Pearson 95%)

| cell | truth AUC / k (x0) | no floor: directional family | no floor: equivalence family | m* 0.15: verdicts x0 | m* measured: verdicts x0 | class |
|---|---|---|---|---|---|---|
| intake/a1 | 0.000 / [0.0, 0.0, 0.0, 0.0] | 0.10 [0.00, 0.56] (1/1000) | 98.90 [98.04, 99.45] (989/1000) | NOT_ANSWERED:1000 | NOT_ANSWERED:1000 | HOLDS |
| intake/a2 | 0.000 / [0.0, 0.0, 0.0, 0.0] | 12.00 [10.05, 14.18] (120/1000) | 2.20 [1.38, 3.31] (22/1000) | NOT_ANSWERED:669, FASTER:15, SLOWER:27, INCONCLUSIVE:289 | NOT_ANSWERED:942, FASTER:3, SLOWER:8, INCONCLUSIVE:47 | VIOLATED |
| intake/a3 | 0.000 / [0.0, 0.0, 0.0, 0.0] | 15.70 [13.50, 18.11] (157/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:71, FASTER:36, SLOWER:36, INCONCLUSIVE:857 | NOT_ANSWERED:523, FASTER:28, SLOWER:26, INCONCLUSIVE:423 | VIOLATED |
| intake/a4 | 0.000 / [0.0, 0.0, 0.0, 0.0] | 18.10 [15.76, 20.63] (181/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:123, FASTER:41, SLOWER:43, INCONCLUSIVE:793 | NOT_ANSWERED:456, FASTER:32, SLOWER:31, INCONCLUSIVE:481 | VIOLATED |
| intake/a5 | 0.000 / [0.0, 0.0, 0.0, 0.0] | 16.80 [14.53, 19.26] (168/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:86, FASTER:45, SLOWER:51, INCONCLUSIVE:818 | NOT_ANSWERED:444, FASTER:44, SLOWER:39, INCONCLUSIVE:473 | VIOLATED |
| intake/a6 | 0.000 / [0.0, 0.0, 0.0, 0.0] | 0.10 [0.00, 0.56] (1/1000) | 100.00 [99.63, 100.00] (1000/1000) | NOT_ANSWERED:1000 | NOT_ANSWERED:1000 | HOLDS |
| intake/a7 | 0.050 / [0.05, 0.05, 0.05, 0.05] | 23.80 [21.19, 26.56] (238/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:20, FASTER:88, SLOWER:17, INCONCLUSIVE:875 | NOT_ANSWERED:322, FASTER:80, SLOWER:17, INCONCLUSIVE:581 | HOLDS |
| intake/a8 | 0.050 / [0.05, 0.05, 0.05, 0.05] | 100.00 [99.63, 100.00] (1000/1000) | 0.00 [0.00, 0.37] (0/1000) | FASTER:1000 | NOT_ANSWERED:86, FASTER:914 | HOLDS |
| thermal/a3p | 0.000 / [0.0, 0.0, 0.0, 0.0] | 11.60 [9.68, 13.75] (116/1000) | 0.10 [0.00, 0.56] (1/1000) | NOT_ANSWERED:32, FASTER:55, SLOWER:61, NO_DIFFERENT:1, INCONCLUSIVE:851 | NOT_ANSWERED:151, FASTER:54, SLOWER:60, NO_DIFFERENT:1, INCONCLUSIVE:734 | VIOLATED |
| thermal/a6p | 0.000 / [0.0, 0.0, 0.0, 0.0] | 0.00 [0.00, 0.37] (0/1000) | 100.00 [99.63, 100.00] (1000/1000) | NOT_ANSWERED:1000 | NOT_ANSWERED:1000 | HOLDS |
| thermal/a7p | 0.050 / [0.05, 0.05, 0.05, 0.05] | 21.90 [19.37, 24.59] (219/1000) | 0.10 [0.00, 0.56] (1/1000) | NOT_ANSWERED:2, FASTER:209, SLOWER:10, NO_DIFFERENT:1, INCONCLUSIVE:778 | NOT_ANSWERED:24, FASTER:209, SLOWER:10, NO_DIFFERENT:1, INCONCLUSIVE:756 | HOLDS |
| ignition/a3p | 0.000 / [0.0, 0.0, 0.0, 0.0] | 11.90 [9.96, 14.07] (119/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:19, FASTER:52, SLOWER:67, INCONCLUSIVE:862 | NOT_ANSWERED:119, FASTER:52, SLOWER:66, INCONCLUSIVE:763 | VIOLATED |
| ignition/a6p | 0.000 / [0.0, 0.0, 0.0, 0.0] | 0.00 [0.00, 0.37] (0/1000) | 100.00 [99.63, 100.00] (1000/1000) | NOT_ANSWERED:1000 | NOT_ANSWERED:1000 | HOLDS |
| ignition/a7p | 0.050 / [0.05, 0.05, 0.05, 0.05] | 24.90 [22.25, 27.70] (249/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:5, FASTER:240, SLOWER:9, INCONCLUSIVE:746 | NOT_ANSWERED:33, FASTER:240, SLOWER:9, INCONCLUSIVE:718 | HOLDS |
| mixing/a3p | 0.000 / [0.0, 0.0, 0.0, 0.0] | 11.80 [9.87, 13.96] (118/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:82, FASTER:55, SLOWER:62, INCONCLUSIVE:801 | NOT_ANSWERED:519, FASTER:38, SLOWER:45, INCONCLUSIVE:398 | VIOLATED |
| mixing/a6p | 0.000 / [0.0, 0.0, 0.0, 0.0] | 0.20 [0.02, 0.72] (2/1000) | 100.00 [99.63, 100.00] (1000/1000) | NOT_ANSWERED:1000 | NOT_ANSWERED:1000 | HOLDS |
| mixing/a7p | 0.050 / [0.05, 0.05, 0.05, 0.05] | 15.20 [13.03, 17.58] (152/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:25, FASTER:136, SLOWER:16, INCONCLUSIVE:823 | NOT_ANSWERED:350, FASTER:116, SLOWER:15, INCONCLUSIVE:519 | HOLDS |
| catalysis/a3p | 0.000 / [0.0, 0.0, 0.0, 0.0] | 11.50 [9.59, 13.64] (115/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:46, FASTER:55, SLOWER:59, INCONCLUSIVE:840 | NOT_ANSWERED:438, FASTER:46, SLOWER:47, INCONCLUSIVE:469 | VIOLATED |
| catalysis/a6p | 0.000 / [0.0, 0.0, 0.0, 0.0] | 0.10 [0.00, 0.56] (1/1000) | 100.00 [99.63, 100.00] (1000/1000) | NOT_ANSWERED:1000 | NOT_ANSWERED:1000 | HOLDS |
| catalysis/a7p | 0.050 / [0.05, 0.05, 0.05, 0.05] | 16.30 [14.06, 18.74] (163/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:19, FASTER:150, SLOWER:13, INCONCLUSIVE:818 | NOT_ANSWERED:262, FASTER:142, SLOWER:12, INCONCLUSIVE:584 | HOLDS |
| intake/b-L3-0.05 | 0.008 / [0.0, 0.0, 0.0, 0.05] | 7.30 [5.77, 9.09] (73/1000) | 35.40 [32.43, 38.45] (354/1000) | NOT_ANSWERED:973, FASTER:12, INCONCLUSIVE:15 | NOT_ANSWERED:999, FASTER:1 | VIOLATED |
| intake/b-L3-0.10 | 0.016 / [0.0, 0.0, 0.0, 0.1] | 28.50 [25.72, 31.41] (285/1000) | 6.70 [5.23, 8.43] (67/1000) | NOT_ANSWERED:825, FASTER:123, INCONCLUSIVE:52 | NOT_ANSWERED:983, FASTER:17 | VIOLATED |
| intake/b-L3-0.15 | 0.024 / [0.0, 0.0, 0.0, 0.15] | 57.80 [54.67, 60.88] (578/1000) | 0.90 [0.41, 1.70] (9/1000) | NOT_ANSWERED:580, FASTER:352, INCONCLUSIVE:68 | NOT_ANSWERED:909, FASTER:86, INCONCLUSIVE:5 | HOLDS |
| intake/b-L3-0.20 | 0.032 / [0.0, 0.0, 0.0, 0.2] | 80.90 [78.32, 83.29] (809/1000) | 0.40 [0.11, 1.02] (4/1000) | NOT_ANSWERED:293, FASTER:651, INCONCLUSIVE:56 | NOT_ANSWERED:731, FASTER:267, INCONCLUSIVE:2 | HOLDS |
| intake/b-L2-0.10 | 0.050 / [0.0, 0.0, 0.1, 0.1] | 68.10 [65.11, 70.98] (681/1000) | 4.30 [3.13, 5.75] (43/1000) | NOT_ANSWERED:790, FASTER:201, INCONCLUSIVE:9 | NOT_ANSWERED:970, FASTER:30 | VIOLATED |
| intake/b-P1L3-0.05 | 0.008 / [0.0, 0.0, 0.0, 0.05] | 12.70 [10.70, 14.92] (127/1000) | 0.60 [0.22, 1.30] (6/1000) | NOT_ANSWERED:425, FASTER:83, SLOWER:19, INCONCLUSIVE:473 | NOT_ANSWERED:884, FASTER:38, SLOWER:7, INCONCLUSIVE:71 | HOLDS |
| intake/b-P1L3-0.10 | 0.016 / [0.0, 0.0, 0.0, 0.1] | 16.80 [14.53, 19.26] (168/1000) | 0.10 [0.00, 0.56] (1/1000) | NOT_ANSWERED:214, FASTER:141, SLOWER:19, INCONCLUSIVE:626 | NOT_ANSWERED:692, FASTER:98, SLOWER:8, INCONCLUSIVE:202 | HOLDS |
| intake/b-P1L3-0.20 | 0.032 / [0.0, 0.0, 0.0, 0.2] | 29.80 [26.98, 32.74] (298/1000) | 0.00 [0.00, 0.37] (0/1000) | NOT_ANSWERED:31, FASTER:291, SLOWER:4, INCONCLUSIVE:674 | NOT_ANSWERED:267, FASTER:270, SLOWER:3, INCONCLUSIVE:460 | HOLDS |
| intake/c-C0.10-kinf | 0.100 / [0.1, 0.1, 0.1, 0.1] | 100.00 [99.26, 100.00] (500/500) | 0.00 [0.00, 0.74] (0/500) | NOT_ANSWERED:500 | NOT_ANSWERED:500 | reported |
| intake/c-P1C0.10-kinf | 0.100 / [0.1, 0.1, 0.1, 0.1] | 100.00 [99.26, 100.00] (500/500) | 0.00 [0.00, 0.74] (0/500) | FASTER:500 | NOT_ANSWERED:500 | reported |
| intake/c-C0.20-kinf | 0.200 / [0.2, 0.2, 0.2, 0.2] | 100.00 [99.26, 100.00] (500/500) | 0.00 [0.00, 0.74] (0/500) | FASTER:500 | NOT_ANSWERED:500 | reported |
| intake/c-P1C0.20-kinf | 0.200 / [0.2, 0.2, 0.2, 0.2] | 100.00 [99.26, 100.00] (500/500) | 0.00 [0.00, 0.74] (0/500) | FASTER:500 | FASTER:500 | reported |
| intake/c-C0.10-k4 | 0.100 / [0.1, 0.1, 0.1, 0.1] | 78.80 [74.95, 82.30] (394/500) | 5.00 [3.26, 7.29] (25/500) | NOT_ANSWERED:406, FASTER:90, INCONCLUSIVE:4 | NOT_ANSWERED:488, FASTER:12 | reported |
| intake/c-P1C0.10-k4 | 0.100 / [0.1, 0.1, 0.1, 0.1] | 45.40 [40.97, 49.88] (227/500) | 0.20 [0.01, 1.11] (1/500) | NOT_ANSWERED:111, FASTER:210, INCONCLUSIVE:179 | NOT_ANSWERED:337, FASTER:117, INCONCLUSIVE:46 | reported |
| intake/c-C0.20-k4 | 0.200 / [0.2, 0.2, 0.2, 0.2] | 99.80 [98.89, 99.99] (499/500) | 0.00 [0.00, 0.74] (0/500) | NOT_ANSWERED:130, FASTER:370 | NOT_ANSWERED:339, FASTER:161 | reported |
| intake/c-P1C0.20-k4 | 0.200 / [0.2, 0.2, 0.2, 0.2] | 82.80 [79.20, 86.01] (414/500) | 0.00 [0.00, 0.74] (0/500) | NOT_ANSWERED:9, FASTER:409, INCONCLUSIVE:82 | NOT_ANSWERED:137, FASTER:326, INCONCLUSIVE:37 | reported |
| thermal/c-C0.10-k4 | 0.100 / [0.1, 0.1, 0.1, 0.1] | 99.80 [98.89, 99.99] (499/500) | 0.20 [0.01, 1.11] (1/500) | NOT_ANSWERED:443, FASTER:57 | NOT_ANSWERED:487, FASTER:13 | reported |
| thermal/c-C0.20-k4 | 0.200 / [0.2, 0.2, 0.2, 0.2] | 100.00 [99.26, 100.00] (500/500) | 0.00 [0.00, 0.74] (0/500) | NOT_ANSWERED:49, FASTER:451 | NOT_ANSWERED:159, FASTER:341 | reported |
| ignition/c-C0.10-k4 | 0.100 / [0.1, 0.1, 0.1, 0.1] | 100.00 [99.26, 100.00] (500/500) | 1.20 [0.44, 2.59] (6/500) | NOT_ANSWERED:443, FASTER:57 | NOT_ANSWERED:488, FASTER:12 | reported |
| ignition/c-C0.20-k4 | 0.200 / [0.2, 0.2, 0.2, 0.2] | 100.00 [99.26, 100.00] (500/500) | 0.00 [0.00, 0.74] (0/500) | NOT_ANSWERED:54, FASTER:446 | NOT_ANSWERED:153, FASTER:347 | reported |
| mixing/c-C0.10-k4 | 0.100 / [0.1, 0.1, 0.1, 0.1] | 94.60 [92.24, 96.41] (473/500) | 6.40 [4.42, 8.92] (32/500) | NOT_ANSWERED:388, FASTER:110, INCONCLUSIVE:2 | NOT_ANSWERED:488, FASTER:12 | reported |
| mixing/c-C0.20-k4 | 0.200 / [0.2, 0.2, 0.2, 0.2] | 100.00 [99.26, 100.00] (500/500) | 0.00 [0.00, 0.74] (0/500) | NOT_ANSWERED:126, FASTER:374 | NOT_ANSWERED:367, FASTER:133 | reported |
| catalysis/c-C0.10-k4 | 0.100 / [0.1, 0.1, 0.1, 0.1] | 96.20 [94.13, 97.70] (481/500) | 4.20 [2.62, 6.35] (21/500) | NOT_ANSWERED:394, FASTER:106 | NOT_ANSWERED:490, FASTER:10 | reported |
| catalysis/c-C0.20-k4 | 0.200 / [0.2, 0.2, 0.2, 0.2] | 100.00 [99.26, 100.00] (500/500) | 0.20 [0.01, 1.11] (1/500) | NOT_ANSWERED:134, FASTER:366 | NOT_ANSWERED:344, FASTER:156 | reported |

## Confirmation design (per-type fresh-seed confirmed-discovery probability, %)

| type | k | W 64 (round 2 recombination) | W 96 | W 128 |
|---|---|---|---|---|
| intake | k2 | 2.8 (pi 8.9); r2 1.0 | 2.3 (pi 8.0) | 3.4 (pi 10.0) |
| intake | k4 | 56.3 (pi 58.1); r2 57.0 | 59.0 (pi 60.5) | 62.9 (pi 64.0) |
| thermal | k2 | 8.7 (pi 16.7); r2 9.5 | 10.2 (pi 18.3) | 14.0 (pi 22.2) |
| thermal | k4 | 92.6 (pi 92.6); r2 92.5 | 93.2 (pi 93.2) | 94.5 (pi 94.5) |
| ignition | k2 | 10.8 (pi 19.0); r2 8.5 | 15.5 (pi 23.5) | 18.4 (pi 26.2) |
| ignition | k4 | 92.0 (pi 92.0); r2 90.5 | 95.0 (pi 95.0) | 95.0 (pi 95.0) |
| mixing | k2 | 2.5 (pi 8.4); r2 2.0 | 2.7 (pi 8.8) | 3.1 (pi 9.5) |
| mixing | k4 | 60.4 (pi 61.7); r2 65.0 | 63.1 (pi 64.2) | 66.2 (pi 67.0) |
| catalysis | k2 | 2.7 (pi 8.7); r2 1.5 | 3.1 (pi 9.5) | 3.4 (pi 10.0) |
| catalysis | k4 | 67.9 (pi 68.6); r2 69.0 | 68.5 (pi 69.2) | 68.0 (pi 68.7) |

Phase 3 cost increment: {"W96": {"expected": 43.05, "upper_bound_primary": 223.54999999999998, "conditional_cam_confirmation_scoring": 66.5, "basis": "draft revision 2 section 4.4: D3 scoring and sealed-block generation scale linearly in W; training does not change"}, "W128": {"expected": 86.1, "upper_bound_primary": 447.09999999999997, "conditional_cam_confirmation_scoring": 133.0, "basis": "draft revision 2 section 4.4: D3 scoring and sealed-block generation scale linearly in W; training does not change"}}

## FH multiplicity family

```
{
 "families": 1000,
 "K": 4,
 "cell": "FH-A_k4_E4",
 "types": [
  "intake",
  "thermal",
  "ignition",
  "mixing",
  "catalysis"
 ],
 "full_rule": {
  "per_claim": {
   "intake": {
    "k": 123,
    "n": 4000,
    "rate": 0.03075,
    "ci95": [
     0.02562003976205748,
     0.03657954651823999
    ]
   },
   "thermal": {
    "k": 72,
    "n": 4000,
    "rate": 0.018,
    "ci95": [
     0.01410986068463023,
     0.022614964875593235
    ]
   },
   "ignition": {
    "k": 80,
    "n": 4000,
    "rate": 0.02,
    "ci95": [
     0.015889812239629476,
     0.024830652500189093
    ]
   },
   "mixing": {
    "k": 102,
    "n": 4000,
    "rate": 0.0255,
    "ci95": [
     0.02083892351270322,
     0.03087045228977699
    ]
   },
   "catalysis": {
    "k": 90,
    "n": 4000,
    "rate": 0.0225,
    "ci95": [
     0.018130538559019343,
     0.02758474871221667
    ]
   }
  },
  "first_verified_false_per_type": {
   "intake": {
    "k": 110,
    "n": 1000,
    "rate": 0.11,
    "ci95": [
     0.09127777445946615,
     0.13105246363748774
    ]
   },
   "thermal": {
    "k": 67,
    "n": 1000,
    "rate": 0.067,
    "ci95": [
     0.05229783640004518,
     0.08431003710244145
    ]
   },
   "ignition": {
    "k": 77,
    "n": 1000,
    "rate": 0.077,
    "ci95": [
     0.06124202778354901,
     0.09529938097825968
    ]
   },
   "mixing": {
    "k": 92,
    "n": 1000,
    "rate": 0.092,
    "ci95": [
     0.07480844517785548,
     0.11163577251831965
    ]
   },
   "catalysis": {
    "k": 86,
    "n": 1000,
    "rate": 0.086,
    "ci95": [
     0.06936253057241368,
     0.10512026843432663
    ]
   }
  },
  "base_per_arm": {
   "k": 363,
   "n": 1000,
   "rate": 0.363,
   "ci95": [
    0.33313683993801807,
    0.3936725204750731
   ]
  },
  "pertype_per_arm": {
   "k": 12,
   "n": 1000,
   "rate": 0.012,
   "ci95": [
    0.006215525559595245,
    0.02086767959103641
   ]
  },
  "pertype_six_arms_upper": 0.06987425045000606,
  "pertype_six_arms_upper_ci95": [
   0.03671844211398745,
   0.11885309686793832
  ]
 },
 "frozen_lfc": {
  "per_claim": {
   "intake": {
    "k": 158,
    "n": 4000,
    "rate": 0.0395,
    "ci95": [
     0.03367735471122417,
     0.046006903299538215
    ]
   },
   "thermal": {
    "k": 139,
    "n": 4000,
    "rate": 0.03475,
    "ci95": [
     0.029291455636209707,
     0.040901004191479205
    ]
   },
   "ignition": {
    "k": 134,
    "n": 4000,
    "rate": 0.0335,
    "ci95": [
     0.02814179636922389,
     0.03955286574562709
    ]
   },
   "mixing": {
    "k": 133,
    "n": 4000,
    "rate": 0.03325,
    "ci95": [
     0.027912110667017306,
     0.039282994436325255
    ]
   },
   "catalysis": {
    "k": 127,
    "n": 4000,
    "rate": 0.03175,
    "ci95": [
     0.026535796273011263,
     0.03766198584081473
    ]
   }
  },
  "first_verified_false_per_type": {
   "intake": {
    "k": 138,
    "n": 1000,
    "rate": 0.138,
    "ci95": [
     0.11721358230858085,
     0.16094292161133156
    ]
   },
   "thermal": {
    "k": 120,
    "n": 1000,
    "rate": 0.12,
    "ci95": [
     0.10050092374816784,
     0.14176686379282544
    ]
   },
   "ignition": {
    "k": 123,
    "n": 1000,
    "rate": 0.123,
    "ci95": [
     0.1032769096414177,
     0.14497223867356843
    ]
   },
   "mixing": {
    "k": 117,
    "n": 1000,
    "rate": 0.117,
    "ci95": [
     0.09772900249506662,
     0.13855746639058336
    ]
   },
   "catalysis": {
    "k": 115,
    "n": 1000,
    "rate": 0.115,
    "ci95": [
     0.09588337997326375,
     0.13641556786283285
    ]
   }
  },
  "base_per_arm": {
   "k": 469,
   "n": 1000,
   "rate": 0.469,
   "ci95": [
    0.43770014204901375,
    0.5004828555633052
   ]
  },
  "pertype_per_arm": {
   "k": 25,
   "n": 1000,
   "rate": 0.025,
   "ci95": [
    0.016242535696882228,
    0.03668482305192304
   ]
  },
  "pertype_six_arms_upper": 0.14093169897460944,
  "pertype_six_arms_upper_ci95": [
   0.0935825795475882,
   0.2008829154421785
  ]
 }
}
```

## CPU

{"runs_cpu_h": {"contrast": 3.2402134594486083, "dpower": 0.6417551670525, "fh_family": 0.19550564172222212, "post_hoc_diagnostic": 0.023645085406111103}, "discarded_pre_tie_ruling_cpu_h": 0.057, "tests_dev_cpu_h": 0.4, "total_cpu_h": 4.558119353629443, "estimate_cpu_h": 6.2, "hard_stop_cpu_h": 7.0}
