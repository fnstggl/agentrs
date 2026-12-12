# RESULTS — development comparison D2 (PREREG.md in this directory, with amendments 1–3)

AutomationBench sales dev tasks; probes S[52:87] (35 tasks) x 2 repetitions, frozen, pristine copy per probe, 50-turn
protocol, executor ds-flash. Score differences are paired by (repetition, task), cluster bootstrap over tasks, CI95.
All 420 planned probe episodes completed (the r1ctl arm after the load-error fix of amendment 3; its 70 error rows
are the pre-fix attempts). Spend: DeepSeek about $4.3 (learning $0.80 + $0.32 executor of the Opus arm, probes
$3.2); Anthropic $8.00 (of which $2.78 was the invalid first Opus-builder run, amendment 2).

| arm | score | success | actions | api_search | errors | prompt tok | $/task |
|---|---|---|---|---|---|---|---|
| plain (R0) | 0.733 | 0.357 | 35.5 | 13.3 | 2.8 | 430k | 0.0080 |
| notes (R1, 40 learning tasks) | 0.826 | 0.571 | 32.7 | 9.3 | 1.4 | 307k | 0.0065 |
| fresh2 (R2, empty stores) | 0.786 | 0.457 | 37.4 | 13.7 | 2.6 | 475k | 0.0086 |
| r2 (R2, ds-flash-built, 40 tasks) | 0.734 | 0.429 | 34.3 | 9.6 | 1.5 | 329k | 0.0069 |
| r2opus (R2, Opus learner on 29 of 40 tasks) | 0.749 | 0.400 | 34.3 | 9.7 | 2.0 | 353k | 0.0071 |
| r1ctl (R2 serving on the earlier round-1 store, 52 tasks) | 0.823 | 0.514 | 36.8 | 10.5 | 2.2 | 402k | 0.0075 |
| reference, D1: fresh50 (old harness, empty) | 0.704 | 0.414 | 34.8 | 12.2 | 2.2 | 451k | 0.0079 |
| reference, D1b: r1_p50 (earlier store, old static package) | 0.788 | 0.486 | 32.2 | 7.5 | 1.0 | 347k | 0.0071 |

| hypothesis | difference [CI95] | verdict by the registered rule |
|---|---|---|
| H1 r2 − fresh2 | −0.052 [−0.132, +0.016] | NOT SUPPORTED |
| H2 r2 − plain | +0.002 [−0.079, +0.080] | NOT SUPPORTED |
| H3 r2 − notes | −0.091 [−0.172, −0.020] | NOT SUPPORTED; the notes baseline is better (CI excludes 0) |
| H4 fresh2 − plain (harness harmless: lower bound > −0.05) | +0.054 [−0.001, +0.107] | SUPPORTED |
| H5 r1ctl − fresh2 | +0.037 [−0.027, +0.101] | NOT SUPPORTED |
| H5 (descriptive) r1ctl − r1_p50, cross-run | +0.035 [−0.043, +0.112] | no difference shown |
| H6 r2opus − fresh2 | −0.037 [−0.124, +0.055] | NOT SUPPORTED |
| H6 (descriptive) r2opus − r2 | +0.014 [−0.077, +0.119] | no builder effect shown (Opus learned 29 of 40 tasks) |

Not pre-registered, reported for completeness: notes − plain +0.093 [+0.035, +0.160]; r1ctl − plain +0.091
[+0.023, +0.168]; r1ctl − r2 +0.089 [+0.019, +0.170]; r1ctl − notes −0.003 [−0.054, +0.048];
fresh2 − fresh50 (cross-run) +0.082 [+0.008, +0.153].

Decision (rule fixed in PREREG): do NOT proceed to the 100-learn / 100-test reproduction. Diagnose first.

Known limitations of this run: code not yet repaired for audit round 2 (the fresh2 arm receives a world-model note
after a failed call; controller follow-classification unreliable); no skills were synthesised in the learning
streams (the swm3 learner variant dropped the synthesis step), so "three-component" here is map + knowledge +
examples; the ds-flash learner hit its turn limit in most tasks; 35 tasks x 2 repetitions cannot resolve
differences under about 0.08.
