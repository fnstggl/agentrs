# Acquisition panels

Natural log loss on twelve unseen actions, lower is better. At zero probes all arms predict uniformly with loss 1.38629. Each policy can buy eight probes. Random schedules share observations. Active policies can choose different probes. Each row averages eight streams equally. Each stream has 64 tasks per source for study, 48 for adaptive and 48 per condition for compose.

Paired gains are control minus candidate loss after eight probes. Intervals are descriptive 95% t intervals on eight paired stream differences with seven degrees of freedom. One stream counts once because its recipients share training or memory. No adjustment for multiple comparisons. A star requires a positive lower bound and a reduction of at least 10% relative to the named control. Check the absolute losses too. Beating a weak control can still leave the learner below uniform prediction.

CPU seconds include all arms in each panel, including failed scientific comparisons, from each run's internal timer. Fit is a subset of total. It covers all fitted alternatives together, including generating training tasks for study and adaptive. In compose it covers building banks after task generation. Arm clocks include forecasting, probe selection and scoring. The erase timer includes the rebuild check. Estimates omit development runs, imports, reduction, experiment design and external work. They do not establish all-in efficiency.

## study · 7220 to 7227

Recorded 218.88 CPU seconds including 12.20 for preparation and fit.

The learner is supplied a low-arity binary program catalogue. The synthetic prior uses 256 practice tasks. The database arm uses prior SQLite tasks. A SQLite task predicts query-plan flags on synthetic data. Absent and parity are unseen in practice but exist within the hypothesis class. Compare kernel to random schedules to avoid attributing a probe-selection advantage to representation.

| Arm | practice | absent | sqlite | relay | parity | noise | CPU s across sources |
|---|---:|---:|---:|---:|---:|---:|---:|
| kernel | 1.0663 | 1.1705 | 1.2248 | 1.4529 | 1.4349 | 1.4435 | 5.56 |
| cold | 0.5901 | 0.9637 | 1.0103 | 1.7795 | 1.5102 | 1.8464 | 41.71 |
| cold_random | 0.7714 | 1.1281 | 1.1197 | 1.7810 | 1.5432 | · | 9.63 |
| synthetic | 0.5585 | 0.9535 | 0.9946 | 1.9846 | 1.8004 | 1.9364 | 42.39 |
| syn_random | 0.7431 | 1.1228 | 1.1265 | 1.9150 | 1.7364 | · | 9.63 |
| p4 | 0.5601 | 0.9614 | 0.9869 | · | · | · | 20.75 |
| p32 | 0.5553 | 0.9559 | 0.9835 | · | · | · | 20.85 |
| size | 0.5743 | 0.9635 | 0.9887 | · | · | · | 20.80 |
| shuffled | 0.7895 | 0.9782 | 1.0375 | · | · | · | 20.34 |
| entropy | 0.6452 | 1.0920 | 1.0811 | · | · | · | 5.66 |
| database | · | · | 0.9858 | · | · | · | 6.80 |
| db_random | · | · | 1.1008 | · | · | · | 1.83 |

| Test | Candidate | Control | Gain | 95% interval |
|---|---|---|---:|---:|
| practice | synthetic | cold | +0.0315 | [+0.0173, +0.0458] |
| practice | syn_random | cold_random | +0.0283 | [+0.0224, +0.0343] |
| practice | synthetic | syn_random | +0.1846 ★ | [+0.1563, +0.2128] |
| practice | synthetic | p32 | -0.0032 | [-0.0099, +0.0035] |
| absent | synthetic | cold | +0.0101 | [-0.0078, +0.0281] |
| absent | syn_random | cold_random | +0.0053 | [-0.0054, +0.0160] |
| absent | synthetic | syn_random | +0.1693 ★ | [+0.1374, +0.2012] |
| absent | synthetic | p32 | +0.0024 | [-0.0113, +0.0161] |
| sqlite | synthetic | cold | +0.0157 | [-0.0112, +0.0426] |
| sqlite | syn_random | cold_random | -0.0068 | [-0.0160, +0.0024] |
| sqlite | synthetic | syn_random | +0.1320 ★ | [+0.1055, +0.1584] |
| sqlite | database | cold | +0.0245 | [+0.0103, +0.0386] |
| sqlite | database | db_random | +0.1149 ★ | [+0.1037, +0.1262] |
| sqlite | database | p32 | -0.0023 | [-0.0133, +0.0086] |
| sqlite | database | p4 | +0.0011 | [-0.0153, +0.0174] |
| sqlite | database | shuffled | +0.0516 | [+0.0258, +0.0774] |
| relay | synthetic | cold | -0.2051 | [-0.2357, -0.1746] |
| relay | syn_random | cold_random | -0.1341 | [-0.1481, -0.1200] |
| relay | synthetic | syn_random | -0.0696 | [-0.1311, -0.0081] |
| parity | synthetic | cold | -0.2902 | [-0.3266, -0.2537] |
| parity | syn_random | cold_random | -0.1932 | [-0.2056, -0.1807] |
| parity | synthetic | syn_random | -0.0640 | [-0.1014, -0.0265] |
| noise | synthetic | cold | -0.0900 | [-0.1368, -0.0432] |

First probe count reaching the same random-order model’s eight-probe mean. This compares group means. When the target is worse than uniform, crossing is uninformative. A dash means no crossing by eight.

- synthetic vs syn_random · practice 6, absent 4, sqlite 6, relay uninformative, parity uninformative
- database vs db_random · sqlite 6

## adaptive · 8210 to 8217

Recorded 180.95 CPU seconds including 46.68 for preparation and fit.

One learned update per practice stream with 300 optimizer steps and 16 responses per practice task. Experience counts are 4, 32 and 256. Practice, relay and SQLite are represented in training. The no_relay control also halves the number of distinct training tasks. Policy applies a one-step information heuristic to the learned predictions. Mix combines neural, structural and uniform predictors. Stream carries expert trust across batches. The stream policies can buy different evidence and update their own trust.

| Arm | practice | absent | sqlite | relay | parity | noise | CPU s across sources |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 6.2907 | 5.9026 | 6.6148 | 4.1873 | 7.0914 | 7.1421 | 0.77 |
| 32 | 1.3344 | 1.3698 | 1.4550 | 1.2557 | 1.8522 | 1.8621 | 0.73 |
| 256 | 1.1068 | 1.1760 | 1.2556 | 1.1487 | 1.6167 | 1.5994 | 0.76 |
| shuffled | 1.3520 | 1.3876 | 1.3551 | 1.3784 | 1.4065 | 1.4101 | 0.73 |
| no_relay | 1.0686 | 1.1488 | 1.2304 | 1.8575 | 1.6556 | 1.6308 | 0.74 |
| policy | 0.9931 | 1.0812 | 1.1560 | 0.9942 | 1.6562 | 1.6954 | 12.20 |
| mix | 0.7369 | 0.9977 | 1.0602 | 1.1283 | 1.3752 | 1.4670 | 52.76 |
| stream | 0.6857 | 1.0101 | 1.0437 | 1.0653 | 1.3972 | 1.4671 | 52.31 |
| stream_random | 0.8705 | 1.1298 | 1.1634 | 1.2028 | 1.4221 | 1.4371 | 12.73 |

| Test | Candidate | Control | Gain | 95% interval |
|---|---|---|---:|---:|
| practice | 256 | 32 | +0.2276 ★ | [+0.1786, +0.2767] |
| practice | 256 | shuffled | +0.2452 ★ | [+0.2226, +0.2678] |
| practice | policy | 256 | +0.1137 ★ | [+0.0843, +0.1432] |
| practice | stream | mix | +0.0512 | [+0.0155, +0.0870] |
| practice | stream | stream_random | +0.1848 ★ | [+0.1500, +0.2196] |
| absent | 256 | 32 | +0.1937 ★ | [+0.1734, +0.2141] |
| absent | 256 | shuffled | +0.2115 ★ | [+0.1937, +0.2294] |
| absent | policy | 256 | +0.0949 | [+0.0597, +0.1301] |
| absent | stream | mix | -0.0124 | [-0.0385, +0.0137] |
| absent | stream | stream_random | +0.1196 ★ | [+0.0961, +0.1432] |
| sqlite | 256 | 32 | +0.1995 ★ | [+0.1376, +0.2613] |
| sqlite | 256 | shuffled | +0.0996 | [+0.0783, +0.1209] |
| sqlite | policy | 256 | +0.0995 | [+0.0803, +0.1187] |
| sqlite | stream | mix | +0.0165 | [-0.0220, +0.0550] |
| sqlite | stream | stream_random | +0.1197 ★ | [+0.0970, +0.1424] |
| relay | 256 | 32 | +0.1070 | [+0.0754, +0.1386] |
| relay | 256 | shuffled | +0.2297 ★ | [+0.2090, +0.2504] |
| relay | policy | 256 | +0.1545 ★ | [+0.1339, +0.1750] |
| relay | stream | mix | +0.0630 | [+0.0264, +0.0996] |
| relay | stream | stream_random | +0.1375 ★ | [+0.1112, +0.1638] |
| parity | 256 | 32 | +0.2356 ★ | [+0.1721, +0.2990] |
| parity | 256 | shuffled | -0.2101 | [-0.2420, -0.1783] |
| parity | policy | 256 | -0.0396 | [-0.0852, +0.0061] |
| parity | stream | mix | -0.0220 | [-0.0660, +0.0220] |
| parity | stream | stream_random | +0.0249 | [-0.0141, +0.0638] |
| noise | 256 | 32 | +0.2628 ★ | [+0.1936, +0.3320] |
| noise | 256 | shuffled | -0.1892 | [-0.2150, -0.1634] |
| noise | policy | 256 | -0.0960 | [-0.1290, -0.0631] |
| noise | stream | mix | -0.0001 | [-0.0276, +0.0274] |
| noise | stream | stream_random | -0.0300 | [-0.0547, -0.0054] |

First probe count reaching the same random-order model’s eight-probe mean. This compares group means. When the target is worse than uniform, crossing is uninformative. A dash means no crossing by eight.

- policy vs 256 · practice 5, absent 5, sqlite 3, relay 5, parity uninformative, noise uninformative
- stream vs stream_random · practice 6, absent 5, sqlite 5, relay 5, parity uninformative, noise uninformative

## compose · 9130 to 9137

Recorded 22.25 CPU seconds including 0.19 for preparation and fit.

Cross recombines two known response tables never paired before. Partial replaces one table and fresh replaces both. The 132-task archive costs 2,640 observed responses per stream. The learner knows the two-bit observation model and receives stable command identities. It never has to infer the underlying relay or database implementation. Oracle contains old components only. Crossed applies a common command permutation to the archive. Robust and active both reserve .16 probability for an unknown component, compared with .002 for 132. Erase removes the first four observed likelihood factors with no rereading. Reconstructing from exactly the same observations must match carry by assertion. This measures the value of prefix information under the supplied prior. It does not establish that carrying state beats rereading.

| Arm | cross | partial | fresh | CPU s across sources |
|---|---:|---:|---:|---:|
| 4 | 1.7792 | 1.9742 | 2.2020 | 0.69 |
| 16 | 1.2899 | 1.6753 | 2.0598 | 0.69 |
| 64 | 0.4148 | 1.3226 | 2.2240 | 0.81 |
| 132 | 0.2776 | 1.2871 | 2.3077 | 0.97 |
| broken | 1.6723 | 1.6984 | 1.6842 | 0.97 |
| crossed | 2.3288 | 2.3304 | 2.3147 | 0.97 |
| unmerged | 1.1030 | 1.2551 | 1.4206 | 0.93 |
| oracle | 0.2481 | 1.4303 | 2.6275 | 0.71 |
| whole | 1.3635 | 1.4560 | 1.6479 | 5.30 |
| robust | 0.3275 | 1.0463 | 1.7855 | 0.94 |
| erase | 1.1684 | 1.3408 | 1.5413 | 0.74 |
| active | 0.1151 | 1.0501 | 1.8607 | 3.89 |
| oracle_active | 0.0219 | 1.5468 | 2.9032 | 2.77 |

| Test | Candidate | Control | Gain | 95% interval |
|---|---|---|---:|---:|
| cross | 132 | 64 | +0.1373 ★ | [+0.0867, +0.1878] |
| cross | 132 | whole | +1.0859 ★ | [+1.0348, +1.1370] |
| cross | 132 | unmerged | +0.8254 ★ | [+0.7971, +0.8537] |
| cross | 132 | crossed | +2.0513 ★ | [+1.9631, +2.1395] |
| cross | robust | 132 | -0.0499 | [-0.0521, -0.0478] |
| cross | active | robust | +0.2124 ★ | [+0.1895, +0.2353] |
| cross | robust | erase | +0.8409 ★ | [+0.8099, +0.8720] |
| partial | 132 | 64 | +0.0354 | [+0.0029, +0.0679] |
| partial | 132 | whole | +0.1688 ★ | [+0.1097, +0.2280] |
| partial | 132 | unmerged | -0.0320 | [-0.1009, +0.0370] |
| partial | 132 | crossed | +1.0432 ★ | [+0.9809, +1.1056] |
| partial | robust | 132 | +0.2408 ★ | [+0.2073, +0.2744] |
| partial | active | robust | -0.0038 | [-0.0759, +0.0684] |
| partial | robust | erase | +0.2945 ★ | [+0.2569, +0.3320] |
| fresh | 132 | 64 | -0.0837 | [-0.1190, -0.0483] |
| fresh | 132 | whole | -0.6598 | [-0.7491, -0.5706] |
| fresh | 132 | unmerged | -0.8871 | [-0.9704, -0.8038] |
| fresh | 132 | crossed | +0.0070 | [-0.1000, +0.1140] |
| fresh | robust | 132 | +0.5222 ★ | [+0.4918, +0.5526] |
| fresh | active | robust | -0.0752 | [-0.2071, +0.0567] |
| fresh | robust | erase | -0.2442 | [-0.3200, -0.1684] |

First probe count reaching the same random-order model’s eight-probe mean. This compares group means. When the target is worse than uniform, crossing is uninformative. A dash means no crossing by eight.

- active vs robust · cross 7, partial –, fresh uninformative

## Reproduce

Run `python reduce.py` with all 24 JSON results in `results/`. Run `python reduce.py --verify` to reconstruct these tables from the checked-in TSV alone. The TSV gives mean losses for each stream in units of 0.00001 nats at 1 through 8 observations. Zero is implicit. The erase check has only a terminal loss. Times are rounded to milliseconds. The rows marked `-` record panel clocks and individual training costs when available.

Set keys are p practice, a absent, s SQLite, r relay, x parity, n noise, c cross, h partial and f fresh. Panel membership follows the seed ranges above. The published stream summaries allow arithmetic checks. Reproducing the interventions requires the generators and learners.
