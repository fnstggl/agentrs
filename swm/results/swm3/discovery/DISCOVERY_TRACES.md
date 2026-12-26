# Six investigations, step by step

Written by `python -m swm2.discovery.trace` from what the learner actually did. Nothing is added afterwards except the name of the law, which the learner never sees.

### World dev4/gyro/1 (law, for the reader only: gyro; 5 of 5 entities are measured)
Error on interventions it never saw, before any run: 0.8806 (1 = as if nothing acted).

| Run | Experiment (price) | Error of each explanation for this run, before it was made | Weight of all runs afterwards | Error on new interventions |
|---|---|---|---|---|
| 1 | push body 0 from step 0 to 8 with [1.8, 0.0] (0.68) | nothing acts except what is known before the first run: 1.141; one law for all runs: 1.141 | [1.0] | 0.5898 |
| 2 | push body 1 from step 0 to 8 with [-1.33, 1.22]; push body 1 from step 11 to 19 with [1.33, -1.22] (0.86) | nothing acts except what is known before the first run: 0.8138; one law for all runs: 0.2203 | [1.0, 1.0] | 0.2169 |
| 3 | push body 2 from step 0 to 8 with [0.16, -1.79] (0.68) | nothing acts except what is known before the first run: 0.8812; one law for all runs: 0.1945; only the newest run counts: 0.387; all runs but the newest: 0.1997 | [0.98, 0.98, 1.0] | 0.1848 |
| 4 | push body 3 from step 0 to 8 with [1.1, 1.43]; push body 3 from step 11 to 19 with [-1.1, -1.43] (0.86) | nothing acts except what is known before the first run: 0.741; one law for all runs: 0.0145; only the newest run counts: 0.0672; all runs but the newest: 0.017 | [0.75, 0.76, 0.99, 1.0] | 0.1842 |
| 5 | push body 4 from step 0 to 8 with [-1.77, -0.31] (0.68) | nothing acts except what is known before the first run: 0.7213; one law for all runs: 0.0425; only the newest run counts: 0.4614; all runs but the newest: 0.0428 | [0.94, 0.95, 0.99, 1.0, 1.0] | 0.1758 |
| 6 | push body 0 from step 0 to 8 with [1.52, -0.97]; push body 0 from step 11 to 19 with [-1.52, 0.97] (0.86) | nothing acts except what is known before the first run: 0.8557; one law for all runs: 0.0805; only the newest run counts: 0.1735; all runs but the newest: 0.0699 | [0.93, 0.94, 0.97, 0.98, 0.99, 1.0] | 0.1629 |
| 7 | push body 1 from step 0 to 8 with [-0.47, 1.74] (0.68) | nothing acts except what is known before the first run: 0.8574; one law for all runs: 0.0409; only the newest run counts: 0.4557; all runs but the newest: 0.0379 | [0.92, 0.93, 0.96, 0.97, 0.98, 0.99, 1.0] | 0.1532 |
| 8 | push body 2 from step 0 to 8 with [-0.83, -1.6]; push body 2 from step 11 to 19 with [0.83, 1.6] (0.86) | nothing acts except what is known before the first run: 0.7753; one law for all runs: 0.0462; only the newest run counts: 1.1771; all runs but the newest: 0.0654 | [0.91, 0.92, 0.95, 0.95, 0.96, 0.98, 0.99, 1.0] | 0.154 |
| 9 | push body 3 from step 0 to 8 with [1.69, 0.62] (0.68) | nothing acts except what is known before the first run: 1.087; one law for all runs: 0.0319; only the newest run counts: 0.1742; all runs but the newest: 0.0355 | [0.84, 0.85, 0.88, 0.88, 0.89, 0.92, 0.94, 0.97, 1.0] | 0.1547 |
| 10 | push body 4 from step 0 to 8 with [-1.66, 0.69]; push body 4 from step 11 to 19 with [1.66, -0.69] (0.86) | nothing acts except what is known before the first run: 0.7968; one law for all runs: 0.0219; only the newest run counts: 0.127; all runs but the newest: 0.0212 | [0.69, 0.7, 0.72, 0.73, 0.75, 0.79, 0.8, 0.86, 0.9, 1.0] | 0.1496 |
| 11 | push body 0 from step 0 to 8 with [0.76, -1.63] (0.68) | nothing acts except what is known before the first run: 0.6882; one law for all runs: 0.0692; only the newest run counts: 0.1002; all runs but the newest: 0.0758 | [0.67, 0.68, 0.7, 0.71, 0.73, 0.77, 0.79, 0.8, 0.82, 0.85, 1.0] | 0.1214 |
| 12 | push body 1 from step 0 to 8 with [0.54, 1.72]; push body 1 from step 11 to 19 with [-0.54, -1.72] (0.86) | nothing acts except what is known before the first run: 0.8237; one law for all runs: 0.0471; only the newest run counts: 0.414; all runs but the newest: 0.0262 | [0.69, 0.7, 0.72, 0.73, 0.74, 0.75, 0.77, 0.81, 0.84, 0.89, 0.91, 1.0] | 0.1206 |
| 13 | push body 2 from step 0 to 8 with [-1.56, -0.9] (0.68) | nothing acts except what is known before the first run: 0.8756; one law for all runs: 0.0109; only the newest run counts: 0.1278; all runs but the newest: 0.011 | [0.28, 0.28, 0.29, 0.29, 0.3, 0.3, 0.31, 0.33, 0.34, 0.38, 0.4, 0.78, 1.0] | 0.1344 |

Is an entity missing? Log error on left-out runs without and with one: [-1.8, -1.763]. Kept: False. Start found: [0.55, 0.45].

### World dev4/regime/0 (law, for the reader only: regime; 4 of 4 entities are measured)
Error on interventions it never saw, before any run: 0.91 (1 = as if nothing acted).

| Run | Experiment (price) | Error of each explanation for this run, before it was made | Weight of all runs afterwards | Error on new interventions |
|---|---|---|---|---|
| 1 | push body 0 from step 0 to 8 with [1.8, 0.0] (0.68) | nothing acts except what is known before the first run: 0.922; one law for all runs: 0.922 | [1.0] | 0.7727 |
| 2 | push body 1 from step 0 to 8 with [-1.33, 1.22]; push body 1 from step 11 to 19 with [1.33, -1.22] (0.86) | nothing acts except what is known before the first run: 1.1721; one law for all runs: 1.0412 | [1.0, 1.0] | 0.6333 |
| 3 | push body 2 from step 0 to 8 with [0.16, -1.79] (0.68) | nothing acts except what is known before the first run: 0.8499; one law for all runs: 0.173; only the newest run counts: 1.0404; all runs but the newest: 0.7333 | [1.0, 1.0, 1.0] | 0.5042 |
| 4 | push body 3 from step 0 to 8 with [1.1, 1.43]; push body 3 from step 11 to 19 with [-1.1, -1.43] (0.86) | nothing acts except what is known before the first run: 0.9927; one law for all runs: 0.06; only the newest run counts: 0.4852; all runs but the newest: 0.1311 | [0.99, 0.99, 0.99, 1.0] | 1.1853 |
| 5 | push body 0 from step 0 to 8 with [-1.77, -0.31] (0.68) | nothing acts except what is known before the first run: 0.5274; one law for all runs: 1.7786; only the newest run counts: 1.6754; all runs but the newest: 1.9902 | [0.66, 0.66, 0.67, 0.71, 1.0] | 1.2061 |
| 6 | push body 1 from step 0 to 8 with [1.52, -0.97]; push body 1 from step 11 to 19 with [-1.52, 0.97] (0.86) | nothing acts except what is known before the first run: 0.686; one law for all runs: 1.1744; only the newest run counts: 0.4993; all runs but the newest: 1.2729 | [0.17, 0.17, 0.18, 0.27, 0.29, 1.0] | 1.015 |
| 7 | push body 2 from step 0 to 8 with [-0.47, 1.74] (0.68) | nothing acts except what is known before the first run: 0.701; one law for all runs: 1.2509; only the newest run counts: 0.1401; all runs but the newest: 1.7844 | [0.0, 0.0, 0.0, 0.06, 0.54, 1.0, 1.0] | 0.577 |
| 8 | push body 3 from step 0 to 8 with [-0.83, -1.6]; push body 3 from step 11 to 19 with [0.83, 1.6] (0.86) | nothing acts except what is known before the first run: 0.8885; one law for all runs: 0.267; only the newest run counts: 0.4536; all runs but the newest: 1.3134 | [0.04, 0.04, 0.04, 0.17, 0.75, 0.99, 1.0, 1.0] | 0.8237 |
| 9 | push body 0 from step 0 to 8 with [1.69, 0.62] (0.68) | nothing acts except what is known before the first run: 0.6676; one law for all runs: 0.815; only the newest run counts: 0.7349; all runs but the newest: 0.3046 | [0.08, 0.08, 0.08, 0.12, 0.76, 0.85, 0.88, 0.88, 1.0] | 0.761 |
| 10 | push body 1 from step 0 to 8 with [-1.66, 0.69]; push body 1 from step 11 to 19 with [1.66, -0.69] (0.86) | nothing acts except what is known before the first run: 0.7556; one law for all runs: 1.6855; only the newest run counts: 0.2803; all runs but the newest: 1.8788 | [0.0, 0.0, 0.0, 0.01, 0.05, 0.11, 0.13, 0.13, 1.0, 1.0] | 0.5796 |
| 11 | push body 2 from step 0 to 8 with [0.76, -1.63] (0.68) | nothing acts except what is known before the first run: 0.6289; one law for all runs: 0.0766; only the newest run counts: 0.0981; all runs but the newest: 1.4209 | [0.0, 0.0, 0.0, 0.0, 0.01, 0.03, 0.04, 0.05, 0.68, 1.0, 1.0] | 0.5274 |
| 12 | push body 3 from step 0 to 8 with [0.54, 1.72]; push body 3 from step 11 to 19 with [-0.54, -1.72] (0.86) | nothing acts except what is known before the first run: 0.6429; one law for all runs: 0.1486; only the newest run counts: 0.2263; all runs but the newest: 0.3209 | [0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.02, 0.16, 0.26, 1.0, 1.0] | 0.353 |
| 13 | push body 0 from step 0 to 8 with [-1.56, -0.9] (0.68) | nothing acts except what is known before the first run: 0.6656; one law for all runs: 0.0903; only the newest run counts: 0.1151; all runs but the newest: 0.0529 | [0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01, 0.02, 0.1, 0.15, 0.96, 0.98, 1.0] | 0.3615 |

Is an entity missing? Log error on left-out runs without and with one: [-2.046, -2.054]. Kept: False. Start found: [0.55, -0.17].

### World dev4/power/2 (law, for the reader only: power; 5 of 6 entities are measured)
Error on interventions it never saw, before any run: 0.814 (1 = as if nothing acted).

| Run | Experiment (price) | Error of each explanation for this run, before it was made | Weight of all runs afterwards | Error on new interventions |
|---|---|---|---|---|
| 1 | push body 0 from step 0 to 8 with [1.8, 0.0] (0.68) | nothing acts except what is known before the first run: 0.7104; one law for all runs: 0.7104 | [1.0] | 0.5586 |
| 2 | push body 1 from step 0 to 8 with [-1.33, 1.22]; push body 1 from step 11 to 19 with [1.33, -1.22] (0.86) | nothing acts except what is known before the first run: 0.7287; one law for all runs: 0.357 | [1.0, 1.0] | 0.5717 |
| 3 | push body 2 from step 0 to 8 with [0.16, -1.79] (0.68) | nothing acts except what is known before the first run: 0.7999; one law for all runs: 0.3044; only the newest run counts: 0.2311; all runs but the newest: 0.2901 | [0.99, 1.0, 1.0] | 0.4972 |
| 4 | push body 3 from step 0 to 8 with [1.1, 1.43]; push body 3 from step 11 to 19 with [-1.1, -1.43] (0.86) | nothing acts except what is known before the first run: 0.6211; one law for all runs: 0.3347; only the newest run counts: 0.339; all runs but the newest: 0.3701 | [0.98, 0.99, 1.0, 1.0] | 0.5196 |
| 5 | push body 4 from step 0 to 8 with [-1.77, -0.31] (0.68) | nothing acts except what is known before the first run: 0.6088; one law for all runs: 0.3231; only the newest run counts: 0.4414; all runs but the newest: 0.3348 | [0.95, 0.97, 0.97, 0.98, 1.0] | 0.514 |
| 6 | push body 0 from step 0 to 8 with [1.52, -0.97]; push body 0 from step 11 to 19 with [-1.52, 0.97] (0.86) | nothing acts except what is known before the first run: 0.5535; one law for all runs: 0.1474; only the newest run counts: 0.4704; all runs but the newest: 0.1418 | [0.85, 0.87, 0.87, 0.9, 0.96, 1.0] | 0.4858 |
| 7 | push body 1 from step 0 to 8 with [-0.47, 1.74] (0.68) | nothing acts except what is known before the first run: 0.6098; one law for all runs: 0.2521; only the newest run counts: 0.1425; all runs but the newest: 0.262 | [0.75, 0.76, 0.77, 0.79, 0.91, 0.98, 1.0] | 0.4382 |
| 8 | push body 2 from step 0 to 8 with [-0.83, -1.6]; push body 2 from step 11 to 19 with [0.83, 1.6] (0.86) | nothing acts except what is known before the first run: 0.6247; one law for all runs: 0.1083; only the newest run counts: 0.2018; all runs but the newest: 0.1176 | [0.7, 0.72, 0.72, 0.74, 0.81, 0.87, 0.95, 1.0] | 0.4298 |
| 9 | push body 3 from step 0 to 8 with [1.69, 0.62] (0.68) | nothing acts except what is known before the first run: 0.7291; one law for all runs: 0.3228; only the newest run counts: 0.5991; all runs but the newest: 0.2436 | [0.67, 0.68, 0.68, 0.7, 0.74, 0.78, 0.86, 0.93, 1.0] | 0.4417 |
| 10 | push body 4 from step 0 to 8 with [-1.66, 0.69]; push body 4 from step 11 to 19 with [1.66, -0.69] (0.86) | nothing acts except what is known before the first run: 0.9695; one law for all runs: 0.2189; only the newest run counts: 0.5801; all runs but the newest: 0.2568 | [0.3, 0.31, 0.31, 0.32, 0.34, 0.36, 0.42, 0.6, 0.94, 1.0] | 0.4449 |
| 11 | push body 0 from step 0 to 8 with [0.76, -1.63] (0.68) | nothing acts except what is known before the first run: 0.774; one law for all runs: 0.164; only the newest run counts: 0.3618; all runs but the newest: 0.1555 | [0.05, 0.05, 0.05, 0.05, 0.06, 0.06, 0.07, 0.11, 0.2, 0.96, 1.0] | 0.4977 |
| 12 | push body 1 from step 0 to 8 with [0.54, 1.72]; push body 1 from step 11 to 19 with [-0.54, -1.72] (0.86) | nothing acts except what is known before the first run: 0.4834; one law for all runs: 0.0844; only the newest run counts: 0.1348; all runs but the newest: 0.0852 | [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02, 0.05, 0.14, 0.48, 1.0] | 0.4683 |
| 13 | push body 2 from step 0 to 8 with [-1.56, -0.9] (0.68) | nothing acts except what is known before the first run: 0.4883; one law for all runs: 0.1417; only the newest run counts: 0.0704; all runs but the newest: 0.2185 | [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.14, 0.97, 1.0] | 0.4259 |

Is an entity missing? Log error on left-out runs without and with one: [-0.768, -1.148]. Kept: True. Start found: [-0.65, -0.44], true start: [[-0.57, -0.36]].

### World dev4/release/0 (law, for the reader only: release; 6 of 6 entities are measured)
Error on interventions it never saw, before any run: 0.314 (1 = as if nothing acted).

| Run | Experiment (price) | Error of each explanation for this run, before it was made | Weight of all runs afterwards | Error on new interventions |
|---|---|---|---|---|
| 1 | push node 0 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.1707; one law for all runs: 0.1707 | [1.0] | 0.2333 |
| 2 | push node 1 from step 0 to 10 with [1.8]; push node 1 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.0517; one law for all runs: 0.0494 | [1.0, 1.0] | 0.206 |
| 3 | push node 2 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.5942; one law for all runs: 0.0678; only the newest run counts: 0.1618; all runs but the newest: 0.1475 | [0.99, 0.99, 1.0] | 0.1594 |
| 4 | push node 3 from step 0 to 10 with [1.8]; push node 3 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.0826; one law for all runs: 0.0349; only the newest run counts: 0.0507; all runs but the newest: 0.0364 | [0.99, 0.99, 1.0, 1.0] | 0.1578 |
| 5 | push node 4 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.051; one law for all runs: 0.1575; only the newest run counts: 0.0747; all runs but the newest: 0.1382 | [0.96, 0.96, 0.98, 0.99, 1.0] | 0.1419 |
| 6 | push node 5 from step 0 to 10 with [1.8]; push node 5 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.2457; one law for all runs: 0.1502; only the newest run counts: 0.2025; all runs but the newest: 0.1336 | [0.85, 0.85, 0.91, 0.92, 0.99, 1.0] | 0.1431 |
| 7 | push node 0 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.1762; one law for all runs: 0.0154; only the newest run counts: 0.0532; all runs but the newest: 0.0139 | [0.9, 0.9, 0.92, 0.93, 0.96, 0.98, 1.0] | 0.1402 |
| 8 | push node 1 from step 0 to 10 with [1.8]; push node 1 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.0935; one law for all runs: 0.0352; only the newest run counts: 0.0637; all runs but the newest: 0.0318 | [0.84, 0.85, 0.87, 0.87, 0.89, 0.93, 0.99, 1.0] | 0.1422 |
| 9 | push node 2 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.2661; one law for all runs: 0.0128; only the newest run counts: 0.0165; all runs but the newest: 0.0148 | [0.5, 0.51, 0.53, 0.54, 0.56, 0.6, 0.87, 0.99, 1.0] | 0.1451 |
| 10 | push node 3 from step 0 to 10 with [1.8]; push node 3 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.0849; one law for all runs: 0.0038; only the newest run counts: 0.0105; all runs but the newest: 0.004 | [0.07, 0.07, 0.07, 0.07, 0.07, 0.08, 0.12, 0.17, 1.0, 1.0] | 0.1621 |
| 11 | push node 4 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.105; one law for all runs: 0.0552; only the newest run counts: 0.0453; all runs but the newest: 0.0201 | [0.4, 0.4, 0.42, 0.42, 0.45, 0.46, 0.48, 0.5, 0.71, 0.95, 1.0] | 0.1412 |
| 12 | push node 5 from step 0 to 10 with [1.8]; push node 5 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.3274; one law for all runs: 0.0719; only the newest run counts: 0.2971; all runs but the newest: 0.1133 | [0.46, 0.46, 0.48, 0.49, 0.53, 0.55, 0.55, 0.56, 0.59, 0.65, 0.98, 1.0] | 0.1486 |

Is an entity missing? Log error on left-out runs without and with one: [-2.024, -1.872]. Kept: False. Start found: [1.06].

### World confirm/inertia/1 (law, for the reader only: inertia; 4 of 4 entities are measured)
Error on interventions it never saw, before any run: 0.4084 (1 = as if nothing acted).

| Run | Experiment (price) | Error of each explanation for this run, before it was made | Weight of all runs afterwards | Error on new interventions |
|---|---|---|---|---|
| 1 | push node 0 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.3615; one law for all runs: 0.3615 | [1.0] | 0.5222 |
| 2 | push node 1 from step 0 to 10 with [1.8]; push node 1 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.4465; one law for all runs: 0.2098 | [1.0, 1.0] | 0.9848 |
| 3 | push node 2 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.2798; one law for all runs: 0.5435; only the newest run counts: 3.7935; all runs but the newest: 0.0787 | [1.0, 1.0, 1.0] | 0.35 |
| 4 | push node 3 from step 0 to 10 with [1.8]; push node 3 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.3128; one law for all runs: 0.1335; only the newest run counts: 0.2499; all runs but the newest: 0.8591 | [0.99, 1.0, 1.0, 1.0] | 0.3961 |
| 5 | push node 0 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.3094; one law for all runs: 0.0504; only the newest run counts: 0.2658; all runs but the newest: 0.0484 | [0.98, 0.99, 0.99, 1.0, 1.0] | 0.3912 |
| 6 | push node 1 from step 0 to 10 with [1.8]; push node 1 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.4966; one law for all runs: 0.0992; only the newest run counts: 0.4928; all runs but the newest: 0.0834 | [0.97, 0.97, 0.98, 0.98, 0.99, 1.0] | 0.4888 |
| 7 | push node 2 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.2934; one law for all runs: 0.0904; only the newest run counts: 0.1477; all runs but the newest: 0.0627 | [0.93, 0.93, 0.94, 0.95, 0.97, 0.99, 1.0] | 0.4634 |
| 8 | push node 3 from step 0 to 10 with [1.8]; push node 3 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.3415; one law for all runs: 0.0485; only the newest run counts: 0.1538; all runs but the newest: 0.0351 | [0.86, 0.87, 0.88, 0.9, 0.93, 0.97, 0.99, 1.0] | 0.4501 |
| 9 | push node 0 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.3505; one law for all runs: 0.0509; only the newest run counts: 1.049; all runs but the newest: 0.0415 | [0.83, 0.84, 0.85, 0.87, 0.89, 0.92, 0.95, 0.99, 1.0] | 0.4738 |
| 10 | push node 1 from step 0 to 10 with [1.8]; push node 1 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.4131; one law for all runs: 0.0755; only the newest run counts: 0.3073; all runs but the newest: 0.0786 | [0.62, 0.63, 0.64, 0.65, 0.67, 0.7, 0.73, 0.76, 0.96, 1.0] | 0.5527 |
| 11 | push node 2 from step 0 to 10 with [1.8] (0.72) | nothing acts except what is known before the first run: 0.2659; one law for all runs: 0.0473; only the newest run counts: 0.3352; all runs but the newest: 0.0332 | [0.25, 0.25, 0.26, 0.26, 0.27, 0.29, 0.31, 0.33, 0.75, 0.94, 1.0] | 0.4401 |
| 12 | push node 3 from step 0 to 10 with [1.8]; push node 3 from step 11 to 19 with [-1.8] (0.91) | nothing acts except what is known before the first run: 0.2838; one law for all runs: 0.0876; only the newest run counts: 0.0747; all runs but the newest: 0.0679 | [0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.04, 0.05, 0.25, 0.42, 0.99, 1.0] | 0.3665 |

Is an entity missing? Log error on left-out runs without and with one: [-1.422, -1.345]. Kept: False. Start found: [0.05].

### World confirm/gate3/0 (law, for the reader only: gate3; 5 of 6 entities are measured)
Error on interventions it never saw, before any run: 0.8972 (1 = as if nothing acted).

| Run | Experiment (price) | Error of each explanation for this run, before it was made | Weight of all runs afterwards | Error on new interventions |
|---|---|---|---|---|
| 1 | push body 0 from step 0 to 8 with [1.8, 0.0] (0.68) | nothing acts except what is known before the first run: 0.9016; one law for all runs: 0.9016 | [1.0] | 0.8567 |
| 2 | push body 1 from step 0 to 8 with [-1.33, 1.22]; push body 1 from step 11 to 19 with [1.33, -1.22] (0.86) | nothing acts except what is known before the first run: 0.7436; one law for all runs: 0.3756 | [1.0, 1.0] | 0.5784 |
| 3 | push body 2 from step 0 to 8 with [0.16, -1.79] (0.68) | nothing acts except what is known before the first run: 0.907; one law for all runs: 0.3286; only the newest run counts: 0.632; all runs but the newest: 0.598 | [1.0, 1.0, 1.0] | 0.5065 |
| 4 | push body 3 from step 0 to 8 with [1.1, 1.43]; push body 3 from step 11 to 19 with [-1.1, -1.43] (0.86) | nothing acts except what is known before the first run: 0.9187; one law for all runs: 0.3712; only the newest run counts: 0.4767; all runs but the newest: 0.3306 | [0.99, 1.0, 1.0, 1.0] | 0.5033 |
| 5 | push body 4 from step 0 to 8 with [-1.77, -0.31] (0.68) | nothing acts except what is known before the first run: 0.8345; one law for all runs: 0.235; only the newest run counts: 0.2312; all runs but the newest: 0.3811 | [0.98, 0.99, 0.99, 1.0, 1.0] | 0.4932 |
| 6 | push body 0 from step 0 to 8 with [1.52, -0.97]; push body 0 from step 11 to 19 with [-1.52, 0.97] (0.86) | nothing acts except what is known before the first run: 0.8278; one law for all runs: 0.1977; only the newest run counts: 0.2745; all runs but the newest: 0.2081 | [0.97, 0.97, 0.98, 0.99, 1.0, 1.0] | 0.4878 |
| 7 | push body 1 from step 0 to 8 with [-0.47, 1.74] (0.68) | nothing acts except what is known before the first run: 0.8194; one law for all runs: 0.1526; only the newest run counts: 0.3256; all runs but the newest: 0.2752 | [0.77, 0.77, 0.78, 0.79, 0.82, 0.99, 1.0] | 0.4732 |
| 8 | push body 2 from step 0 to 8 with [-0.83, -1.6]; push body 2 from step 11 to 19 with [0.83, 1.6] (0.86) | nothing acts except what is known before the first run: 0.8352; one law for all runs: 0.1607; only the newest run counts: 0.1701; all runs but the newest: 0.1616 | [0.6, 0.6, 0.61, 0.63, 0.67, 0.84, 1.0, 1.0] | 0.4344 |
| 9 | push body 3 from step 0 to 8 with [1.69, 0.62] (0.68) | nothing acts except what is known before the first run: 0.7651; one law for all runs: 0.1112; only the newest run counts: 0.1276; all runs but the newest: 0.1232 | [0.38, 0.38, 0.38, 0.4, 0.42, 0.5, 0.79, 1.0, 1.0] | 0.4232 |
| 10 | push body 4 from step 0 to 8 with [-1.66, 0.69]; push body 4 from step 11 to 19 with [1.66, -0.69] (0.86) | nothing acts except what is known before the first run: 0.8368; one law for all runs: 0.1248; only the newest run counts: 0.1892; all runs but the newest: 0.1344 | [0.15, 0.15, 0.16, 0.16, 0.17, 0.22, 0.4, 0.69, 1.0, 1.0] | 0.433 |
| 11 | push body 0 from step 0 to 8 with [0.76, -1.63] (0.68) | nothing acts except what is known before the first run: 0.8027; one law for all runs: 0.1619; only the newest run counts: 0.1995; all runs but the newest: 0.2101 | [0.51, 0.51, 0.52, 0.54, 0.56, 0.64, 0.75, 0.88, 0.97, 0.99, 1.0] | 0.4089 |
| 12 | push body 1 from step 0 to 8 with [0.54, 1.72]; push body 1 from step 11 to 19 with [-0.54, -1.72] (0.86) | nothing acts except what is known before the first run: 0.7455; one law for all runs: 0.2089; only the newest run counts: 0.1439; all runs but the newest: 0.1786 | [0.11, 0.12, 0.12, 0.12, 0.12, 0.13, 0.15, 0.16, 0.18, 0.21, 0.97, 1.0] | 0.4221 |
| 13 | push body 2 from step 0 to 8 with [-1.56, -0.9] (0.68) | nothing acts except what is known before the first run: 0.6878; one law for all runs: 0.213; only the newest run counts: 0.3297; all runs but the newest: 0.1571 | [0.03, 0.03, 0.03, 0.03, 0.03, 0.04, 0.05, 0.05, 0.06, 0.07, 0.65, 1.0, 1.0] | 0.43 |

Is an entity missing? Log error on left-out runs without and with one: [-0.766, -1.625]. Kept: True. Start found: [-0.07, 0.28], true start: [[-0.37, 0.23]].
