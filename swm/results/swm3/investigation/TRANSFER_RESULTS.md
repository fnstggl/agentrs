# Transfer between domains (workstream 8)

Written by `experiments/swm3/handoff/results.py`. Design, arms and expectations: `PREREG_TRANSFER.md`.

## Verdicts

| Claim | Result | Difference |
|---|---|---|
| practice in other domains helps before short practice on tables | NOT TESTED | registered runs not complete |
| it is worth as much as equally long practice on tables | NOT TESTED | registered runs not complete |
| mixed practice is worth as much as practice on tables alone | NOT TESTED | registered runs not complete |
| the lessons must be true | NOT TESTED | registered runs not complete |
| the trained judge beats the best rule without practice | NOT TESTED | registered runs not complete |

## A judge of computations, practised in one domain, used on held-out real tables

*Development only (1 training seeds); the registered runs are not complete. No claim rests on these numbers.*

Mean log loss against doing nothing; lower is better.

| Arm | 32 rows | 64 rows | 128 rows | mean |
|---|---|---|---|---|
| conventional | -0.071 | -0.111 | -0.083 | -0.088 |
| privileged | -0.394 | -0.367 | -0.297 | -0.353 |
| scrambled | -0.063 | -0.117 | -0.121 | -0.100 |
| none 0 | 0.359 | 0.093 | -0.035 | 0.139 |
| none 150 | 0.303 | 0.009 | -0.104 | 0.069 |
| none 1500 | -0.073 | -0.112 | -0.130 | -0.105 |
| mixed | 0.012 | -0.064 | -0.111 | -0.054 |
| tables 0 | -0.058 | -0.115 | -0.136 | -0.103 |
| tables 150 | -0.055 | -0.104 | -0.139 | -0.099 |
| tables 1500 | -0.077 | -0.105 | -0.107 | -0.096 |
| invented 0 | 0.139 | 0.014 | -0.071 | 0.027 |
| invented 150 | -0.042 | -0.067 | -0.079 | -0.063 |
| invented 1500 | -0.080 | -0.114 | -0.114 | -0.103 |
| physics 0 | 0.064 | -0.012 | -0.080 | -0.009 |
| physics 150 | -0.053 | -0.067 | -0.082 | -0.068 |
| physics 1500 | -0.057 | -0.072 | -0.113 | -0.081 |
| others 0 | 0.162 | 0.022 | -0.073 | 0.037 |
| others 150 | -0.056 | -0.051 | -0.052 | -0.053 |
| others 1500 | -0.063 | -0.097 | -0.104 | -0.088 |
| shuffled 0 | 0.049 | 0.028 | -0.002 | 0.025 |
| rank invented, stop tables | 0.014 | -0.106 | -0.126 | -0.073 |
| rank tables, stop invented | -0.056 | -0.098 | -0.098 | -0.084 |
| rank physics, stop tables | -0.028 | -0.113 | -0.135 | -0.092 |
| rank tables, stop physics | -0.049 | -0.089 | -0.092 | -0.077 |
| rank others, stop tables | 0.017 | -0.112 | -0.130 | -0.075 |
| rank tables, stop others | -0.051 | -0.093 | -0.095 | -0.079 |

### Without the table that contributes most (datasets/quakes: 13% of the problems, -0.084 of -0.096)

Zero = the linear reader alone, nothing added. Above zero: harm.

| Arm | all tables | without it | tables on which adding computations helps |
|---|---|---|---|
| tables 1500 | -0.096 | -0.014 | 4.0 of 16 |
| others 1500 | -0.088 | -0.006 | 3.0 of 16 |
| none 1500 | -0.105 | -0.027 | 5.0 of 16 |
| others 150 | -0.053 | 0.034 | 3.0 of 16 |
| none 150 | 0.069 | 0.151 | 2.0 of 16 |
| conventional | -0.088 | -0.012 | 3.0 of 16 |
| scrambled | -0.100 | -0.024 | 4.0 of 16 |
| privileged | -0.353 | -0.258 | 16.0 of 16 |

Practice elsewhere against practice on tables, by the amount of practice on tables that follows (above zero: tables were better):

| then | all tables | without that table |
|---|---|---|
| 0 updates | 0.140 | 0.157 |
| 150 updates | 0.046 | 0.057 |
| 1500 updates | 0.008 | 0.009 |

Update at which practice was stopped by kept-out states: mixed 1500; others 1350; tables 1275.

## A search procedure edited in ladder worlds, used on targets it never practised on

*Development only (1 lineages); the registered runs are not complete. No claim rests on these numbers.*

| Procedure | flat | physics | tables |
|---|---|---|---|
| I0 | -1.04 | -0.21 | 0.21 |
| recursive 1 | -1.16 | -0.26 | 0.00 |
| recursive 2 | -1.94 | -0.26 | 0.00 |
| recursive 3 | -1.94 | -0.26 | 0.00 |
| frozen 3 | -1.04 | -0.21 | 0.21 |
| drift 3 | -0.95 | -0.16 | 0.29 |
| learned 1 | -1.16 | -0.26 | 0.00 |
| learned 3 | -1.16 | -0.26 | 0.00 |
| carried 1 | -1.31 | -0.38 | -0.10 |
| carried 3 | -1.33 | -0.27 | -0.10 |
| misled 1 | -1.31 | -0.38 | -0.10 |
| heir 1 | -1.73 | -0.18 | -0.09 |
| heir 3 | -1.94 | -0.26 | 0.00 |
