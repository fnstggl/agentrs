# Better prediction can leave the engineering decision unchanged

[Protocol and programs frozen before fresh jobs](https://github.com/fnstggl/agentrs/blob/943ddaec28fa20577fe4cbaa145ba5e31136cf9c/evidence/duel_plan.md) · [Primary results](duel_summary.json) · [Implementation](duel.py) · [Chooser and reader substitutions](duel_swap_report.txt) · [Threshold controls](duel_methods_report.txt) · [Step substitutions](duel_local.jsonl)

**Reject general transfer of the learned investigator. Keep backward induction as the control.** With the same menu and the same generated inputs, conditional tests were useful for forecasting cache hit rates. They brought no reliable advantage for choosing the cache on the original workload. Changing the workload to include scans made better deployment decisions possible. On that test the learned strategy lost to a pair of measurements chosen before either result came back. The failure is at least partly algorithmic.

## What was changed

Each of three workload distributions has 16 new, independent histories of 512 past and 384 evaluation jobs. The 18,432 distinct evaluation jobs each support two objectives. After up to two yes/no tests on one calibration input, either choose a method for four new inputs, or predict the average performance of the whole method library on those inputs. A test asks whether one method would reach a chosen threshold on the calibration input. Only its answer enters the policy. The [workloads](duel_world.py) run actual compressors and cache algorithms on generated inputs. These are simulations of restricted access to measurements. A software engineer able to read a full result would have more information. These jobs do not constitute human or production evidence.

The experiment uses the previous [arithmetic graph compiler](field_belief.py) and [mutation operator](field_train.py). [Search](duel_learn.py) now optimizes a two-test decision tree using 11 engineered local statistics, including expected immediate gain, probability of a positive reply and covariance between probes. The same graph ranks the first and second tests, without an explicit indicator of how many tests remain. A learned graph can condition on the first result because it receives statistics of the subset of historical jobs with that result. The empirical distribution, terminal decision and contingency tree are rebuilt with local experience. The arithmetic program itself stays fixed. The goal changes the payoff matrix used for features and deployment. No search uses cache outcomes. Three programs trained on different overlapping splits of the same compression corpus are evaluated separately and averaged.

For a set of past jobs S, let B(S) be the maximum, over possible final actions, of the sum of their payoffs on S. Let S(i,b) be the subset in which test i gave bit b. The myopic rule maximizes the sum of B(S(i,b)) over b. With two tests, optimize

    max_i sum_b max_{j != i} sum_c B(S(i,b) intersect S(j,c)) / |S|

Moving the second maximum outside the sum over b gives the best fixed pair. These finite optimizations are exact on the practice distribution. A stronger prior can still win on new jobs. They use the same records, tests and terminal decision estimator. They differ in search work. Test-only fitted optima in the JSON are descriptive and never passed to the learner.

## Locked evaluation

Each column uses all 512 prior jobs. Forecast is mean squared error in squared percentage points, lower is better. Selection is bytes saved or cache hit percentage, higher is better. One test maximizes immediate gain. Fixed and adaptive planners optimize over two tests. Myopic replans after the first bit. Blind is separately trained on the same compression histories and denied first-bit access only when scheduling. Flip reverses that bit only for scheduling, then answers the actual second question and gives both truthful observations to the final decision.

| Forecast | No test | One | Fixed pair | Myopic | Planner | Learned | Blind | Flip learned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Compression | 179.44 | 102.34 | 89.10 | 86.58 | 85.80 | 91.71 | 99.10 | 98.57 |
| Cache | 270.56 | 125.01 | 86.81 | 76.67 | 75.20 | 82.00 | 113.72 | 128.99 |
| Cache with scans | 714.70 | 193.65 | 109.66 | 81.91 | 82.65 | 126.46 | 164.39 | 246.72 |

| Selection | No test | One | Fixed pair | Myopic | Planner | Learned | Blind | Flip learned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Compression | 10.241 | 12.201 | 12.331 | 12.385 | 12.414 | 12.372 | 12.264 | 12.244 |
| Cache | 73.780 | 73.775 | 73.757 | 73.756 | 73.765 | 73.754 | 73.765 | 73.768 |
| Cache with scans | 59.958 | 60.569 | 60.977 | 60.577 | 61.071 | 60.117 | 60.268 | 60.048 |

The planner beat fixed and flipped in five of six settings. Original cache selection failed. In cache forecasting the learned investigator reduced error by 4.81 [2.66, 7.06] versus fixed, but myopic beat it by 5.33 [2.57, 8.29]. With scans, the learned investigator lost to fixed by 16.80 [8.35, 25.54] on forecasting and .860 [.713, 1.018] percentage points on deployment. Even here its true replies beat flipped replies on forecasting by 120.26 [111.88, 127.69]. A large intervention effect can coexist with poor choices.

On scanned cache selection, the planner gained .095 [.025, .166] points over fixed and .749 [.597, .915] over flipping the first reply for scheduling. Supplying the other goal only to the measurement chooser cost 1.108 [.971, 1.242] points. The learned procedure's benefit over its own flipped schedule was .069 [−.071, .197]. These are 95% paired history bootstrap intervals conditional on the frozen programs. They are descriptive with no correction for multiple tests. A significant difference for one objective and an uncertain one for another does not by itself certify an interaction.

## Does the experience improve the next investigation?

| Learned procedure | 16 jobs | 128 | 512 | 16 repeated to 512 |
|---|---:|---:|---:|---:|
| Compression forecast | 150.79 | 95.37 | 91.71 | 150.53 |
| Cache forecast | 100.83 | 86.43 | 82.00 | 100.83 |
| Scans forecast | 190.17 | 137.11 | 126.46 | 190.17 |
| Compression selection | 11.317 | 12.283 | 12.372 | 11.317 |
| Cache selection | 73.738 | 73.747 | 73.754 | 73.737 |
| Scans selection | 59.158 | 60.092 | 60.117 | 59.158 |

New jobs improved forecasts more than repeating 16 jobs. Some replay scores move slightly as floating point ties change. This comparison changes both the selection of measurements and their interpretation. An exploratory [factorial check](duel_swap.py) gave the terminal decision 512 past jobs while leaving scheduling at 16, then changed scheduling to 512. In that order, of the 59.08 reduction in compression forecast error, 58.10 came from the final estimator and .97 [−1.84, 3.99] from scheduling. For cache the split was 14.07 and 4.76. With scans it was 31.97 and 31.73. Components depend on the order of the swap. On scanned deployment, .803 of the .959 point gain came from the estimator. The remaining .156 [−.084, .374] was uncertain. There is no general evidence of a better procedure for investigation. Independent reconstruction of the terminal choices by filtering raw histories matched the checked aggregate utilities within 2e-14, including the crossed conditions.

## What failed in the mechanism

Two exploratory checks used the same held-out jobs. They cannot serve as replication.

1. [Restricting the next test](duel_methods.py). A binary search can distinguish four intervals of one number in two steps, compared with three for two fixed thresholds. Let the planner precommit both method identities and adapt only the second threshold. On scanned deployment it scored 61.074 against 61.071 unrestricted, a difference of −.002 [−.012, .004] for unrestricted. The full planner actually changed the second method between branches in 3 of 16 histories. A strong result against a fixed pair provides little evidence of deciding *which method* to investigate here. On scanned forecasts the unrestricted planner did lower error by 8.49 [5.18, 11.90] versus precommitted identities. This is the more diagnostic question. Restoring the reply reproduced both the second test and the output.
2. [Swapping each decision](duel_local.py). On scanned forecasts, individual programs 709, 710, 711 scored 210.17, 83.26, 85.96 MSE. The first always began by measuring the direct-mapped cache. On average its first question offered 52% of the best immediate gain, compared with about 99% for the others. Replacing its second choice by the immediate-gain rule cut error to 117.24. Replacing just the first cut error to 98.01. The myopic policy throughout gave 81.91. All three programs matter to the locked mean. On scanned deployment **all three** improved when the last question alone used immediate gain, from 60.117 to 60.748 on average. They still lost to the best fixed pair. The code gives a single scoring function two different jobs. At the last purchase the practice objective is solved by immediate gain. Earlier it may pay to set up a later decision. A plausible cause is conflating those jobs. These substitutions identify poor choices, without proving why the training algorithm produced them.

**Decision.** Retire this menu as an optimization target. Use the terminal decision value as a control and learn to estimate the benefit of future conditional decisions where exact enumeration is impossible. Require a task in which a precommitted method with adaptive thresholds loses, and separately score which choice benefited from more history. Keep current-access cost, discovery compute and transfer of the procedure distinct. This work establishes neither autonomous invention nor recursive improvement.

## Work and reproduction

There were 564 live and 550 blind candidates including rejects across three searches. These represented 11,586,816 and 11,299,200 policy-job evaluations via table reuse. Initial development used 266,240 method-input executions across the three 4,096-job pilots. One full fresh pass used 931,840 including unchosen methods. The factorial check regenerated that pass, the threshold check regenerated both cache panels (573,440) and the step check regenerated scans (286,720). These counts omit feature arithmetic, exploratory analyses and setup overhead. No equality of training compute or human efficiency is implied. Runner environment as in [field](field.md). Use a scratch copy in evidence. Aggregates use 100 − MSE/100 as prediction utility. Convert prediction gains back to error reductions by multiplying by 100.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python duel_world.py compress 4096 13141
python duel_learn.py > regenerated_winners.json
for d in cache phases compress; do
    python duel_grade.py "$d" > "duel_${d}.jsonl"
    python duel_swap.py "$d" > "duel_swap_${d}.jsonl"
done
for d in cache phases; do
    python duel_methods.py "$d" > "duel_methods_${d}.jsonl"
done
python duel_grade.py > regenerated_summary.json
python duel_swap.py
python duel_methods.py
python duel_local.py > regenerated_local.jsonl
```

The frozen winners are the default inputs. The original check labeled 16-job flip discrepancies with a 512 suffix from the preceding loop. The saved keys were relabeled to match the actual 16-job decision and the summary rechecked. No scores changed.
