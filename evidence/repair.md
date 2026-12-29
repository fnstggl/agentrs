# Training on measurements that tell you nothing

[Diagnostic design](repair_plan.md) · [Code](lab/repair.py) · [Independent replay](test_repair.py) · [Board outcomes](repair.jsonl) · [Summary](repair_summary.json)

The two-command test forced a first press. The later receding-window buyer also considers sampling before any press. Its training set contained zero examples of this use of a reading. After examining three histories during the longer panel I fixed the diagnostic and generated 128 other boards. Correction after tracing the seed offsets. Each of eight checkpoints used 512 practice starts with six trials per board. The expanded arm used another 512 distinct starts to measure the unchanged setting. Both sets contain direct and hidden bindings. Its measured incremental score was zero on all 4,096 training starts. The expanded fit uses these returns directly. There is no manually specified penalty on an unchanged state.

| Four allowed commands | Quality | Net | Immediate reading |
|---|---:|---:|---:|
| Original receding value policy | .7266 | .6962 | 55/128 |
| Forbid unchanged readings | .8281 | .7982 | 0 |
| Expanded practice | .9141 | .8803 | 0 |
| Rename binary values symmetrically, expanded | .9141 | .8803 | 0 |
| Also anchor press predictions at the first frame | .9141 | .8805 | 0 |
| Symmetric encoding, original data | .8516 | .8206 | 0 |
| Exact blind script for this distribution | .8828 | .8378 | 0 |
| Supplied adaptive rule | .8984 | .8654 | 0 |

Adding the missing state increased net by .1841 [.1127,.2554] over the original and .0821 [.0430,.1210] over a veto. Intervals resample whole histories. The expanded buyer obtained 111 readings distinguishing the two explanations, zero noninformative readings and 17 episodes without a reading. The veto obtained 90 useful readings. A ridge refit changes the values of related observations as well. This test identifies the effect of adding those data, without establishing that the buyer inferred a general principle. The symmetric representation gave no clear additional benefit.

The comparison against the analytical controls is descriptive, added to the paired reducer after seeing the data. Net over the blind script was .0425 [.0111,.0666], below .05. Net over the adaptive rule was .0149 [−.0313,.0609]. The expanded buyer solved all direct boards and 82.8% of shuffled boards. The exact expected adaptive ceiling is .9153 net. A favorable draw of wiring can make a particular strategy appear better in a small sample.

The expanded fit costs one more read and two fresh training fits per practice start. Use the simpler expanded model as the next candidate. This is an externally designed training correction on one family. It relies on signed projections, a two-step window, skipping already attempted buttons and committing after one measurement. No proof of invention, matched compute savings or human efficiency follows.

```sh
python -m lab.repair /tmp/lab_runs 101 109 > /tmp/repair.jsonl
python -m lab.repair /tmp/repair.jsonl
python -m unittest test_repair
```
