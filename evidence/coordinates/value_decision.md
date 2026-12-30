# Shared uncertainty helps. The cheaper coverage schedule survives.

[Registered plan](https://github.com/fnstggl/agentrs/blob/6c73818ea5c6efda3029c8ceeba6d763d30b1faa/evidence/coordinates/value_plan.md) · [Results](value_results.json) · [First study](decision.md) · [Buyer](../lab/coordinate_value.py) · [Audit](../lab/value_report.py)

**Failed joint test. Hold G2. Retire this circuit after the two studies.** Keep coverage as the inexpensive comparator. No claim of autonomous invention.

The earlier rule can assign zero value to a completely unobserved group when all candidate graphs predict 50%. One answer can still determine every response in the group. The new buyer accounts for this shared uncertainty and predicts the single program it would deploy after each possible answer. The cut removes just the shared term. The fallback on inconsistent data is heuristic.

Sixteen fresh histories 88201–88216. Two openings per history on each of six tasks, 192 jobs in all. Primary means cover 96 jobs on parity of three bits, switch and majority. The machine is common across histories with a new hidden coordinate system per history. Each buyer sees the same eight opening labels, buys eight, freezes structure and gets another sixteen passive labels for refitting. Coverage commits to all eight probes from the opening inputs and learned coordinates. The batch restart uses the live transcript and can choose again at 32.

| Accuracy (%) | All 16 | All 32 | Unseen 16 | Unseen 32 |
|---|---:|---:|---:|---:|
| Live |95.64|96.03|94.68|94.80|
| Shared term cut |90.10|94.30|88.60|92.46|
| Mixture objective |95.90|96.00|94.53|94.20|
| Old variance |92.38|96.61|90.96|95.39|
| Coverage |96.32|96.61|95.48|95.77|
| Batch restart |95.64|97.53|94.68|96.18|
| Kernel |75.50|89.45|68.46|79.30|
| First dependency removed |66.15|66.31|64.09|60.91|
| Restored |95.64|96.03|94.68|94.80|

All includes all 64 states. Unseen excludes the union of five buyers' 32-label transcripts, averaging 25.40 states. Live is perfect on 79/96 then 80/96 primary jobs. Coverage is perfect on 82/96 at both counts. Live solves keep and invert exactly. Unrelated held-out accuracy is 47.82% at 32.

Paired differences on all states in percentage points, resampling 16 whole histories 20,000 times. At 16, live gains 3.26 [1.50,4.98] over variance and 5.53 [3.55,7.75] over cut. The cut changes the ordered probes on 95/96 primary jobs. Against coverage the difference is −0.68 [−1.89,0.59], against mixture −0.26 [−1.27,0.78]. At 32 the gain over cut is 1.73 [0.52,3.16], over variance −0.59 [−1.43,0.13], over coverage −0.59 [−1.76,0.46]. Shared uncertainty is useful on this panel. There is no demonstrated need to predict the exact deployed graph to get the benefit.

The 16-label tie is structural. Live and restart both call pick on identical observations. The assertion checks that identity. At 32 the batch solver can change projection and live loses 1.50 points [0.52,2.67]. A correct replay check cannot establish a positive margin. The second loss is a separate reason to reject promotion. Removing a dependency damages prediction but that alone cannot establish an advantage over restart. D06 and the original gate remain unchanged.

## Checks and accounting

The buyer commits two alternatives before every live answer. The audit reconstructs all 3,072 live branch choices (and as many cut branches) with a dictionary-based selector, checks observations and votes, reconstructs the graph with head entries erased for the freeze comparison and verifies dependency removal and restoration. Acquisition checks serialized programs by traversing all reachable state-action pairs in process. No separate process deployment claim. The source costs 6,425 readings and 132,676 moves, followed by 6,144 earlier task responses per history. A six-bit cube and small projection grammar are supplied. The program still contains a full transition table.

Observed acquisition process CPU per primary job was 62.73 ms live, 63.73 cut, 19.53 mixture, 3.28 variance and 7.92 coverage. Live includes checks of its chosen branches. Live used 130.45 command steps per 32 readings versus coverage 134.50. All runs together took 60.67 process CPU seconds including 1.58 setup, excluding subsequent analysis, development and earlier studies. This is a partial cost comparison.

From evidence with single-threaded BLAS, run python -m unittest test_coordinate_value test_coordinates test_logic_basis and python -m lab.value_report coordinates | cmp - coordinates/value_results.json. Regenerate with python -m lab.value_panel H DIRECTORY/H.json for each history in a fresh directory. Timing and RSS vary.
