# Behavior predicts useful state coordinates. The active buyer loses early.

[Precommitment](https://github.com/fnstggl/agentrs/blob/027f0f5902f80082c3364337b8ca540867a87f76/evidence/coordinates/plan.md) · [Statistics](results.json) · [Post-hoc diagnosis](diagnosis.json) · [Algorithm](../lab/coordinate_fit.py)

16 fresh histories with 96 past sensors each. 288 development jobs, 96 primary. Every history uses the same underlying six-bit device under a new hidden code. Every past sensor is observed in all 64 states. No past output has the same balance as a primary target or its complement. Distinct tasks can still share latent factors by design. Only the binary responses, access words and recovered machine are available to the representation algorithm. It swaps state assignments to make neighbors in a binary cube minimally different on previous tasks. This recovers 82 of 96 hidden axes, versus 60 before swaps. Twelve histories recover all six. The number of axes is inferred from state count assuming a complete binary cube.

| Primary mean accuracy | 16 | 32 | Always unseen at 16 | Always unseen at 32 |
|---|---:|---:|---:|---:|
| Raw machine |58.20|60.29|49.33|49.74|
| Scramble the new coordinates |59.15|60.19|49.48|48.59|
| Rounded FastICA plus raw |81.28|84.86|76.48|80.02|
| Quadratic kernel |74.77|87.66|65.67|75.45|
| Precommitted coverage, learned basis |90.85|91.37|87.91|88.31|
| Active, learned basis |88.35|92.61|84.99|90.16|
| Same basis, batch restart |88.35|94.56|84.99|92.74|

The first two columns include observed states. The last two exclude the union of both 32-reading transcripts, averaging 27.76 states per job. Statistical arrays give mean, paired bootstrap endpoints and worst history. Against the conventional initialization the gain on unseen states is 8.51 points [3.25,14.61] and 10.14 [3.40,17.69]. Removing the first selected dependency and refitting costs 22.56 and 26.46 points on all states, restoration is exact. The unchanged and inverted source tasks stay perfect. On unrelated targets the new solver gets 50.79% on unseen states at 32.

**The registered comparison fails.** At 32 the all-state advantage over the original kernel has interval [-1.92,11.10] points. A subsequent leave-one-out selection across 21 kernel and penalty combinations also leaves uncertainty. The buyer fails against a precommitted schedule with the same coordinates. Rebuilding from all observations exactly recovers its choice at 16 and leads by 1.95 points at 32. The state recoding changes what short projections can express. It still uses an explicit transition lookup over all 64 states. No autonomous architectural invention claim or G2 pass.

## Decomposing the error without credit for privileged information

With every answer available to the evaluator, the best projection in either basis reaches 95.38%, the selected projection reaches 92.97%. At 16 the 11.65 points of error break into 4.62 from the available representation, 2.41 from projection selection and 4.62 from fitted leaf labels. At 32 the last term falls to 0.36. The binding constraint changes with additional evidence.

Crossed refits on the same fixed graph support a mechanism. The active graph improves by 3.74 points [1.86,5.70] with the precommitted examples at 16. The precommitted graph likewise improves 4.26 [2.64,6.02] with its own examples. Those two intervals use the same history resampling as the registration. Crossed arms consume 21.44 distinct readings at 16 and 36.24 at 32 on average. They are diagnostics only. Projection disagreement treats every unseen leaf as a forecast of one half. If every candidate lacks a label, the variance across those forecasts is zero even when a single observation would determine many future answers. The next test must account for that shared uncertainty.

## Accounting and reproduction

The common source costs 6425 readings and 132676 actions before 6144 past sensor responses per history. The recoder considered 1,153,152 swaps and accepted 476 across histories. Mean actions in 32 acquisition words were 131.29 active and 137.44 blind. The run used 53.45 process CPU seconds including source reconstruction, controls and graph verification, excluding later analysis and development. This does not match total costs across methods. Each fresh fit was checked for every reachable state and action. The first offline report request used the missing field practice instead of history and raised KeyError. Corrected only that reader and retained all acquisition records.

From evidence with single-threaded BLAS run python -m unittest test_coordinates test_logic_basis, python -m lab.coordinate_report coordinates and python -m lab.coordinate_loss coordinates. The kernel key in the first report is union_kernel. To regenerate acquisitions run python -m lab.coordinate_panel H DIRECTORY/H.json for H from 88101 through 88116. Timing and RSS will vary.
