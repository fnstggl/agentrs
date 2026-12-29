# Checking a contradiction before changing a graph

[Plan](challenge_plan.md) · [Procedure](challenge.cjs) · [Panel](challenge_panel.cjs) · [Results](challenge_results.json) · [Verification](challenge_audit.json)

The generated follow-up procedure recovered 185/192 base graphs on 96 new device histories across unchanged and altered timing. **Reject promotion.** The random follow-up control recovered 183 and had lower average error. Allowing one anomalous observation and choosing new experiments had little reliable advantage over simpler methods on final predictions.

Each case begins with eight neutral settings and allows eight purchased responses. Average over the two internal changes and corresponding timing variants within a history before resampling. Lower prediction error is better.

| Procedure | Purchased-data error | Common 32 refit | Exact graph | Extra neutral probes within budget |
|---|---:|---:|---:|---:|
| Keep | 0.07059 | 0.06536 | 91/192 | 0 |
| Timing transition | 0.02006 | 0.01916 | 175/192 | 0 |
| Transfer topology | 0.02433 | 0.02295 | 166/192 | 0 |
| Allow anomaly | 0.01890 | 0.01801 | 181/192 | 0 |
| Random check | 0.01720 | 0.01622 | 183/192 | 50 |
| Directed check | 0.01825 | 0.01714 | 185/192 | 38 |

Both follow-up arms asked on 31/192 initial systems. Each changed five selected graphs relative to allowing an anomaly alone. The generated procedure had an error advantage of .00181 [−.00010, .00443] over ordinary transitions and −.00105 [−.00544, .00168] over random checks. It met the .005 protection margins against the ordinary transition model. The common refit uses the same 32 observations, excluding any generated neutral settings. Generating a distinct setting consumes an additional observation beyond those 32 in that diagnostic.

## Forensic intervention

The seven wrong graphs account for only about 6% of summed final error across the two timing conditions. On unchanged history 1195, the directed procedure selected the correct graph, yet averaged .70012 across middle and deep changes. [After-the-fact substitution](challenge_case.cjs) holds the chosen edits and rows fixed. It replaces an estimated component with the true simulator function and refits the amplitude and readout. No learner receives this information.

| Case | Actual | Exact smooth component | Exact switching component | Both exact |
|---|---:|---:|---:|---:|
| Middle | 1.03072 | 1.06555 | .30041 | .30977 |
| Deep | .36951 | .38214 | .03001 | .03156 |
| Stable | .19584 | .19646 | .00429 | .00430 |

[Case record](challenge_case.json). One held input contributed 87.07 of approximately 98.95 total squared error in the middle case. The chosen splice multiplied a control by the square of an intermediate output. An error in a nested switch can thus be amplified dramatically. Even with both exact operations the edit is poor. Better recovery of wiring alone cannot solve this. Test whether previous output-only trajectories allow discovery of safer and more accurate activation functions. Preserve all errors, including extreme ones.

## Costs and checks

The source cost was 2,144 historical and 145 calibration measurements, before 16 current ones. Summed worker elapsed times under concurrency were 748 s for source histories, 129 s for source recovery and priors and 395 s for paired conditions and all arms, with identical strategies sharing results. Pilots and verification are extra. No speed advantage is inferred.

Run node challenge_check.cjs on challenge_0.jsonl through challenge_23.jsonl in numeric order into challenge_check.jsonl, then python audit_challenge.py. The [checker](challenge_check.cjs) compared the rank-one deletion formula with independent direct refits on selected programs, replayed conditional choices, checked the budget and reconstructed all final and common fits. The [audit](audit_challenge.py) recomputed the paired comparisons. Maximum difference divided by one plus absolute reference value was below 3.4e−13 across 8,448 checks. Both share simulator code. Run node challenge_case.cjs for the exploratory substitution.
