# When a bad graph can explain almost any measurement

[Plan and code frozen before the two panels](https://github.com/fnstggl/agentrs/blob/466e1bf9ee4311cddcaa5c67926598e0056bdb06/evidence/density_plan.md) · [Results](density_results.json) · [Per-recipient fixed decisions](density_fixed.jsonl)

**Use the normalized likelihood when comparing graphs. Keep the live buyer experimental.** The fixed-evidence comparison passed the paired improvement test in both panels. It missed the requirement of at least 10% in both. The live comparison failed against the original buyer and trained blind control.

## Why the wrong graph won

The first eight observations estimate a scale s for each candidate from its own calibration errors. For each further measurement with residual r the old reader added

    -2.5 log(1 + r² / (4 s²))

This is only part of a Student t log density. A graph that estimated a very large s got to count many different outcomes as plausible without paying for spreading probability over them. The [batch reader](density.cjs) subtracts n log(s) for n new observations. The [incremental reader](density_belief.cjs) subtracts log(s) at each update. The term cancels between parameters within a graph and between graphs with equal scales. It matters when comparing graphs with different scales. This is a conditional approximation with a plug-in scale. It does not guarantee calibrated uncertainty.

The motivating case was an unrelated switch in history 16123. Graph 13 fit calibration poorly with scale 0.56070. Graph 77 had scale 0.11977. The old reader favored 13 by 10.839 log units. The correction moved the comparison by 24 log(0.56070 / 0.11977), about 37.046 log units. The winner became 77, which matched the planted tree and site. Its normalized probability rose from 0.000015 to 0.999999. After a fresh fit, error fell from 0.78668 to 0.29477. This case motivated the fix and is excluded from both panels. Recovering the tree did not recover the unrelated switch function.

## Same 32 measurements, one graph

All 128 prior crossover recipient losses reproduced to 1e-10. The two test panels used disjoint groups of 64 histories outside that crossover. These source histories had appeared in prior work, but the target draws were new for these histories. Each history supplied a related and unrelated switch, each scored on 96 questions. Lower MSE is better. Intervals use 10,000 paired history resamples stratified by history ID modulo eight.

| Panel | Original | Corrected | Reduction | 95% interval on absolute reduction | Improved / tied / hurt histories |
|---|---:|---:|---:|---:|---:|
| A | .051204 | .045292 | 11.55% | [.000048, .012580] | 5 / 57 / 2 |
| B, shifted timing | .043642 | .039772 | 8.87% | [.000187, .009893] | 4 / 60 / 0 |

The new score changed 14 of 256 winners. Six became exact tree and site matches, all on unrelated switches. No exact match was lost. In the other eight changes the actual tree and site were absent from the candidate set. Five improved and three regressed. All three regressions were in histories 16139 and 16152. Removing the single best history in each panel leaves mean gains of .00326 and .00109. Most problems were unaffected. The lower bounds are close to zero.

## What changed during investigation

The [live caller](density_live.cjs) keeps the same learned buyer weights. It chooses four settings conditional on prior replies and records a forecast before each purchase. The 12-row fit has eight common readings and four purchases. The 32-row fit keeps the graph fixed and adds 20 independent measurements. Restart reopens selection on exactly those same 32. Each fit rebuilds the readout. The two readers agreed with their respective batch implementations at four purchases.

| Arm | A at 12 | A at 32 | B at 12 | B at 32 |
|---|---:|---:|---:|---:|
| Original | .06342 | .05618 | .05577 | .04680 |
| Trained input-only buyer | .07206 | .06269 | .05635 | .04918 |
| Corrected | .05784 | .04920 | .05201 | .04520 |
| Corrected, timing replies crossed for choice only | .18306 | .17606 | .17229 | .16282 |
| Corrected, restart | | .04474 | | .04004 |

Holding purchases fixed, changing only the scoring rule changed **zero** four-purchase winners in either direction. Letting the readers choose their own purchases changed 41 of 256 winners. Any live difference at four comes through the experimental trajectory. Paired intervals against both the original and the blind buyer include zero at four and at the later refit. Crossed timing replies hurt in both, with true observations restored for fitting. This establishes feedback sensitivity, while the trained blind buyer still has access to true replies for final inference.

Reopening the graph at 32 beat freezing it after four probes by .00446 [.00169, .00773] and .00517 [.00120, .01159]. This comparison costs extra inference. It suggests reopening the computation when later measurements arrive. The data do not show a compute advantage or a learned stopping rule.

These experiments use an authored graph language and simulated devices. No claims about other worker results, human efficiency or recursive improvement follow.

## Reproduce from the evidence directory

Run with Node.js 24 and Bash. The [reader](density_read.cjs) can also be run directly on the archived files. Recorded elapsed time includes control and verification work and varies by machine.

```bash
node density_panel.cjs learnsrc_{0..47}.jsonl > density_fixed.jsonl
node density_live.cjs learnsrc_{8..15}.jsonl > density_active_0.jsonl
node density_live.cjs learnsrc_{16..23}.jsonl > density_active_1.jsonl
node density_live.cjs learnsrc_{32..39}.jsonl > density_active_2.jsonl
node density_live.cjs learnsrc_{40..47}.jsonl > density_active_3.jsonl
node density_read.cjs
```
