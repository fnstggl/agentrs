# Does reusing evidence hurt the exported graph?

**The reversal did not recur here.** The [worker result](https://github.com/fnstggl/agentrs/blob/49a2682fac5eb886df4805d5d4e71211e7bfeb65/supervision/REVIEWS/R000081.json) concerns a different implementation. This test supplies a counterexample to a general explanation based on using data twice. It cannot settle why the GPU graph failed.

[Plan and frozen code](https://github.com/fnstggl/agentrs/blob/ac93cfd14888a30135d6862c0ee0ff1489c68aa3/evidence/overlap_plan.md) · [Scores](overlap_data.json) · [Intervals](overlap_results.json) · [Checks](overlap_verify.cjs)

Each of 64 existing source histories provided two fresh sensor recipients and their alternate timing twins. A and B are disjoint blocks of eight observations following eight shared calibration rows. Select one executable graph on A, then fit that graph from scratch with the prefix plus A or the prefix plus B. Repeat with A and B reversed. Cross only the replies for selection. Use true data for every refit. These exchanges charge extra evidence for diagnostics.

For unrelated switch rules, lower mean squared error is better.

| Panel | Same, true | Same, crossed | Disjoint, true | Disjoint, crossed | Change in benefit of truth, 95% interval |
|---|---:|---:|---:|---:|---:|
| A | .07559 | .17968 | .07587 | .18055 | +.00059 [−.00066, .00195] |
| B | .07550 | .16334 | .07334 | .16420 | +.00303 [.00020, .00746] |

Real replies help substantially even when the fit reuses exactly the selection data. Panel B shows a small additional relative benefit after splitting. Neither panel meets the reversal rule. Neither supports a reliable decrease in truthful loss alone from splitting. Each interval resamples 32 histories, stratified by generator subtype. The two directions count once per history.

A proposed alternative chooses a graph approximating the full fitted predictive mean over 24 unlabelled inputs. It changes 7.8% and 18.8% of choices across both recipients in A and B. At the 32-row refit it raises mean loss by .00010 and .00017. Reject that change.

## A failure hidden by the averages

On the unrelated recipients in A, selecting again after 32 observations gave .08964 compared with .07327 for keeping the 16-row graph and refitting. The paired interval includes zero. History 16123 alone contributed .49191 / 32 to the difference. A review of its scores found that the graph selection formula omitted the scale factor of each observation density. This is a separate hypothesis about the sensor implementation. It does not establish the cause of R81.

Run in evidence/ using Node. The computation originally used an in-memory JavaScript runtime. The verification script also ran using Node on four histories with 240 independently recomputed fits. It checks graph restoration and re-evaluates the scores without the cached fitting columns.

```sh
node overlap.cjs learnsrc_{0..7}.jsonl learnsrc_{24..31}.jsonl > regenerated.jsonl
node overlap_verify.cjs
node overlap_read.cjs
```

The archived data file is a JSON array in the same order as the lines. The two readers above use that array. Source parameters, switch representations and graph mutations come from the earlier sensor study. All 84 candidates per history are examined. No learning-speed or human comparison is inferred.
