# The learned reranker missed its target

[Precommitted correction](https://github.com/fnstggl/agentrs/blob/64fc92b10d08c373bb12f7fdad22c18a71b0eebd/evidence/clean_plan.md) | [Scores and paired intervals](clean_results.json) | [Replay](clean_replay.json)

The four paid replies changed which program ran and helped substantially on fresh synthetic tasks. Training the way the investigator ranks programs failed its test. Keep the simpler inference methods as controls. The invalid original screen remains archived separately.

| Method | MSE at 12 | Same program at 32 | All four delays correct /128 |
|---|---:|---:|---:|
| Previous solver | .02074 | .01809 | 113 |
| Reduced ridge | .02086 | .01836 | 116 |
| Ordinary inference | .02273 | .01714 | 115 |
| Ordinary after excluding uncertain component rows | .01931 | .01655 | 117 |
| Wide proposal | .02786 | .02705 | 106 |
| Prior features only | .02275 | .02222 | 110 |
| Eight practice histories | .02375 | .02149 | 113 |
| Reversed training targets | .02921 | .02876 | 97 |
| 64 practice histories | .02098 | .01830 | 115 |
| Same rule with ordinary purchase IDs | .02034 | .01812 | 114 |
| Duplicating prefix rows for selection | .28951 | .23769 | 2 |
| Fresh selection on 32 | | .01344 | 124 |

The trained rule started at .28393. Keeping the initial program and fitting its output to the real 12 rows gave .26598. Selecting afresh with the new evidence reduced that by .24500 [.20256, .29471]. A genuine use of new information is possible in this environment because settled rows conceal the relevant time steps. At 32, the advantage over reversed practice was .01046 [.00258, .01900], over eight histories .00319 [−.00129, .00920], and over the exclusion rule −.00175 [−.00959, .00601]. The exclusion rule had the lowest mean among four-purchase methods. Its superiority is uncertain. Learning how to rank cannot be credited. Intervals resample 64 paired histories within shape.

## Where it breaks

[After evaluation](clean_diagnose.cjs), I replaced the exported structure or the component models with the corresponding hidden truth and refit the same 32 rows. Across 128 recipients, mean loss fell from .01830 to .01508 with perfect components alone, .00532 with the correct structure alone and .00097 with both. This is conditional on the original decisions. Component errors can also cause a wrong choice upstream. The [14 wrong trees](clean_diagnose.jsonl) account for 78.6% of the total error. Dropping the worst history for diagnosis still leaves .00975 versus .00424 for the correct graph.

[Tracing those misses](clean_misses.cjs) through the [proposal and final decision](clean_misses.jsonl) shows that 11 of 14 correct trees were still among 128 proposals at 12. Nine reached the last 16. Replacing only the fourth purchase with each of the other available ones could recover the exact answer for six cases. In the two worst cases, history 105653, no fourth purchase could do so. The correct computation was missing from every sampled set. One shared observation disagreed sharply with the recovered components. The learned contradiction features run only after the first sample. They cannot bring back a discarded computation. This motivates carrying uncertainty about a failed observation through the original fit, before any narrowing.

## Cost and scope

Each of the original and corrected screens used 64 histories with two 128-measurement component fits per history, two recipients each with eight settled rows, four of 24 paid offers and 96 grading windows. Ten paths including forced selection per recipient, each nominally five times 46,656 candidate scores, plus two restarts per recipient, for 310,542,336 nominal scores per screen. Prefix caching and repeated paths share calculations. Also charge component search, refinement, acquisition forecasts, candidate sampling, terminal medoid and cold fits. Practice reused 64 older histories, 128 recipients, three states per recipient per proposal width, with 576 scores for the first and 46,656 each for the two later states. Two widths, two failed 60-step fits of four arms and one 160-step fit of four arms. Practice, pilots and diagnosis are additional work. The invalid and replacement panels summed to 649.995 and 156.651 seconds respectively, excluding these extras, environment checks and verification. Engines and parallelism differ. No wall-time or all-in savings claimed.

The [cold replay](clean_check.cjs) passed 10,496 checks with maximum error below 9e-16. All 32 new corner histories passed the separate law test. Reproduce using clean_plan.md. Then run node evidence/clean_diagnose.cjs with 0 8 16 24 32 40 48 56 as arguments and save stdout as evidence/clean_diagnose.jsonl. Run node evidence/clean_misses.cjs with indices 0 through 63. Diagnostic interventions use privileged information after the decisions. The grammar, budget and buyer are engineered. This does not establish general invention, human performance or a better descendant.
