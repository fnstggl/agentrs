# Do questions that predict other outcomes buy more learning?

**Reject the new rule for promotion.** This was a follow-up to [a case where the observations made a large difference](protect.md). The question choices changed, but the new strategy lost on average to every control. This is a negative result on fresh synthetic problems. The original disagreement rule remains the reference.

[Lock](https://github.com/fnstggl/agentrs/blob/114f80b0992d4c701b363cb88efb40a10b9b8fb5/evidence/remote_plan.md) | [Procedure](../swm/src/swm2/v3gpu/refine.py) | [Driver](remote.py) | [Results](remote_panel.json) | [Audit](remote_audit.json)

## Intervention

On each of four decisions, the protected investigator has candidate programs with normalized scores and predictions for the remaining offers. Its usual action maximizes weighted variance. The new score adds up squared covariances between the candidate offer and each other available input, then divides by that candidate's variance plus .001. This would be the expected total variance reduction on other inputs under a linear Gaussian observation update with noise variance .001. That approximation is a hypothesis, not a property of the discrete graph search.

The fixed ranking uses the new scores from the first round for all four purchases. Linear D-optimal design uses only input geometry. All methods start with the same eight rows and forecasts, inquire about four of 48 offers, and predict the same 96 withheld outcomes with a fresh affine fit. One incumbent wiring can survive the last rescreen. The query inputs and grades are unavailable to the acquisition method.

| Selection | Pooled 12-row MSE | Related | Changed | Earlier nesting | New nesting |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disagreement | .04196 | .03611 | .04780 | .04245 | .04146 |
| Covariance, recomputed | .05873 | .05021 | .06726 | .07055 | .04692 |
| Covariance, fixed order | .05598 | .05536 | .05659 | .06363 | .04832 |
| D-optimal design | .05258 | .03411 | .07105 | .06309 | .04207 |

The initial MSE was .16052. Dynamic covariance changed the set of purchased observations relative to disagreement on 47/48 recipients and relative to its initial ranking on 48/48. The discrepancy survives omitting the worst history for covariance. Disagreement minus covariance was -.01678 [-.03437, .00001]. Fixed order minus covariance was -.00276 [-.01216, .00729]. Linear design minus covariance was -.00615 [-.02817, .01253]. On changed problems the disagreement contrast failed the harm limit of -.01. Disagreement's advantage over linear design was .01063 [-.00226, .02293]. No superiority over linear design is established.

These intervals resample 12 whole histories, pairing both perturbations and both compositions within a history. They measure variation in this particular simulator. A simple explanation is that the score estimates how a linear belief update would change other predictions, whereas the program is reselected after a discrete screening step. Maximizing a forecast covariance need not preserve a useful wiring. The intervention does not isolate this explanation.

## Costs

The 192 episodes used 27,494,400 candidate fits. Total process time was 195.88 CPU seconds, including 70.82 for shared practice. Each history used 1,376 base observations and 768 direction examples. After practice the four methods took 31.90, 29.93, 31.84 and 31.30 CPU seconds in table order. Each method considered the same number of programs. Covariance requires extra arithmetic and the small timing differences do not establish a speed advantage.

```sh
python evidence/remote.py read evidence/remote_?.jsonl
python evidence/audit_remote.py
python evidence/test_remote.py
```

The tests independently score the first offer, change every unobserved answer, and check that frozen and label-blind orders ignore all responses. All 29 tests in the evidence suite passed. A simulation-only session is described in [the local comparison protocol](paired_session.md). No human data are in these results.
