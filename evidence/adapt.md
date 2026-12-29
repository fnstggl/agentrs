# When one reading contradicts a program

[Prospective test](adapt_plan.md) · [Likelihood](exceptions.cjs) · [Deployment](adapt_panel.cjs) · [Results](adapt_results.json) · [Independent aggregation](adapt_audit.json)

**The new fit improves prediction on these tasks. The stronger tests for promotion and accelerated learning both failed.** These are fresh simulated devices in known families. The investigator had no access to hidden parameters. There are 96 histories, each paired across two switch geometries. The primary score is mean squared error on new questions, averaging familiar and logarithmic disturbances and both geometries within history.

| Method | 16 observations | 32 observations | 16 repeated |
|---|---:|---:|---:|
| Original source | .009889 | .008316 | .010417 |
| Revised source | .007255 | .006756 | .007644 |
| Equal blend of the above | .007316 | .006558 | .007657 |
| Blend with worst residual removed | .007057 | .006021 | .007397 |
| Blend with uncertain observations | .006792 | .005856 | .007096 |
| Two chosen tests, previous fit | .011739 | .007343 | .012003 |
| Two chosen tests, worst residual removed | .007573 | .006067 | .010223 |
| Two chosen tests, uncertain observations | .007240 | .005930 | .007654 |

With ordinary purchases the mean advantage over the old blend was .000525 [.000138,.001073] and .000703 [.000177,.001523], respectively 7.2% and 10.7%. At 32 it won in 63/96 histories. The median advantage was only .00000088. Removing the top three wins left .000202. The fraction of the 384 related cases under or at .01 error rose from 87.8% to 89.6%. These cases share histories. At 32 the mean gain appeared in both cornered (.000336) and smooth (.001069) cases. The stable and misleading protection test passed.

On the previous two-test policy the same change to fitting alone lowered 16-row error by 38.3%. The cheap deletion control recovered much of that. Its difference from the new fit was .000333 [−.000004,.000740] at 16. The ordinary method also failed to reliably beat the single revised source at 16 (.000464 [−.000158,.001126]). Both comparisons were required. The tests do not justify adopting the two-test buying policy.

### What changed

A plausible program can be wrong in one region. The old refit used one noise scale. The new one integrates over which zero, one or two observations have residual variance multiplied by 100. Every reading is eligible, including the prefix. This models local misspecification as extra variance. It cannot distinguish a broken sensor from an unmodeled branch. The prior probabilities .50, .35 and .15 and the variance ratio were engineering choices. Learned source functions and the historical prior on how a graph changes are inherited.

For each program and amplitude let z be its output vector, Y the readings and W a diagonal precision matrix (1 or .01). Fit an affine readout by minimizing weighted squared error plus .003 times slope squared. Denote this minimum by E and the weighted centered sum of squares of z plus .003 by d. Up to factors constant across models, each component has weight

    prior(program, amplitude, exceptions)
      × sqrt(det(W) / (sum(weights) × d))
      × (.016 + E)^(-(n + 3)/2).

We integrate predictions with those weights. The implementation uses one or two rank updates of the ordinary fit. The unchanged search exports a roster after 16 observations. No model, posterior or readout fitted on later questions is available during that search. The new likelihood can change which structure dominates the roster. It cannot recover an absent structure.

### Does it learn faster?

The 32-observation fit beat repeating the first 16 by .001240 [.000837,.001687]. Repetition can increase overconfidence. Relative to 16 unique observations alone, new observations reduced error by .000936 [.000616,.001294], with 72/96 wins. The improvement in that reduction over the ordinary blend was only .000178 [−.000397,.001002]. One timing regime lost. The new learner with 16 observations still trailed the old blend with 32 on average. No sample-efficiency multiple follows.

### Verification and cost

The [direct scalar tests](exceptions_test.cjs) checked 7,030 component fits (largest discrepancy 2.0e−13). A [second implementation](adapt_verify.cjs) fit each subset directly on six histories, starting with the first in every fourth block. [27,648 predictions](adapt_verify.jsonl) agreed to within 2.7e−14 relative to one plus absolute reference. These share graph execution. The [Python reader](audit_adapt.py) reproduced 135 contrasts and the decisions. The study evaluated 222,549,630 combinations of program, amplitude and exception subset across fits, including replay, controls using the new method and both twins. This count excludes upstream work and conventional fits. Workers took 864.7 summed elapsed seconds for the panel, excluding input history generation, training, pilots, diagnostics and checks. All historical practice and the source cost detailed in [span](span.md) still apply. This is a larger computational budget. There is no equal-compute, human, or descendant gain claim.

Run in a disposable copy of evidence with the archived inputs and Node and NumPy.

```sh
node exceptions_test.cjs
for i in $(seq 0 23); do node adapt_panel.cjs adaptbase_$i.jsonl > adapt_$i.jsonl; done
node adapt_read.cjs > adapt_results.json
node adapt_verify.cjs $(printf 'adapt_%s.jsonl ' 0 4 8 12 16 20) > adapt_verify.jsonl
python audit_adapt.py > adapt_audit.json
node adapt_trace.cjs $(printf 'adaptbase_%s.jsonl ' $(seq 0 23)) > adapt_trace.jsonl
python adapt_trace.py > adapt_trace.json
```

### Which errors survive?

After scoring, a [privileged diagnostic](adapt_trace.cjs) changed only the initial wiring to the true one and reran search and refitting on the same observations. Five of the 192 twins had an incorrect graph, accounting for 28.3% of the related error. Three delays and two orderings differed. Mean related loss fell .005856 to .004548, a 22.3% reduction. On cornered example 5113 the input numbered 5 replaced 9. The familiar error fell .17788 to .06472 under correction.

Separately, in *stable* cases only, supply the true initial graph and tell the learner there is no change. With a standard affine fit the estimated components yield .003773. Replacing the smooth component alone with its true function yields .002987, the switching component alone .002187 and both .000958. Even correct wiring leaves substantial room to improve the learned operations. The two interventions have different conditioning and cannot be added together. [Measurements](adapt_trace.jsonl) · [Summary](adapt_trace.json) · [Reader](adapt_trace.py). None is a deployable improvement.
