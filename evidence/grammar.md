# Where does the simulator lose information?

This is exploratory work on the same 64 synthetic problems in [the earlier test](belief.md). All intervals use paired resampling of the 16 operation histories. No additional independent replication is implied.

## Reconstructing 3,072 risk forecasts

[Driver](risk_surface.py) · [Estimates](surface.json) · [Rows 0](surface_0.jsonl) · [1](surface_1.jsonl) · [2](surface_2.jsonl) · [3](surface_3.jsonl)

I reran the acquisition calculation with actual replies inaccessible. The chosen IDs matched on every problem. Only afterwards did I join the predicted risks to the recorded counterfactual grades.

| Purchase | Expected MSE | Observed MSE | Underestimate |
|---|---:|---:|---:|
| Uniform across 48 offers | .10421 | .17793 | .07372 |
| Lowest simulated loss | .05803 | .13296 | .07493 |
| Product | .07623 | .16483 | .08860 |

Selecting the minimum added .00121 [-.02260, .01976] to the average forecast error. Optimism already exists before selection. The expected gain relative to uniform was .04618, the realized gain .04496. This comparison uses the fixed shortlist.

## What survived the ninth observation?

[Decomposition](limits.py) · [Estimates](limits.json) · [Rows 0](limit_0.jsonl) · [1](limit_1.jsonl) · [2](limit_2.jsonl) · [3](limit_3.jsonl)

At the actual chosen observation I recovered all 4,000 programs and their fresh affine fits. The exported winner's .13296 MSE falls to .10244 using the weighted mean of their predictions. The difference is .03053 [.01938, .04150]. Deploying the whole set would be expensive. Choosing the best existing fit on the grading answers would achieve .04199. That number measures available possibilities with hindsight only. On seven recipients even the best exceeds .1.

For winner w, weighted prediction m and answer y, squared loss splits into (m-y)² + (w-m)² + 2(w-m)(m-y). The three empirical components are .10244, .03095 and -.00042. The posterior estimates only .05911 for the first component through its predictive variance. This shortfall of .04333 [.00712, .09229] remains even after allowing an unrestricted mixture. The ninth answer and held-out inputs imply posterior risk .09006 for the winner, .03203 higher than forecast before purchase. The last comparison changes both the simulated answers and the probe inputs. Neither contribution is separately identified. Reconstructing all forecasts and the decomposition cost 172.15 and 48.93 additional CPU seconds.

## Can the system learn which computations tend to go together?

[Memory](../swm/src/swm2/v3gpu/grammar.py) · [Study](grammar_study.py) · [Checks](audit_grammar.py) · [Estimates](grammar_results.json) · [Rows 0](grammar_0.jsonl) · [1](grammar_1.jsonl) · [2](grammar_2.jsonl) · [3](grammar_3.jsonl)

The learner observes 12 short tasks of 32 examples apiece per history. It never receives their input assignments, signs or operations. For each task it fits 6,720 short programs. The input format and two-instruction practice grammar are supplied. Each task contributes one soft count over parent, child and sign, weighted by its regularized fit. An internal output's sign matters to the parent even though its own affine readout can absorb the sign. The learned frequencies use a half-count per alternative. Sum log probability ratios to uniform over internal edges and add that bias to the coarse screen and the final program weights. This changes which input assignments reach execution and the next question. All arms use the same base operations, product acquisition, four purchases, 143,200 candidate fits and fresh readouts.

| Prior | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|
| None | .20815 | .16483 | .13388 | .12808 | .05838 |
| Sign only | .19321 | .14299 | .12774 | .11119 | .05406 |
| Parent-child and sign | .15759 | .13700 | .10774 | .10788 | .05729 |
| Parent-child association reversed | .24258 | .18768 | .14820 | .12443 | .06675 |
| None with the learned rule's purchases | .20815 | .16029 | .11353 | .12100 | .07042 |

The short tasks and deeper test chains both alternate operations by construction. The gain over no prior starts at .05056 [.01311, .10509] and falls to .00109 [-.02928, .03170]. **This improves the initial guess here. It does not establish better subsequent learning.** The development study used 282.10 additional CPU seconds, including 80,640 practice fits per history, plus the previously measured bank cost. Keep the prior experimental. Test transfer on histories where relationships can reverse. Test whether a short executable mixture preserves the uncertainty lost when exporting one program.

## Replay

Use the earlier bank cache and the environment in the [README](README.md). Each driver includes the calculation of one group and uses no stored test feedback in a decision.

    python evidence/risk_surface.py {0..15} > risk.jsonl
    python evidence/risk_surface.py read risk.jsonl
    python evidence/limits.py evidence/belief_?.jsonl > limit.jsonl
    python evidence/limits.py read limit.jsonl
    python evidence/grammar_study.py {0..15} > grammar.jsonl
    python evidence/audit_grammar.py grammar.jsonl
