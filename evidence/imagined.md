# Can the investigator anticipate the consequences of a measurement?

[Procedure](../swm/src/swm2/v3gpu/imagine.py) · [Driver](imagined_study.py) · [Scores](imagined_summary.json) · [Checks](imagined_audit.json)

The last [teaching comparison](consequence.md) left an average gap of .09725 MSE to the best possible one-purchase outcome in hindsight. This is a retrospective attempt to recover it on the same 64 problems. No new confirmation or autonomous invention is claimed.

## Predict a reply and run the program decision before buying

The investigator starts with 4,000 plausible signed programs, each fitted on eight observations. Their empirical weights depend on fit and prior experience. It draws 12 hypotheses by stratified sampling, sharing the draws across offers. For each hypothesis and each of the 48 offers it predicts a possible response with a noise perturbation. It then refits all 4,000 candidates on each imagined observation using a rank-one update of the centered statistics. It reruns the joint decision on wiring, sign and boundary, as in the actual one-question solver. It measures the resulting error against the sampled world on 48 unlabelled inputs constructed by independently permuting visible columns.

The chosen question has the greatest mean simulated reduction in error. Only its actual answer enters the live refit. All 64 choices went through research_episode and deployment, agreeing with the previously recorded corresponding counterfactual grades to .00002. The analysis measures the decision quality of a supplied planning procedure that uses learned operations. It does not isolate the value of learning the prior.

| One measurement | Actual MSE |
|---|---:|
| Eight examples before purchase | .17876 |
| Choose the most likely program switch | .15755 |
| Maximize predicted movement of outputs | .15193 |
| Maximum disagreement | .14467 |
| Simulate future error | .13823 |
| Leverage times disagreement | .13743 |

The simulator changed 59 of 64 purchases from disagreement. Its gain over disagreement was .00645 [-.01690, .03350], positive on eight of 16 histories. Leaving out its best history reverses the sign. It also failed to beat the product rule. The gain over merely triggering a change was .01933 [.00165, .04069]. Intervals use 5,000 paired resamples of 16 whole histories and are exploratory. These alternatives differ in compute.

## Failure of calibration

The winning action was forecast to save .10014 on average and saved .04053. All 64 forecasts were positive, yet 23 recipients got worse. On the 32 highest forecasts, predicted savings .16138 even exceeded the .11391 actually available in hindsight on average. Realized savings there were only .02865. The mean within-problem rank correlation between predicted and realized gains was .095. Prediction errors and selection of the maximum can both contribute. A simulated world may share the investigator's mistaken assumptions.

## What information was missing?

The [corrected factorial replay](imagined_precise.json) reproduced the loss of every one of the 3,072 recorded single-purchase branches exactly with the factual reply and actual grade. It changed two planned measurements relative to the fast approximation. With precise simulation the mean loss was .13941. The following interventions are grader-only diagnostics. In particular, revealing all potential replies to choose one would violate the acquisition budget.

| Input to the hypothetical refit | Assessment of the refitted program | Realized error of the resulting choice |
|---|---|---:|
| Simulated reply | Same simulated world on synthetic inputs | .13941 |
| Simulated reply | Same simulated world on actual query inputs | .13739 |
| Real reply | Original sampled worlds on synthetic inputs | .17896 |
| Real reply | Original sampled worlds on actual query inputs | .17050 |
| Simulated reply | Actual query grades | .12259 |
| Real reply | Actual query grades | .05979 |

Changing only the distribution of future inputs saved .00202 [-.01156, .01330]. Using the real reply and grading against the original synthetic worlds worsened error by .03955 [.01362, .06847]. A subtlety matters. A simulated reply was always paired with the world that predicted it. Substituting the real reply breaks that pairing. A program that correctly moves away from the original belief can then be penalized for doing so. We cannot infer that accurate observations hurt learning.

## Restoring the link between an answer and the future

For the [next diagnostic](imagined_condition.json), hold every factual response, candidate refit, synthetic input and deployed decision rule fixed. Score each candidate outcome against all 4,000 initial worlds instead of only the 12 sampled ones. First keep the original weights and then recompute them using each hypothetical ninth label. This repeats on all 48 actions. Lower realized loss is better.

| Grader-only choice | MSE |
|---|---:|
| 12 worlds, old belief | .17896 |
| All worlds, old belief | .17648 |
| All worlds, revised belief, initial world predictors | .13524 |
| All worlds, revised belief, refitted world predictors | .13445 |
| Estimate improvement against the original decision with refitted worlds | .13622 |

Reweighting alone helped by .04124 [.01857, .06589]. Refitting the world predictors as well added .00080 [0, .00239]. The evidence for the first change is conditional on seeing every possible response. Evaluating replies against stale beliefs creates an avoidable error in this diagnostic. It does not follow that the original paired simulator made the same mistake.

The [live intervention](imagine_live.py) asks the harder question. Can we get the gain by using only the response distribution predicted by our own model? It samples the same 12 simulated answers per offer as the paired simulator. Instead of grading only against the generator of each reply, it updates the score of every program after that reply and computes its weighted expectation of future squared error. These weights use tempered empirical fit and depend on the answer. They are an approximation, with no guarantee of Bayesian calibration.

[The live version](imagine_live.json) changed 47 of 64 purchases. Its loss was .13301 against .13941 for the original precise simulator, .14467 for disagreement and .13743 for the product rule. The estimated gain over product was .00442 [-.01212, .02118], and -.00074 leaving out the best history. The mean predicted error was .06474, less than half the observed error. The assumptions about the possible worlds remain too optimistic. These exploratory scores justify a fresh test, without a claim of superiority.

[Independent arithmetic from the published choices](imagine_live_audit.json) reproduced all arm means including privileged controls.

## Why the refit implementation matters

The [first reconstruction](imagined_factors.json) exposed a numerical discrepancy. The fast rank-one formula is algebraically equivalent to refitting. Float32 operation order can change the winner in a near tie. The [trace](imagined_rounding.json) found 35 different winners in the seven flagged recipients. The largest grade difference, .04078, came from an internal score margin of just 2.7e-8. Repeating in float64 selected the compressed version in that case. The reference is the actual solver here, irrespective of which numerical approximation is closer to exact arithmetic.

The default Imagine callback now uses the same per-offer fitting and scoring operations as the single-purchase reference. The original faster approximation is explicitly selected with fast=True in the reproduced development run. For causal interpretation use the exact replay above.

## Reproduction and cost

Use the environment in [the acquisition plan](inquiry_plan.md), SciPy 1.17.0 and the cached evaluation banks from [the teaching follow-up](consequence_plan.md). Keep the published consequence and imagined files alongside these scripts.

    python evidence/test_imagine.py
    python evidence/imagined_study.py {0..15} > imagined.jsonl
    python evidence/imagined_study.py read imagined.jsonl
    python evidence/audit_imagined.py
    python evidence/imagined_factors.py
    python evidence/imagined_rounding.py
    python evidence/imagined_precise.py {0..15} > precise.jsonl
    python evidence/imagined_precise.py read precise.jsonl
    python evidence/imagined_condition.py
    python evidence/imagine_live.py {0..15} > simulated_conditional.jsonl
    python evidence/imagine_live.py read simulated_conditional.jsonl
    python evidence/audit_imagine_live.py

The fast procedure consumed 47.35 CPU seconds with 147,456,000 imagined candidate fits and 4,454,400 live candidate fits plus 64 grading readouts. Each of the two diagnostic traversals recomputes the solver and 159,744,000 hypothetical or factual candidate fits. The approximate traversal took 59.23 CPU seconds, the precise one 135.82, and mismatch localization 7.59. A separate one-history rerun after extracting the helper used 7.86 seconds. Directly checking the four live exact decisions from history 1 (including both changed actions) used 7.73 seconds. The offline reweighting test took 45.79 seconds. The conditional policy took 107.59 seconds for the 64 live decisions including 147,456,000 simulated refits and 4,454,400 search fits plus 64 grading readouts. The previous archive, evaluation banks, full grading table, development and tests are additional costs. No efficiency advantage is established.

All 41 evidence tests passed. Test coverage includes unrevealed outcomes and query isolation, agreement of the reference refit on a synthetic case, and weighted expectation versus explicit squared errors. The [arithmetic check](audit_imagine_live.py) has no PyTorch dependency. These checks do not constitute independent replication.
