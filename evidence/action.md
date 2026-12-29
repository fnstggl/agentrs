# A learned first purchase failed to beat random choice

The learned buyer got .13420 mean squared error on 80 fresh recipients. Uniform random choice averaged .13408 over every possible purchase. Stopping at eight gave .15100. Although one answer helped on average, a learned choice was unnecessary to get that benefit. **Do not promote the buyer.**

| Comparator | Error | Comparator minus buyer, paired 95% interval |
|---|---:|---:|
| Leverage × disagreement | .12065 | −.01355 [−.03964, .01226] |
| Predictive variance | .12919 | −.00502 [−.03213, .01967] |
| Shuffled training signal | .12166 | −.01255 [−.03800, .01229] |
| Uniform random | .13408 | −.00013 [−.01842, .01759] |
| Stop | .15100 | +.01680 [.00014, .03475] |
| Best after seeing all outcomes | .06507 | −.06914 [−.09517, −.04421] |

The learned buyer chose differently from the product rule 57 times in 80. It beat only 54.0% of alternatives on average, compared with 60.9% for the product and 62.8% after shuffled training (ties count half). It made 24 predictions worse than stopping, three by more than .1. There is large hindsight variation across purchases, but that includes the effects of unknown noise and a finite grading sample. It gives no guarantee the buyer could anticipate the winning choice. The simple rule remains the incumbent. Its own comparison to random is inconclusive.

## What the buyer learned

[Lock before the new recipients](https://github.com/fnstggl/agentrs/blob/3bcdb8504099ce53bd4946330e1c0dae78e8b79c/evidence/action_plan.md) · [Policy](../swm/src/swm2/v3gpu/action_credit.py) · [Offline practice](action_train.py) · [First purchase](action_trial.py) · [Fitted rule](action_rule.json)

The previous [experiment](credit.md) changed how hypotheses are weighted. That affected both interpretation and acquisition. Here all predictions, priors, updates and inference budgets are identical until the first purchase. The only decision is which one of 48 inputs to measure. There is no refresh at nine. The initial 32 structures and 125 gate variants per structure compete again, and the returned eight programs get fresh affine refits on nine rows.

I trained on 64 completed problems from 16 earlier histories (origin 21463000). Each produced 48 actual alternative measurements with their downstream prediction losses. For each alternative the evaluator uses the recorded candidate outputs for that row, refits the readouts, reruns the learned probability update and selects the eight deployment programs. It measures their mean prediction on 96 other inputs. All 48 outcomes are generated after the online step. They are expensive supervision only available during practice or retrospective evaluation.

The buyer starts from log leverage times variance (the logarithm of the product). It can adjust that score using eleven standardized descriptors. They include uncertainty under a broader prior, covariance with other candidate answers, the expected effect of a readout change elsewhere, and conflict between the representative program and the ensemble. It minimizes expected relative downstream error under a softmax over offers, with a quadratic penalty for departing from the initial score. At deployment it takes the highest score. This learns how to rank offers with a supplied set of diagnostics. It cannot construct a new type of experiment or choose to stop.

On training tasks the resulting choice achieved .06827 MSE. Holding out each training history for the **buyer** gave .07316, versus .08070 for the original product, .07410 for variance and .09006 for the exact average random action. The underlying update rule already had access to shorter practice tasks in these histories. The shuffled control used the same initialization and training steps and the same losses, with their labels reassigned to different offers within each problem.

## How the test works

Use 20 different histories from origin 25790000, keeping the same learned operation banks and motif priors used in the previous study. Supply fresh recipient draws from seeds 31419000 through 31419019. There are 80 recipients and 20 independent histories. Each buyer gets identical available inputs. The learned arm enters research_episode and deploy. The evaluator then reconstructs the effect of every single alternative purchase. Compare the same table on both sides, checking the learned arm on every deployment and the product buyer with 20 additional deployments. This is exact for one measurement up to numerical tolerance. It cannot estimate how alternative sequences of adaptive purchases would unfold over multiple steps.

[Aggregate](action_results.json) · [Reader](audit_action.py) · [Verification](verify_action.py) · [Checks](action_checks.json) · [Test rows 0](action_panel_0.jsonl) · [1](action_panel_1.jsonl)

[Practice rows 0](action_archive_0.jsonl) · [1](action_archive_1.jsonl) · [2](action_archive_2.jsonl) · [3](action_archive_3.jsonl) · [4](action_archive_4.jsonl) · [5](action_archive_5.jsonl) · [6](action_archive_6.jsonl) · [7](action_archive_7.jsonl)


## Cost and audit

Offline practice and fitting took 99.09 CPU seconds, including 3,440,640 preparation fits, 21,254,144 candidate fits including alternatives, and 1,024 fresh readouts. Test preparation took 47.55 seconds and 4,300,800 fits. Live search used 33.99 CPU seconds and 11,207,680 fits. Additional control execution and grading used 8.51 seconds and 2,801,920 fits. Grading plus counterfactual reconstruction used 29.28 seconds with 15,360,000 alternative fits. There were 1,600 fresh test readouts, 80 live purchases, 20 full control purchases and 3,840 diagnostic alternatives including repeated rows. These incremental figures exclude earlier bank and evidence-rule training, tests and development. The product implementation is cheaper than the learned diagnostics. This test matches offers, labels, candidate fits and deployment, without establishing a wall-time advantage.

The offline reconstruction matched all live scores exactly. The separate verifier trained both policies again from the archive, matched the recorded coefficients and all non-timing fields exactly after JSON serialization, regenerated 80 answers, checked mean contrasts, and rejected six corrupted copies. Its CPU time was 3.90 seconds for that successful run. The first verifier compared Python tuples with JSON lists and failed. The fix changes serialization only. Raw outcomes were preserved.

Run `python evidence/audit_action.py` and `python evidence/verify_action.py` in the environment from the plan. Verification uses the same modeling code and is an internal check.
