# Finding the right time to read a sensor

[Design fixed before evaluation](lag_plan.md) at cdd2d397514786ee7ab87d63b59b0ce567bb5890. [Raw comparisons](lag_results.json). [Post-test interventions](lag_diagnosis.jsonl).

A system at rest conceals which past readings matter. Each of 64 histories supplies two new recipients with identical eight demonstrations, effects, noise and intervention options. The two recipients use different time steps for every input. Four of 24 transients can be measured. Each measurement updates the distribution over 576 computations times 81 delay patterns. The investigator commits to one program, without readout weights, before seeing the rest. Fresh fits use the 12 available rows or all 32. Independent queries vary every input over time. The task gives the format of a short sensor history. No continuous control, external application, or free invention of a memory primitive is tested.

## What changed

[Buyer training](lag_practice.cjs) used 64 prior histories with two time steps. For each of four decisions we sampled six actions, graded their resulting committees on 96 practice questions, and fitted a linear score on seven statistics of competing forecasts to predict pairwise utility. The [blind version](lag_train.cjs) received the same outcomes with forecasts frozen at eight. Both deployed on unseen histories with three time steps. Each deployment uses a single program selected by proximity to the committee on the public pool. The practice objective and deployed objective therefore differ.

| Program selection or buyer | Exact delay vectors /128 | Loss at 12 | Unchanged program refit at 32 |
|---|---:|---:|---:|
| Live trained buyer | 112 | .02309 | .02129 |
| Bounded disagreement | 113 | .01935 | .01747 |
| Variance | 104 | .02315 | .02225 |
| Soft separation | 111 | .03227 | .03147 |
| Random order | 59 | .08667 | .07536 |
| Frozen disagreement | 89 | .03500 | .03296 |
| Trained blind buyer | 93 | .03969 | .03861 |
| Other twin picks, true answers | 97 | .03123 | .02820 |
| Frozen initial program | 1 | .25792 | .22651 |
| True purchase IDs, twin answers for selection only | 0 | .29860 | .25704 |
| Replace only delays with that selection | | .29883 | .25706 |
| Remove delays from live program | | .23382 | .20009 |
| Search with current values only | | .28004 | .20162 |

**Structural revision passed.** All five required comparisons pass both refits. Swapping only time indices increased error by .27574 [.22291, .33317] at 12 and .23577 [.19147, .28568] at 32. Even after refitting the true labels, wrong bindings break the program. Forced-ID restoration reproduced the original program and trace. Baseline loss at eight was .27132. Choosing anew on all 32 gave .01431, better on average than keeping the learned choice frozen.

**Learned investigation failed its stricter test.** Using the other twin's purchase order cost .00813 [.00271, .01399] at 12 and .00691 [.00236, .01208] at 32. Adaptive choice matters here. But at 12 the advantage over trained blind includes zero [−.00015, .04331], and the cheaper-to-train disagreement rule had lower mean loss. Keep that rule for subsequent work. The live 16-program committee averaged .02142 at 12. No clear advantage over the single export. Intervals resample histories, with both twins kept together.

## What went wrong

Sixteen live programs with at least one incorrect time index account for 72.4% of 12-row squared error. In history 100223, first recipient, the live program chose one wrong time index. On the four bought observations the maximum difference between the fitted chosen and correct structures was .018. On an unbought observation it reached .625.

[Diagnostic only](lag_diagnosis.cjs), after all decisions, giving the correct delays reduces average loss from .02309 to .01343. Giving the entire correct tree reduces it to .00824. Holding purchases fixed but giving exact component functions and letting the investigator infer the tree reduces it to .00211. Both together give .00109. These interventions overlap. Large losses can originate in the earlier component fit and then cause a wrong structural choice. Test improving component learning at fixed observation count before spending more on buyer tuning.

## Costs and checks

The two component functions each cost 128 earlier examples per history. Practice uses 1,536 intervention branches plus 256 trajectory purchases, with 17,104,896 candidate readouts and 24,576 committee refits. Blind feature reconstruction adds 589,824 candidate readouts. The recorded practice and reconstruction took 21.510 and 9.084 summed seconds. The measured panel, including all counterfactuals, took 73.062 summed history seconds in Node 24. Per history it evaluates 103 temporal reads of 46,656 candidates and ten reads of 576 candidates, totaling 307,924,992 candidate readouts. This includes forced replay, two restarts and the initial blind calculation. One ordinary live decision path uses five reads. The common refit reveals 20 more labels than the own refit. Additional oracle diagnosis took 22.603 seconds. These figures exclude design, independent verification and pilot costs. No claim about all-in savings.

Run `python evidence/audit_lag.py` for the NumPy weight and paired checks and `node evidence/verify_lag.cjs` to regenerate targets and independently refit serialized trees. Across 8,064 checks of observations and scores, maximum absolute difference was below 7e-16. Timing can vary. The audit excludes the restart and committee from standalone tree reconstruction. The algorithm chooses from an engineered language. Neither autonomous invention nor improvement of the research procedure follows from success on the delay task.
