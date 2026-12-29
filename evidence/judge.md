# Knowing which model to trust can make the deployed learner worse

[Locked design](judge_plan.md) · [Procedure](judge_probe.cjs) · [Live decisions](judge_panel.cjs) · [Results](judge_results.json) · [Verification](judge_audit.json) · [Interventions](judge_account.json)

The feedback test passed. The selector, experiment design and protection tests failed. Do not adopt this buying policy.

## Outcome

Mean squared error on independent questions averaged over the two related changes and two device geometries within each of 96 new histories. Both active and random use two neutral measurements plus six ordinary ones after the initial eight. Plain uses eight ordinary measurements. At 32 the same exported rosters get fresh coefficients, probabilities and output fits. The hidden wiring and response are never provided to the policy.

| Deployment | 16 | 32 |
|---|---:|---:|
| Chosen tests, trained blind | .017114 | .009544 |
| Chosen tests, false replies to selector | .024632 | .013520 |
| Chosen tests, direct vote | .014626 | .009141 |
| Chosen tests, learned selector | .014430 | .009041 |
| Chosen tests, equal blend | .015531 | .008940 |
| Chosen tests, better source in hindsight | .012477 | .007444 |
| Random tests, learned selector | .010212 | .007714 |
| Ordinary only, original | .010276 | .008935 |
| Ordinary only, revised | .008706 | .007279 |
| Ordinary only, equal blend | .008518 | .007095 |

The trained selector reduced error relative to blind by .002684 [.001339,.004249] at 16 and .000502 [.000185,.000881] at 32. It differed from the direct vote only 18 times out of 192. The advantage over that vote at 32 was .000100 [−.000270,.000415]. At 32 even selecting the better of the two sources in hindsight per twin, averaged across related changes, leaves higher mean error than the plain blend. That bound covers a single choice for both changes, with this exact downstream algorithm. It is not a bound on learning in general.

## Where the error entered

[Exploratory replay](judge_sever.cjs) after the locked test. Hold the source chosen by the two answers fixed. Switch off their influence on graph search or cold refitting separately. Means below use the same two related changes.

| Treatment of those two measurements | 16 budget | 32 budget |
|---|---:|---:|
| Use everywhere | .014430 | .009041 |
| Hide from search only | .014053 | .008746 |
| Hide from refit only | .010177 | .007888 |
| Hide from both | .010035 | .007772 |
| Give the chosen source two extra ordinary rows instead | .008687 | .007388 |

The last line is a counterfactual with two additional observations consumed by the selector. It cannot count as a deployable equal-budget arm. Hiding from the refit alone, preserving every chosen graph and all costs, lowered error by .004253 [.001667,.007431] at 16 and .001153 [.000152,.002440] at 32. Averaging over both orders of removal allocates .004135 of .004395 at 16 to fitting. This includes the change in sample size. It does not identify the particular fitted coefficient or likelihood term at fault. Median differences are much smaller than means.

The two probes target places where the models disagree. Neither candidate has to be correct there. The cold fit in retain.cjs applies a common residual scale to every point. A rare branch error therefore changes the global readout, amplitude and graph probabilities. The intervention identifies the harmful path. This explanation for why the path hurts remains a hypothesis. Test a likelihood that allows exceptional local errors using ordinary measurements, against the plain blend.

## Costs and reproduction

Same inherited history cost as [span](span.md), including 2,289 prior measurements per source device and earlier training. Fitting the two decision rules reused prior evaluation scores as practice and added 384 neutral measurements. Each active case scored 512 synthetic settings before buying two. Each blend fits two programs. All sources, counterfactuals and rejected arms retained. Total summed worker elapsed time in the new panel was 1,231.66 seconds excluding history generation, practice, pilot, checks and diagnostic replays. No speed or total compute advantage claimed.

From evidence, run the following in a fresh directory containing the published dependencies and input records. The raw files already contain the outputs, so use a copy for regeneration.

```sh
node judge_train.cjs $(printf 'spanbase_%s.jsonl ' $(seq 0 23)) > judge_practice.jsonl
node judge_train.cjs train > judge_weights.json
for i in $(seq 0 23); do node judge_panel.cjs querybase_$i.jsonl > judge_$i.jsonl; done
node judge_read.cjs > judge_results.json
node judge_check.cjs $(printf 'judge_%s.jsonl ' $(seq 0 23)) > judge_check.jsonl
python audit_judge.py > judge_audit.json
node judge_sever.cjs $(printf 'judge_%s.jsonl ' $(seq 0 23)) > judge_sever.jsonl
python judge_sever.py > judge_account.json
```

The [replay](judge_check.cjs) reconstructed 4,608 rosters and checked 384 deployments through the earlier sequential caller using shared model primitives. The [Python audit](audit_judge.py) recovered selector choices and 378 estimates and intervals. Each details array gives wins, losses, median gain and mean after omitting the largest three gains for the active agent against its named rival. The [diagnostic reader](judge_sever.py) gives mean, lower and upper 95% bounds, median, trimmed mean and wins. All results concern synthetic histories. No worker campaign was changed.
