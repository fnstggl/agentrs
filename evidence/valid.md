# A correct rejection can have almost no value

[Design frozen before new grades](https://github.com/fnstggl/agentrs/blob/31e7c38a98446c3b52291e097a771677fcce9a16/evidence/valid_plan.md) · [Planner and rejection rule](valid_strategy.cjs) · [Results](valid_results.json) · [Independent calculation](valid_verify.cjs) · [Failure analysis](valid_breakdown.json)

**Drop the dedicated fourth measurement and its rejection rule.** It frequently identified a violation of both learned programs. Those were the cases in which the ordinary reader had already downweighted its memory. The remaining cost of bad transfer was concentrated in devices that passed the check.

## What replicated

Fresh simulated devices, 64 histories per panel. One history supplies two recurring recipients and one unrelated recipient. All three start with identical eight steady observations. The previous [two-measurement planner](bound.md) then selects two perturbations. At the third measurement the experimenter can choose one of six unused switch addresses. The learner selects one where the two programs it inferred from earlier devices predict opposite relationships to an earlier reading. All arms take the same continuous action. The estimate below is mean squared error on 96 new questions after fitting one circuit from scratch. Common refits discard all chosen measurements and use the initial eight plus 16 disjoint rows.

| Recurring devices | A at 11 | B at 11 | A common | B common |
|---|---:|---:|---:|---:|
| Distinguishing address | .05347 | .04138 | .04887 | .03748 |
| Assigned address | .06580 | .04643 | .05407 | .04087 |
| Same relationship | .07502 | .06081 | .06027 | .05126 |

The 24% and 31% reductions in the exploratory study fell to 18.7% and 10.9% against the assigned address. The gain at 11 was .01232 [.00317, .02219] and .00505 [−.00011, .01000]. Both common-fit intervals against assigned included zero. Both panels passed against the same-relationship control at both fits. **The original superiority criterion failed.** On unrelated devices the distinguishing address scored .11070 and .10114 vs .10604 and .10046 for assigned.

## What the fourth measurement tests

Each program f contributes θ u f(x) inside a graph. The setting u is under the learner's control. At a different address z it seeks a sign s for which both remembered programs satisfy f(z) = s f(x). If both agree on s, multiply u by s and repeat the other sensor settings. Under either program the internal perturbation is unchanged. This holds even when the wiring is unknown. A difference exceeding three standard deviations of the measurement difference rejects the shared prediction. Instrument noise is supplied. If the address is unavailable, rejection is disabled.

A rejection leaves the wiring and effect location intact and averages over independent signs at future inputs. Without rejection, the ordinary fit already assigns a soft probability to the sign being unrelated. The decision is evaluated on the same replies with and without the extra veto.

| At 12 observations | A recurring | B recurring | A unrelated | B unrelated |
|---|---:|---:|---:|---:|
| Test and reject | .05324 | .04060 | .10821 | .09723 |
| Identical measurements, no veto | .05324 | .04060 | .10888 | .09749 |
| Decision borrowed from another recipient | .06167 | .04867 | .10744 | .09749 |
| Always discard the sign relationship | .09323 | .08145 | .08675 | .08327 |
| Spend the fourth measurement on predictive search | .04578 | .03254 | .10253 | .10061 |
| Earlier four-measurement buyer | .05584 | .03396 | .10563 | .09829 |

The gain over the same evidence without a veto on unrelated devices was .00067 [−.00003, .00204] and .00025 [−.00003, .00077]. Predictive search beat the test on recurring devices by .00746 [.00133, .01364] and .00806 [.00283, .01388]. Search did not beat the earlier buyer reliably. Treat it as a useful control.

## What went wrong

The decision rejected 56 of 128 unrelated recipients and 8 of 256 recurring recipients. The [batch verifier](valid_check.jsonl) found a real violation of the simulator sign relationship in all 64 rejections. A recurring device can still violate a relation inferred from imperfect practice. Of the 72 unrelated recipients that passed or lacked a test, 63 satisfied the predicted relationship on that particular pair.

| Unrelated recipients | Number | Mean ordinary probability of using the rule | Error saved by removing it |
|---|---:|---:|---:|
| A rejected | 30 | .053 | .00144 |
| A retained | 34 | .676 | .04040 |
| B rejected | 26 | .060 | .00062 |
| B retained | 38 | .571 | .02351 |

These are descriptive groups formed after observation. The gain column switches the predictor on identical evidence within each device. The learner has no label indicating whether the recipient is related. Always suppressing memory would cost about .04 on the recurring recipients.

The verifier replayed the four recorded actions on every device, checked the predicted identity, rebuilt the graph selection using batch scores, and independently integrated the sign-marginalized fit. Maximum discrepancy across the compared losses was below 1.5 × 10⁻¹⁵. This is a second calculation in the same project.

## Reopening an earlier structural commitment

[Exploratory follow-up](valid_revision.cjs) · [Paired estimates](valid_revision_results.json)

On the same recipients I disabled the veto, replayed all four purchases exactly, then offered four more distinct settings. At 16 observations the learner could reopen the entire graph, including the wiring, location and switch program. Every arm fitted weights from scratch on identical real observations. In the crossed arm only graph choice received the four answers of an opposite timing twin. In the replay arm graph choice saw the first four answers twice. Two setup errors (unexposed fits and an unrelated-world slot mismatch) were fixed before the completed sweep. The code checks each original instrument answer and decision and checks restoration after the swap.

| At 16 | A recurring | B recurring | A unrelated | B unrelated |
|---|---:|---:|---:|---:|
| Keep graph chosen at 12 | .05462 | .03970 | .09636 | .09183 |
| Reopen with replay | .05500 | .03907 | .09642 | .09198 |
| Reopen with crossed replies | .11744 | .08352 | .14928 | .11942 |
| Swap rule only where both sites are active | .05422 | .03792 | .09633 | .08984 |
| Reopen with true replies | .04412 | .02951 | .09262 | .08371 |
| Batch restart at 16 | .04412 | .02951 | .09262 | .08371 |
| Average across all graphs | .03659 | .02828 | .08717 | .08196 |

Reopening changed 152 of 384 graphs including rule changes. On recurring devices the 16-row gain over locked was .01050 [.00524, .01649] and .01019 [.00292, .01904]. After refitting without any purchased rows it was .00897 [.00444, .01388] and .00800 [.00187, .01508]. On unrelated devices the common-fit gain in B remained uncertain. At 32, reselecting with all the evidence lowered recurring loss further from .04052 to .02623 and .02808 to .02246. A batch restart agreed with the sequential 16-row losses on all 384 devices within 1e-9. The learner has learned to use evidence within a supplied language. No evidence here establishes a sequential advantage over full inference. Both intervals for the claimed saving of 16 examples versus a locked graph at 32 include zero. Stop using this device family as the main test.

## Work and reproduction

Previous experience includes 1,536 sign measurements per history and a separate estimate of the base circuit. The comparison arms reuse that experience. The Node 24 validation sweep took 70.3 seconds elapsed and 412.4 user CPU seconds over six concurrent processes, including comparator evaluations. These numbers exclude source generation, verification and the post hoc extension. Prefixes are shared or replayed between arms. No all-in speedup is established.

Run in the evidence directory. The eight validation blocks contain 16 histories apiece in source order. Main scores are first and common fits. The four revision blocks have 32 histories each. Revision arrays are first fit at 16, common fit on the eight calibration rows and 16 disjoint later rows, then fit at 32. RMS errors are not used. The source estimates can be regenerated by running challenge_history.cjs on the listed IDs, then value_source.cjs on the outputs.

```bash
node valid_read.cjs
node valid_verify.cjs valid_data_{0..7}.jsonl
node valid_breakdown.cjs
node valid_revision_read.cjs
node valid_panel.cjs valid_sources.jsonl > reproduced.jsonl
node valid_revision.cjs reproduced.jsonl > revised.jsonl
```

The same families of generated circuits, supplied operators, sign grammar and experiment designs underlie both panels. These are tests of few-observation learning after extensive related experience. No matched humans or descendants were evaluated here.
