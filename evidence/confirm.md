# Delaying a structural decision until it makes a prediction

[Prospective protocol](confirm_plan.md) · [Algorithm](confirm_panel.cjs) · [Raw-score reader](confirm_read.py) · [Results](confirm_results.json) · [Implementation checks](confirm_check.cjs) · [Failure analysis](confirm_attr.json)

## What the learner does

There are three worlds per history. They look identical on the first eight observations. In the next eight one sensor might be read at the wrong time and an internal response changes. The worlds share the input settings and noise. Every strategy sees the same data. The hidden graph is only used for grading. The first eight readings in this experiment deliberately give no evidence for choosing which delay is right.

At 16 the learner exports the [cautious and aggressive graphs](switch.md) and the internal correction candidates for each one. It fits them independently to the observations so far. Both predict the next eight measurements before those answers are passed to the decision rule. Each answer contributes a bounded vote

    tanh( ((y − prediction_A)² − (y − prediction_B)²)
          / (.003 + (prediction_A − prediction_B)²) ).

A positive sum selects B, the aggressive candidate. This limits how strongly one reading can swing the whole decision. The score and its scale are engineered. At 24 and 32, [fresh fits](exceptions.cjs) of the selected graph predict 96 new questions. The fitted weights are not passed from the investigation to the fresh fit. The graph, learned source functions, edit roster and prior are passed. The proposal mechanism generates local rewrites. It has no way to add a third graph after observation 16.

The replay control chooses by fitted residuals on observations 9–16. Crossed answers come from a twin requiring a different delay, only for choosing between the two frozen proposals. Both controls still fit predictions using the true later observations. Therefore the comparison tests evidence use for selecting structure. Restoring the real answers must recover identical predictions.


## Locked result

**Do not promote the bounded vote.** Across 96 independent simulated histories and their 288 linked recipients it beat aggressive selection and replay, but failed all four joint criteria. Ordinary squared residuals did slightly better in this sample. Each loss below averages over recipients within a history first. Intervals are 10,000 paired resamples of histories stratified by clock. A positive difference favors the bounded vote.

| Choice | Exact wiring | MSE at 24 | MSE at 32 | Difference at 32 [95% interval] |
|---|---:|---:|---:|---:|
| Always cautious | 230 | .019190 | .018252 | .003554 [−.000402, .006751] |
| Always highest score | 240 | .019359 | .018235 | .003537 [.001737, .005553] |
| Average predictions | — | .015894 | .015182 | .000484 [−.002304, .002322] |
| Ordinary squared residuals | 260 | .014026 | .013475 | −.001223 [−.004376, .000640] |
| Bounded vote | 259 | .015746 | .014698 | 0 |
| Same vote on replay | 253 | .016737 | .015699 | .001001 [.000188, .001911] |
| Same vote on crossed answers | 239 | .016440 | .015983 | .001285 [−.002393, .003967] |

The true responses beat replay at both fits. They did not reliably beat the crossed responses. The margin on unchanged sensors failed. At 32, mean error rose from .007573 for caution to .012447 for voting in those 96 cases. The confidence interval allows harm well above .005. The number of right decisions hides expensive mistakes.

## Where the loss comes from

Of the 288 recipients, 221 had identical candidates. In 26 cases both options missed the correct wiring. These cases account for 49.6% of final squared error, rising to 64.4% for shifted sensors alone. With a correct candidate available the vote chose wrongly three times, accounting for another 12.7% of total error. These are descriptive shares. They do not measure what fixing a graph would save.

Even choosing between the same two programs with the benefit of the final test errors would only get to .012773, a 13.1% reduction. That is an unavailable diagnostic bound on this specific choice. To do substantially better we need to revisit which graphs enter the competition or change the models themselves.

## Interrupted run

The published scores all use Node 24.24.0 and the frozen code. After the local session disconnected, a recovery pass in another V8 runtime processed histories 7164–7195, using a tolerance of 1e−15 solely for the historical-reading equality check. When the original environment returned, 90 Node histories survived. The remaining six were completed with the original strict check. The [recovery rows](recover_16.jsonl) through [block 23](recover_23.jsonl) are a sensitivity check and are excluded from the study. Among the overlapping 96 recipients the two runtimes produced 33 vote losses differing by more than 1e−7, three different vote indices and one different chosen wiring. Mean final loss on that subset was .014697 for Node and .014281 on recovery. The precise source of divergence is unresolved. This pipeline is sensitive to runtime choice. Timing in the rows excludes recovery, generation and audits.

## Reproduction

Use a disposable copy of evidence with the published source histories, Node and NumPy. The exploratory replay also needs the archived switch results. All numbered input blocks contain four source histories. The switchbase inputs start at 6100 and the confirmbase inputs start at 7100. They were produced by challenge_history.cjs with the four consecutive IDs for each block.

```sh
for i in $(seq 0 23); do
  node defer_panel.cjs switchbase_$i.jsonl > defer_$i.jsonl
  node confirm_panel.cjs confirmbase_$i.jsonl > confirm_$i.jsonl
done
python defer_read.py > defer_results.json
python confirm_read.py > confirm_results.json
node confirm_check.cjs $(printf 'confirm_%s.jsonl ' $(seq 0 23)) > confirm_check.jsonl
python confirm_attr.py > confirm_attr.json
```

The Python reader recalculates 1,728 decisions for the real, crossed and replayed conditions. The separate Node checker checks every reply sequence and graph identity and repeats 432 held-out scores on eight histories via the earlier sequential purchase path. It shares the likelihood primitives. The [direct regression audit](adapt.md) tests those primitives separately.

All 96 histories are new relative to development, but the geometry and response families are familiar. Each twin inherits earlier source work, including 2,289 measurements and previously learned priors. Keeping multiple programs and checking every candidate adds computation. Do not infer cheaper total learning, general architecture invention, human performance or improved descendant researchers from these data.

