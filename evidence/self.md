# A better training score produced a worse investigator

[Protocol, rule and pupils frozen before testing](https://github.com/fnstggl/agentrs/blob/5a538a1561184d99a14369681b56aa75db4b1d5b/evidence/self_plan.md) · [Primary comparisons](self_results.json) · [Causal follow-up](self_audit.json) · [Update rule](self_rule.cjs) · [Live experiment](self_panel.cjs)

**Reject the recursive improvement claim. Retire this update family on this task.** The procedure learned to use experimental outcomes, and it changed how its successors taught fresh pupils. At equal practice those changes did not make the pupils better. A simpler experiment designer was substantially better on the shifted panel. Retain it as a control.

## What actually recurred

A pupil learns to choose a measurement after inspecting the current distribution of candidate computations. It has 19 features, including how much the candidates disagree on the wiring and how much their disagreement matters to future predictions. For each of four training histories, take a direction in feature space by summing features times the centered utility of each action. Utility is negative log of .004 plus fresh-fit error. Each action is graded by measuring its outcome, choosing an executable graph, refitting that graph and testing it on separate questions.

The editor combines eight vector estimates of the update, including the average direction, coordinate medians and projections onto directions of disagreement. For four directions G write the update as

    U(theta, G) = normalize(sum_j theta[j] * basis_j(G))

The basis is supplied by the programmer. Its weights are learned. For each training block, use U to produce a pupil from four histories. On four different histories compute its expected centered utility under softmax choice among 12 recorded actions. Differentiate that objective through U. Four such blocks give four proposed changes to the eight editor weights. Apply **the same U**, with the parent editor frozen, to combine these changes and train the child. The update can operate on either 19 or eight coordinates. The parent changes in each generation only in the recursive arm. One teacher and one student, identical random blocks, steps and retained memory in both continuing arms.

The maximum discrepancy against a numerical derivative was below 1.6e-12. Generation one matched exactly for recursive and founder-taught training. The [three lineages](self_editors.json) then diverged. Each frozen editor trained 12 new pupils from separate four-history packs. The exam uses a fresh investigation state per recipient, with no access to teacher gradients or answers.

## Locked result

Each panel has 48 fresh histories with two recipients each. Panel B changes the timing direction and effect strengths. Both panels use the same 12 pupil packs. Average over three seeds within each pack, with 10,000 paired resamples of the packs. Do not count 288 seed-recipient pairs as independent. The first eight observations are common. At 12, four additional measurements have been chosen. At 32, the 12-observation graph is refitted from scratch with 20 further observations. Lower held-out MSE is better.

| Procedure | A at 12 | A at 32 | B at 12 | B at 32 |
|---|---:|---:|---:|---:|
| Frozen founder | .05209 | .04482 | .06657 | .05906 |
| Generation 1 | .04927 | .04163 | .06441 | .05502 |
| Generation 2 | .05036 | .04206 | .06897 | .06122 |
| Generation 3 | .05343 | .04531 | .07170 | .06098 |
| Equal practice, founder teaches all three | .05295 | .04436 | .06722 | .05687 |
| Equal practice, normalized mean teaches | .05336 | .04507 | .07465 | .06265 |
| Generation 3, pupil grades rotated | .11776 | .10407 | .12453 | .11005 |
| Fixed 96-history buyer | .04880 | .04081 | .06059 | .05166 |
| Wiring first, then predictive impact | .04954 | .04391 | .05519 | .04754 |
| Predictive variance | .04844 | .04520 | .05795 | .05384 |
| Trained blind | .06635 | .06149 | .07060 | .06176 |
| Passive | .06356 | .05710 | .07853 | .07251 |

Third-generation improvement over equal practice with the founder at 12 was −.00048 [−.00173, .00078] and −.00448 [−.01266, .00011]. The differences at 32 were −.00095 [−.00209, .00024] and −.00411 [−.01380, .00115]. Neither establishes reliable harm or benefit relative to equal practice. Against generation one, all three seeds were worse at 12 in both panels. Shifting the grades by one candidate within each pupil decision hurt substantially, showing that meaningful teaching information survived the process. That is a different result from recursive improvement.

## Where the mechanism failed

There are two different objectives in the code. The [editor](self_rule.cjs) gets credit for one-step log utility averaged over an action distribution on stored trajectories. At [deployment](learn_action.cjs) the pupil takes a maximum over a local search of 120 settings and changes the state for the next experiment. We want low terminal mean squared error. The training score can improve by making ordinary actions better on existing trajectories while leaving costly mistakes on new trajectories.

On each pupil's eleven other practice packs, the mean teaching objective rose from .05228 in generation one to .05564 in generation three. It rose for all three seeds. Live errors went the opposite way. This identifies a mismatch. It does not isolate which part of that mismatch caused the failure.

Against founder-taught pupils, generation three changed 150/288 and 167/288 measurement paths, but only 33 and 47 final graphs. In a follow-up, discarding all four chosen training rows and refitting each exported graph on the same eight calibration and 20 later rows still left generation three behind on average. One pack accounts for most of this difference in B. In the largest B regression, history 22102, related recipient and seed 552023, both had .08908 error after two measurements. Generation three later chose the wrong wiring. On the identical 28-row fit its error was .29304 against .00886.

### Change just part of the investigation

The [post hoc intervention](self_probe.cjs) reproduces the original losses exactly, then swaps the policy used at one end of the sequence. Each changed policy gets its own real observations. The simple first measurement scores how well a setting separates candidate wirings. The simple continuation scores pairs of hypotheses by how clearly the measurement separates them times their squared disagreement on other settings. This is an authored rule.

| Policy | A at 10 | A at 12 | A common 28 | B at 10 | B at 12 | B common 28 |
|---|---:|---:|---:|---:|---:|---:|
| Generation 3 | .12432 | .05343 | .04583 | .11086 | .07170 | .06109 |
| Replace only first decision | .07348 | .05529 | .04657 | .08608 | .06369 | .05614 |
| Replace only later decisions | .11736 | .04571 | .04071 | .12287 | .05475 | .04920 |

Replacing the first decision helped at 10 in both panels. That early lead did not reliably persist at 12. Replacing decisions two through four lowered 12-row MSE by .00772 [.00144, .01690] and .01695 [.00303, .03880]. Exact tree and site recovery rose from 68.1% to 80.6% and 71.2% to 85.1%. On the common fit, uncertainty still includes zero for A. The intervention was selected after seeing the failures. These are diagnostic results on the original test panels.

A future objective should give the teacher credit for the downstream effect of its student's sequence of decisions on the final independent fit. Keep the simple continuation available as a challenger. These results give no reason to spend more generations optimizing the same one-step score.

## What was paid for

Meta-training reused 18,432 archived practice grades. The twelve disjoint pupil packs involved 9,216 more. These counts include rejected proposals. In the main test 192 recipients × 28 arms × 4 purchases gave 21,504 responses and 79,626,240 candidate-particle evaluations for 27 active arms (192 × 27 × 4 × 120 × 32). All arms also received the eight calibration and 20 later observations. The diagnostic adds 192 × 16 × 4 purchases including reruns. The 96 source estimates and earlier switch and operation practice have separate costs. Recorded elapsed milliseconds across concurrent jobs are not an isolated speed estimate. No all-in compute win, independent domain generalization, human comparison or open-ended architecture invention has been established.

## Reproduction

Use Node 24 and Bash from a disposable copy of this directory. Reconstructing all live policies from the frozen weights does not require retraining.

```bash
node self_restore.cjs > self_weights.json
node self_read.cjs
node self_panel.cjs self_sources.jsonl > regenerated.jsonl
node self_probe.cjs self_sources.jsonl > diagnostic.jsonl
```

The archived primary records are six sequential 16-history blocks self_data_0.jsonl through self_data_5.jsonl. The first five entries per record are loss at 10, 12 and 32, path ID and graph ID within that recipient. Selected histories include raw traces. Timing varies. The two diagnostic files self_a.jsonl and self_b.jsonl add common-28 error, wiring match, joint wiring/site match and whether the first intervention suppressed the extra input.

To regenerate practice and verify all trained weights, use the [earlier practice reconstruction](learn.md) for learn_practice_0 through learn_practice_23, then run

```bash
split -d -a 2 -l 4 self_pupils.jsonl pupil_
for i in {0..11}; do node self_practice.cjs "$(printf 'pupil_%02d' "$i")" > "self_practice_$i.jsonl"; done
node self_fit.cjs > regenerated_weights.json
node self_restore.cjs regenerated_weights.json > self_weights.json
node self_audit.cjs
```

The archived learner estimates can also be rebuilt with challenge_history.cjs on the specified IDs and value_source.cjs on its output. The evaluator code constructs targets separately.
