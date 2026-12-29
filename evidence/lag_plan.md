# Can paid interventions recover a missing temporal dependency?

Locked after pilots 94612 and 94604 and training on 99100–99163. Use all 64 new histories 100200–100263, two recipients each. They share components, computation, noise, offers and the first eight constant-in-time observations. Which time step supplies each variable differs. These are short independent windows, not continuous control. Train the buyers on two time steps, test on three with fresh component histories. No grading labels, hidden wiring or time indices as learner inputs beyond the public order of observations.

Buy four of 24 transient measurements, one at a time. The same component estimator fits two earlier operations from 128 observations each. Enumerate 576 possible compositions with 81 temporal bindings. Each step computes a regularized readout and weights explanations by penalized residual. Estimate disagreement with 64 samples, and commit to one program from 16 representatives by proximity to the mean prediction on unlabeled offers. Serialize and refit its affine readout at 12 and then on the common 32 without changing the selected program. Score 96 independent questions. The restart selects anew on all 32 and is a separate benchmark.

Training uses the observed outcome of six candidate interventions at each of four states per practice history. Fit pairwise ridge regression on bounded log error ratios. The blind buyer has identical training comparisons but uses its frozen initial forecasts, including when trained. Both readers still learn from actual replies. The crossed buyer follows the other twin's choices with true replies. The wrong-reader intervention keeps the live IDs and gives twin replies only to selection, followed by true refits. Swap changes just the four delays on the live program to the ones chosen with wrong replies. Require exact restoration of the live trace and export with forced IDs. Include all failures.

Two decisions, paired percentile 95% bounds over 10,000 resamples of 64 histories, reset NumPy default_rng(63172) for each contrast. Average twins before resampling. For each required comparison, comparator minus live mean squared error must have positive lower bound and positive mean after omitting the most favorable history at BOTH refits.

* Effective structural revision requires gains over the eight-row frozen program, wrong reader, swapped delays, zeroed delays and a separately refitted memoryless search on live IDs. Report exact lag recovery. This can support selection within a supplied language only.
* Learned investigation requires gains over variance, bounded disagreement (info), soft response separation (similar), random order, fixed initial disagreement (batch), trained blind and crossed buyer. Otherwise prefer simple buyers and report where the learned rule fails. Same candidate count for temporal searches. Report committee as a diagnostic. No generality, human efficiency or recursive credit.

Reproduce in a separate checkout with Node 24, from repository root.

```bash
for k in {0..7}
do
  node evidence/lag_practice.cjs $(seq $((99100+8*k)) $((99107+8*k))) > evidence/lag_practice_$k.jsonl
done
node evidence/lag_train.cjs > evidence/lag_weights.json
for k in {0..7}
do
  node evidence/lag_trial.cjs $(seq $((100200+8*k)) $((100207+8*k))) > evidence/lag_trial_$k.jsonl
done
```
