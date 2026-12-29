# Does a learned distribution over boundaries improve adaptive research?

Lock before histories 103000 through 103063. Source memory trained on histories 102300 through 102363 (alternating straight and arc). Pilots 100200 through 100215 are excluded. Test 32 fresh arc and 32 wave histories, two temporal recipients each. Wave was absent from memory training and was seen in development. All cases count.

The same query interface, with 96 initial observations plus 32 further measurements per split component. As in sections, if no split is detected the method uses all 128 uniform examples. The other component always has 128 uniform rows. Uniform and sections are the earlier baselines. Plain fits six local coefficients with a fixed Gaussian prior. Trained uses an empirical second moment from prior measurement histories including their residual uncertainty. No label identifying the boundary type reaches these algorithms. At each chosen input the actual response supplies a noisy indication of which side was used. Update the mean and covariance of the boundary, spend the next measurement where a noisy vote can reduce uncertainty, and refit the pieces. All hypotheses can use the resulting operation inside temporal programs.

Primary outcome is the same deployment as lag_plan.md with the fixed disagreement buyer, eight settled rows plus four purchased transients, then the same program refitted on 32. For each contrast average twins within history then bootstrap 10,000 whole histories, stratified by arc and wave, NumPy default_rng(9301), percentile intervals. Retain direct error, lag recovery, harms and fixed-IDs controls (same transient purchases as uniform). Credit for nonlinear revision requires plain beating uniform AND sections at BOTH refits and also uniform on fixed IDs, each with positive 95% lower bounds, positive means after dropping the best history and positive means per shape. Separately require trained beating plain under own and fixed IDs at both refits under the same rule for prior-learning credit. Otherwise keep the simpler method and report failures even when the direct error looks good. No autonomous improvement or computational savings claim.

```bash
node evidence/moment_train.cjs train > evidence/moment_memory.json
for k in {0..7}
do
  node evidence/moment_trial.cjs $(seq $((103000+8*k)) $((103007+8*k))) > evidence/moment_trial_$k.jsonl
done
```
