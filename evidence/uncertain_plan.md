# Do soft assignments repair an inherited component?

After inspection of 94612 and 94604, lock this follow-up before any history 96800 through 96895. Use all 96 fresh independent histories, with the three matched worlds and prefixes of inverse_plan.md. Keep one inference pass for all arms because the extra two passes did not have clear supporting evidence. Fit the same model with and without six rounds of soft assignment on the same 128 direct observations per component. The spatial split stays fixed. Repeat uses refined components with four repetitions of the first practice task. Blank uses refined components and the empty quadratic prior. Retain all failures. No peeking at latent assignments for prediction. Wrong counts use simulation truth only after scoring.

Primary contrast at 12 labels is original minus refined MSE, averaging worlds within each history. Separately test distinct practice against repeat and blank. Require paired percentile 95% lower bounds above zero and positive mean after dropping the best history for each claimed advantage. Bootstrap 10,000 whole histories with NumPy default_rng(97761). Report harms and descriptive breakdown by whether the original split assigned any direct observation incorrectly. No credit to the soft fit solely for solving the cases used to design it. No claim of wall clock savings.

```bash
for k in {0..3}
do
  node evidence/uncertain_trial.cjs $(seq $((96800+24*k)) $((96823+24*k))) > evidence/uncertain_$k.jsonl
done
```
