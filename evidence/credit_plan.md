# Can experience teach how much to trust a revision?

Lock before acquisition on origin 25790000, histories 0 through 19, four recipients each. Use [the same five-input generator](motif_trial.py) and [typed operation training](allocate_banks.py) as the allocation study. Only the operation banks have been built on these seeds before the lock. Use every history. No access to hidden labels for decisions.

## Hypothesis

Some structures that explain observations well have unstable readouts. Learn to update probabilities by predicting future outcomes on narrower problems. This should beat both the existing exponential likelihood and a fixed longer-tailed one. Alternatively the fixed tail does all the work, or the new evidence rule overfits the shorter tasks.

Use the frozen 15 coefficients fitted on the 128 earlier four-input practice problems from the allocation panel. Each has nested 8, 10 and 12 row contexts, 18 offer inputs and 18 future examples for the training objective. The initial rule uses minus twice the log of one plus the excess regularized loss divided by the original temperature. Fit the log scores directly on the subsequent squared error of the probability-weighted prediction. No five-input grades in that training. The proposal screen remains fixed. The new scores change the exported programs, carry decision and subsequent purchases.

## Test

Use late refresh throughout. All arms get the same eight initial rows, one history-specific motif prior from eight new four-input problems, four paid replies, 284192 candidate fits and an eight-program export. Each uses fresh readouts on observed rows only, then 96 new grade rows. Compare learned with original and the untrained longer-tailed rule. Run the learned updater also on the original purchases in order to isolate the change in inference. Score the initial programs after refitting heads on the final rows. No iterative tuning on test outcomes.

Primary endpoint is mean held-out MSE over 8 through 12 observations, averaged within each independent history. Require paired 95% bootstrap lower bounds above zero for learned gains over BOTH original and fixed tail, positive means dropping the most favorable history per contrast and positive mean gains at 12 over both. Resample 20 whole histories 10000 times at seed 6571. Positive means competitor loss minus learned loss. Do not count twins as independent. Require a positive paired lower bound against fixed purchases for evidence of better acquisition. Separately report later improvement, regressions greater than .1 from nine to twelve, and error by recipient type. No claim of cost superiority based on matching fit counts. Include prior, rejected candidates and diagnostic work.

If both comparisons pass, test with changed operations or different task distributions before extrapolating. If only the fixed tail helps, preserve it as an ordinary alternative. Otherwise locate the failure by comparing same-purchase revisions, frozen refits and where the distribution changes. Do not escalate to recursive claims.

Run with the environment in README and an empty operation_cache. Recreate the original allocation banks to refit the rule separately if desired. The stored coefficients suffice for the test.

```sh
python evidence/credit_train.py  # optional, uses allocation banks
python evidence/test_credit.py
python evidence/credit_trial.py banks {0..19}
python evidence/credit_trial.py test {0..19} > /tmp/credit.jsonl
```
