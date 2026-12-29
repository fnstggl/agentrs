# Can the upstream learner improve its first experiment?

This is a separate test motivated by the first-purchase failures in [the evidence study](credit.md). Freeze the inference update, graph search and export. The only change in the primary comparison is which single question to ask. An earlier [buyer](inquiry.md) failed to outperform an inexpensive leverage × disagreement score. Here the training signal is the realized loss under the newly learned evidence update and eight-program deployment, with no refresh before the ninth example.

## Lock

Use the 16 histories at 21463000 for training. Record the actual initial search, features and complete set of first-purchase counterfactuals on all 64 longer tasks. Hold out entire histories for internal cross-validation. Use every history to train the final policy. Train an equal-capacity control on outcomes independently permuted within each candidate set. No recipient grades or IDs enter the buyer. Report both controls even if training fails.

Use the 20 histories at 25790000 for testing. Generate four fresh tasks per history from independent recipient streams 31419000+i, keeping each operation bank, previous eight-task experience and motif mappings fixed. The histories have been studied before, so this tests fresh recipients conditional on familiar histories. No final evaluation recipients drawn before the lock. No test-dependent threshold selection. Compare actions from the same 8-label state. Use 48 offers and exactly one purchase. Execute the learned choice through research_episode, fresh refits and grading on all 80 recipients before computing the evaluator's 48 alternate outcomes per task. Check the product control via full deployment on one recipient per history, slot i modulo 4, and match the actual learned choice in all 80 tables within 1e-5. Use all outcomes to compute exact uniform-random expectation without a noisy sample. Do not count those grading-only purchases as free.

Primary metric is paired gain in absolute nine-label MSE, comparison minus learned, averaged within each history. Require positive paired 95% lower bounds and positive mean after dropping the single most favorable history against product, variance alone, random and the shuffled training control. Use 10000 paired history resamples with seed 6571. Report number of changed actions, harm compared with stopping at eight, and hindsight headroom. Report resource costs separately. A one-step gain cannot show reduced cost across a long horizon. If the result fails, compare the transferable value of the ranking to the available headroom before considering more training.

## Reproduce

Use the CPU environment and both previous bank origins from [the earlier study](credit.md). Use the stored coefficients for the live test. The earlier grades enter only offline training. No contact with external solvers.

```sh
python evidence/action_train.py {0..15} > /tmp/action-practice.jsonl
python evidence/action_train.py fit /tmp/action-practice.jsonl
python evidence/test_action_credit.py
python evidence/action_trial.py {0..19} > /tmp/action-recipients.jsonl
```
