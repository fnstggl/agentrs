# Which reply actually helps predict other outcomes?

Follow-up to the acquisition failures isolated in history 2. Freeze the protected search, same practice and edit distribution. On 12 new histories with 48 recipients (origin 5217000) compare only the rule choosing the four additional measurements. All methods share the first eight observations and a common 48-offer pool. No evaluation queries inform actions. Each uses 143,200 candidate fits, 125 perturbations under each fine search, and a fresh readout on the resulting twelve rows. Separate process timings include proposal and action costs. A covariance calculation is additional work, so no exact FLOP equivalence claim.

The current arm maximizes predicted variance. The new arm calculates posterior covariance C between predictions for the offers. For candidate i score the sum of C_ij squared over all other still available offers j, divided by C_ii + .001. This is a Gaussian approximation to the reduction in uncertainty on other inputs. The prior is still imperfect. Compare a frozen initial ranking using the same calculation and a label-blind greedy linear D-optimal design. Expect a benefit only when disagreement identifies a broadly useful distinction.

Require positive lower bounds on reduction in pooled MSE vs all three controls and no meaningful harm (lower bound greater than -.01 vs variance) on changed tasks. Keep all 12 whole histories as units in paired 5,000-resample intervals, including any failed outcomes. Report related and changed, earlier nesting and other nesting separately. No claim for learned acquisition from this engineered score.

```sh
python evidence/remote.py {0..11} > remote_panel.jsonl
python evidence/remote.py read remote_panel.jsonl
```
