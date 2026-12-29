# Does practicing different compositions help at equal observation count?

Pilot 94612 only. Lock before 97900 through 97947. Use all 48 histories, paired straight, bend and ripple worlds, deeper recipient, labels 8, 12 and 32. Use the refined one-pass method from uncertain_trial.cjs everywhere. First is a single block of 32. Repeated copies it four times. Same uses four independently observed blocks of 32 of that task. Pooled fits all 128 of those observations as one block. Scale varies affine readout between blocks. Different also varies the sampled wiring. Same, pooled, scale and different use identical input and noise draws. Their practice fit counts are recorded. Pooled has fewer separate fits. Compare errors on identical new recipients using identical inference budgets and fresh refits.

Primary outcome is mean squared error at 12 observations, averaged across the three worlds within each independent history. For a diversity gain require paired 95% lower bounds above zero for same, pooled AND scale minus different, each positive in mean after removing its most favorable history. Report same and pooled against first and repeated separately under the same rule to identify measurement gains. Bootstrap 10,000 histories using NumPy default_rng(31207) reset per contrast. Preserve failures, show other prefixes descriptively. No cost savings claim.

```bash
for k in {0..2}
do
  node evidence/diversity.cjs $(seq $((97900+16*k)) $((97915+16*k))) > evidence/diversity_$k.jsonl
done
```
