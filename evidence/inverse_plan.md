# Transfer through inferred internal decisions

Before the fresh panel. Development cases 93504 and 93511 motivated this intervention and are excluded. Earlier carry results stand. Freeze the code here and use Node with no external model.

Can an investigator learn a reusable internal decision surface from indirect outcomes on several different compositions? Infer latent execution paths on four 32-row three-input problems. Pool their inequalities, fit an executable surface, revisit the assignments twice, then read a new four-input task. No practice graph or internal gate labels supplied. Inherited components were fitted from direct noisy examples. This is a human-designed inference procedure with a restricted language.

Use all 24 independent histories 94600 through 94623. Within history pair straight, bent and rippled worlds as in carry.cjs. The shape persists between practice and recipient. Prefixes 8, 12 and 32 passive observations, identical 96 future questions. Each arm exports 16 programs, serialized and freshly refitted. Also lock the eight-row export and refit its outputs only. No substitutions or exclusions.

Primary endpoint is mean squared error at 12, equally weighting the three worlds within each history. Report comparator minus live. Paired percentile intervals with 10,000 resamples of whole histories, NumPy default_rng(60317), 2.5% and 97.5%. Claim distinct practice helps on this panel only if each lower bound against carry live, repeat, swapped and empty exceeds zero AND each contrast stays positive in mean after omitting its own most favorable history. Repeat gives the identical first task four times. Swapped uses the other world's learned surface on matched inputs (straight gets bend, others straight). Empty uses the untrained uncertain quadratic prior. Compare learned Gaussian terms to simple (quadratic only), and three passes to first under the same two requirements separately. Exploratory component comparisons, no familywise inference.

Report absolute errors, harms, locked comparisons and results per shape, including any failure to learn a split. Count fits and elapsed times. The matched repeat uses the same number of fits. Other controls can be cheaper. No wall-time equivalence, adaptive purchase, human or recursive improvement claim.

Run from the repository root

```bash
for k in {0..5}
do
  node evidence/inverse_trial.cjs $(seq $((94600+4*k)) $((94603+4*k))) > evidence/inverse_$k.jsonl
done
```
