# Which questions actually matter?

Frozen before histories 95700–95747. The previous failed projected buyer is retired. Use the inverse learner directly. Train two banks of forty possible decision surfaces, one from each of two contexts with four distinct tasks each. Each recipient can be in either context. Hide context identity. Match wiring, readout, measurements and noise. The host conditions the shared eight-row prefix on exact agreement. Leave the 24 offers and 96 grading questions independent of that filter. No requirement that the mechanisms actually disagree on the observed pool. Both recipients stay in the test regardless.

Buy eight labels, one at a time. Before each answer, score offers by the average over hypothesis pairs of bounded forecast disagreement across remaining offers times squared separation at this offer divided by squared separation plus .01. This is a fixed heuristic applied to evolving fitted beliefs. Compare variance, random order and the same rule applied to frozen initial beliefs (batch). Cross only the buyer's replies with the other twin's, then learn from the true answers at those IDs (cross). At 16 freeze the ensemble of 16 programs, serialize and refit affine outputs from scratch at both 16 and the common 32. Also compare the eight-row ensemble refitted at 16, and a full restart using all 32. Always include all attempted recipient programs. The blank quadratic prior gets the same purchases and candidate count but can skip practice.

Separate claims. Use comparator MSE minus info MSE. Average twins first, bootstrap 48 histories 10000 times, NumPy default_rng(70813), percentile 95% intervals. Require positive lower bounds AND positive means omitting each contrast's best history.

* Adaptive acquisition credit requires beating all four buyers (variance, random, batch, cross) on both 16 and common 32. No credit for more activity alone.
* Evidence-driven revision requires beating the locked initial programs at 16 and beating same-ID wrong replies for program choice (wrong) at common 32. Also swap entire programs between twins (crossed). Require this last comparison to pass too. Separate memory credit requires beating blank at both endpoints on the same IDs.
* Report absolute results, disagreements, costs and harms irrespective of success. No test here establishes generality across mechanisms, autonomous research or recursion. Development pilot on 93504 only.

```bash
for k in {0..11}
do
  node evidence/transfer_twins.cjs $(seq $((95700+4*k)) $((95703+4*k))) > evidence/transfer_twins_$k.jsonl
done
```
