"""crucible6.formal - the isolated formal reasoning system (contract v4 section 5; rulings N7-N11; workstream H).

* `kernel`   - the trusted Metamath-subset proof checker (<= 500 lines): Foundation, Theorem, Budget, Verdict,
               verify / verify_text / reverify. Pure, deterministic, no I/O.
* `registry` - append-only, ordered, hash-chained theorem registry (only kernel-ACCEPTed theorems enter).
* `f0`       - F0, the declared minimal logic (implicational calculus + equality), and the hand-written corpus.
* `gen`      - generated foundations FG (equational / Horn theories valid in a drawn finite model; scope label
               "generated-theory mathematics").
* `logic`, `provers` - evaluator-side parsing, unification, derivations; the trivial prover (bounded saturation)
               and the reference prover (seeded forward derivation). Untrusted: every proof is kernel-checked.
* `mutate`, `mmdiff` - E8 T2 mutation operators and differential testing against mmverify.py / metamath-knife.
* `env`      - FormalEnv, the learner-facing environment API (for workstream EL).
The kernel and registries run only in simulator / evaluator processes (T8); learners reach them only through the
submission channel.
"""
