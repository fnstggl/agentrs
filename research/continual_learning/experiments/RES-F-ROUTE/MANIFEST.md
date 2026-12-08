# RES-F-ROUTE (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `111e07804a6419efc59c3ecdb939bd38a3b3cf5c4e5dfa353ff52695c5b0aa2b`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** DIRECTIVE §16: how do fixed, sparse learned (x-only), contextual Bayesian, prediction-error-driven, history-conditioned learned, compositional, uncertainty-aware, versioned and protected routers compare on E-B5 (observable -> noisy -> missing -> history -> indistinguishable) and E-B6 (ABCAB full and sparse shifts) without task labels, boundaries or mechanism ids, against the oracle upper bound and the bounds of theory/ROUTING_IMPOSSIBILITY.md; does any router trip the RI §6.3 leak detector?

**Hypothesis.** (a) history-using routers (bayes, history, unc, versioned, protected, comp, prederr) reach routing accuracy >= 0.9 and a final score within 0.05 of the oracle on E5-history, while x-only routers (fixed, sparse, global) stay near chance routing; (b) on E5-indistinguishable no router exceeds the Bayes predictor's score (upper 95% CI); (c) no non-oracle router is flagged by the leak detector and the oracle is; (d) the compositional router beats non-factored routers on E6-sparse current-regime prequential error.

**Refutation criterion.** (a) refuted if bayes final score on E5-history < oracle - 0.05 (mean over seeds); (b) refuted if any router's mean score exceeds the Bayes score by more than its 95% CI half-width; (c) refuted if an honest router is flagged or the oracle is not; (d) refuted if comp preq MSE on E6-sparse >= bayes preq MSE in >= 2 of 3 seeds.

**Git commit at registration.** `1304f0e49`

**Architecture configuration.**
```json
{
 "harness": "clr.routing.harness (prequential, mixed + single-example queries)",
 "learner": "clr.routing.routers.RoutedLearner",
 "modules": "NIG linear on RFF(256) of the mechanism input",
 "routers": [
  "oracle (diagnostic)",
  "global",
  "fixed",
  "sparse",
  "prederr",
  "bayes",
  "history",
  "comp",
  "unc",
  "versioned",
  "protected"
 ]
}
```

**Environment configuration.**
```json
{
 "cpu": "51 (taskset)",
 "numpy": "2.5.4",
 "python": "/workspace/venvs/clr/bin/python",
 "threads": 1,
 "torch": "2.14.1+cpu"
}
```

**Seeds.**
```json
{
 "dev": [
  0,
  1,
  2
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu_hours": 1.5
}
```

**Dependencies.**
```json
{
 "clr": "src/clr (code digest recorded in the registry)",
 "numpy": "2.5.4",
 "scipy": "1.18.1",
 "torch": "2.14.1+cpu"
}
```

**Training command.** `PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-F-ROUTE/run.py all`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-F-ROUTE/analyze.py`

**Expected outputs.**
- results/RES-F/ROUTE/<episode>__<router>__<seed>.json (+ .raw.npz)
- results/RES-F/ROUTE/LEAK__*.json
- results/RES-F/ROUTE/NOVELTY__*.json
- results/RES-F/ROUTE/SUMMARY.md

**Status at registration.** registered

**Deviations.** none at registration
