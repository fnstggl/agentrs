# RES-F-MOMENTS (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `af0d65718600035812adf135eccb354362bfffdf34d45aff623da69d1082c078`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Q-IMPLN-1 / Q-B-2: under exact null-space projection with Adam, how should the optimiser moments be handled (projected gradient into the moments, moments carried / reset / projected at constraint changes), and what does each choice cost in plasticity and exactness?

**Hypothesis.** (a) 'both' (project gradient AND committed displacement) is as exact as 'disp' (anchor max rel drift <= 1e-12) and has higher just-trained accuracy; (b) carrying moments across constraint changes under 'both' costs little because the commit projection removes stale components (committed/proposed ratio drops only transiently); (c) 'grad' alone with Adam is inexact (drift > 1e-9) and a transactional validator turns that into rollbacks.

**Refutation criterion.** (a) refuted if both/reset learning_acc <= disp/reset learning_acc in >= 2 of 3 seeds or both drift > 1e-12; (b) refuted if both/carry final ACC is lower than both/reset by > 0.05 averaged over seeds; (c) refuted if grad/reset drift <= 1e-9.

**Git commit at registration.** `1304f0e49`

**Architecture configuration.**
```json
{
 "anchors_per_task": 10,
 "hidden": [
  256,
  256
 ],
 "learner": "clr.protect.constrained.TransactionalLearner",
 "lr": 0.001,
 "optimiser": "Adam",
 "variants": [
  "disp/reset",
  "disp/carry",
  "both/reset",
  "both/carry",
  "both/project",
  "grad/reset",
  "grad/txn",
  "none/reset"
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
 "cpu_hours": 0.25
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

**Training command.** `PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-F-MOMENTS/run.py`

**Evaluation command.** `(metrics computed in-run with clr.metrics.summarize; summary by experiments/RES-F-MOMENTS/analyze.py)`

**Expected outputs.**
- results/RES-F/MOMENTS/<variant>__<seed>.json

**Status at registration.** registered

**Deviations.** none at registration
