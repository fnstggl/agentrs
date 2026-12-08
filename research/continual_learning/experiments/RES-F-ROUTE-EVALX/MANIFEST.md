# RES-F-ROUTE-EVALX (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `e5a13d517ae1d705cb7fe4e2d0988bf9d3dedba79ceef5982700b753d5e8811b`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Do the RES-F-ROUTE findings (history-conditioned Bayesian routing >> x-only routing on E-B5 history; revision/recurrence behaviour on E-B6) hold under the independent separate-process evaluator (task-free setting: no end_task, mixed-context and single-sample queries, canaries, purity probe, kill-and-restart persistence, fresh-learner references, §11 A-H metrics)?

**Hypothesis.** (a) evalx final sealed means agree with the in-process harness within 0.02 for the same router/seed; (b) no leak/canary/purity/persistence flag fires for these honest routers; (c) kill-and-restart outputs are bitwise identical.

**Refutation criterion.** (a) a difference > 0.02 in the final mean sealed score between evalx and the in-process harness for bayes on E5-history; (b) any canary_leak / eval_impurity / persistence flag; (c) any non-bitwise restart.

**Git commit at registration.** `1304f0e49`

**Architecture configuration.**
```json
{
 "learner": "clr.routing.learners:build",
 "routers": [
  "global",
  "bayes",
  "unc",
  "prederr",
  "protected"
 ]
}
```

**Environment configuration.**
```json
{
 "cpu": "51 (taskset)",
 "python": "/workspace/venvs/clr/bin/python",
 "threads": 1
}
```

**Seeds.**
```json
{
 "dev": [
  0,
  1
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu_hours": 0.5
}
```

**Dependencies.**
```json
{
 "clr.evalx": "v1.2",
 "numpy": "2.5.4",
 "scipy": "1.18.1"
}
```

**Training command.** `PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-F-ROUTE-EVALX/manifest.json --results results/RES-F/ROUTE-EVALX`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python -m clr.evalx.runner summarize experiments/RES-F-ROUTE-EVALX/manifest.json --results results/RES-F/ROUTE-EVALX`

**Expected outputs.**
- results/RES-F/ROUTE-EVALX/<config>__s<seed>/...

**Status at registration.** registered

**Deviations.** none at registration
