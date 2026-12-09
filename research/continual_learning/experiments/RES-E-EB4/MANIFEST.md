# RES-E-EB4 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `6aa7b9481ff41d7dc1dcf820f99782a59d7e50787c1cb4ffb26bfe1946fb99cc`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** On E-B4 (K hidden mechanisms randomly composed across tasks and output slots, identities never shown), does a label-free learner discover about K reusable modules, re-use them across tasks and slots, distinguish them, and reach the public-information Bayes predictor on trained assignments, novel compositions and novel slots?

**Hypothesis.** [HYP] H-EB4-1 (= BENCH H4b): mech-typed reaches within 0.05 of Bayes on trained assignments AND novel compositions with K <= confirmed modules <= 2K. H-EB4-2: mech-typed scores >= 0.3 above cum-ridge and mlp-replay on novelslot (mechanism transfer across slots needs the shared typed library). H-EB4-3: mech-generic (no typed layout) discovers the cue association but cannot transfer across slots (novelslot < 0.3). H-EB4-4: under no_cue no learner exceeds the Bayes prior-mixture predictor.

**Refutation criterion.** H-EB4-1 refuted if mech-typed's trained or novel score is > 0.05 below Bayes (seed mean) or its confirmed module count is outside [K, 2K] in >= 2 of 3 seeds (calib). H-EB4-2 refuted if mech-typed novelslot - max(cum-ridge, mlp-replay) novelslot < 0.3. H-EB4-4: any learner > Bayes + 0.02 on no_cue triggers a leakage check.

**Git commit at registration.** `ca9802fdc3e60d8c4156d74854ffc7874d2d31fe`

**Architecture configuration.**
```json
{
 "baselines": "cum-ridge (relu 512, lam 10), mlp-replay (BENCH calib), x3 (VFML full, all inputs)",
 "mech-generic": "MechLearner, layout {inputs: x columns, ctx_chunks: cue blocks (association learned)}",
 "mech-typed": "MechLearner, layout {shared: x blocks, ctx_chunks: cue blocks, ctx_map: slot j -> cue_j} parsed from public_info.x_layout",
 "oracle-assign": "PRIVILEGED: LabelledMechLearner keyed by true assignment"
}
```

**Environment configuration.**
```json
{
 "cpus": "98-99",
 "python": "/workspace/venvs/clr/bin/python",
 "threads": 1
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
 "sealed": 0,
 "tuning": [
  100
 ]
}
```

**Resource budget.**
```json
{
 "cpu_hours": 1.0
}
```

**Dependencies.**
```json
{
 "code": "src/clr/mech",
 "generator": "clr.bench.eb04_hidden_mech v1"
}
```

**Training command.** `PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-EB4/run.py <seed>`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py`

**Expected outputs.**
- results/RES-E/EB4/<config>__<learner>__s<seed>.json

**Status at registration.** registered

**Deviations.** none at registration
