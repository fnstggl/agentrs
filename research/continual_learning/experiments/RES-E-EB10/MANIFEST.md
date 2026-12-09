# RES-E-EB10 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `04156a44336be21cb46b0201a6650351bc5a139ce96baefbafbcfc64e5aaa2c6`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** On E-B10's causal worlds, how much of the labelled (level-1: declared parents + mechanism ids) mechanism-library performance survives as privileges are removed (levels 2-5: unknown identity, unknown parents, partially observable context with hidden confounders, delayed/stochastic/changing mechanisms) for a label-free mechanism learner, compared with cumulative ridge, MLP + replay and X3's VFML end-to-end; are learned parent sets causal or only predictive; and (interactive part) does the learned library support planning at an identical planning budget?

**Hypothesis.** [HYP] H-EB10-1: on the offline proxy, mech is within 0.05 of labelled-L1 at level 1 and >= the best monolithic baseline at levels 2-4 (final mean R^2 on trained variants); at level 5 no learner is within 0.1 of the full-state oracle. H-EB10-2: mech's confirmed versions per output track the true number of distinct (variable, mechanism) pairs within a factor 2 at levels 1-3 and inflate at levels 4-5 (hidden confounders / drift-like shifts). H-EB10-3: edges labelled causal|A1-A6 have precision >= 0.9 at level 3 and the residual-independence check flags hidden confounding at levels 4-5 (fewer causal labels). H-EB10-4 (interactive, if run): with identical CEM budgets, mech's normalised return >= ridge world model's at every level where its proxy R^2 is higher.

**Refutation criterion.** H-EB10-1 refuted if mech < best monolithic baseline - 0.02 at level 2, 3 or 4 (seed mean). H-EB10-2 refuted if mech's versions exceed 2x the true pairs at levels 1-3 in >= 2/3 seeds. H-EB10-3 refuted if causal-label precision < 0.9 at level 3 or the C2 check passes for all versions at level 4. H-EB10-4 refuted if the ordering of normalised returns contradicts proxy R^2 ordering at >= 3 levels.

**Git commit at registration.** `ca9802fdc3e60d8c4156d74854ffc7874d2d31fe`

**Architecture configuration.**
```json
{
 "cum-ridge": "relu 512, lam 0.1 (L1, L3) / 10 (L2, L4, L5) as BENCH calibration",
 "labelled-L1": "LabelledMechLearner (declared parents + declared one-hot ids), level 1 only, privileged upper bound",
 "mech": "MechLearner; layout from public x_layout (o, a, history as candidate parents; ctx split into n_state chunks, association learned; history routing); declared parents at levels 1-2",
 "mlp-replay": "BENCH calibration",
 "x3": "VFML sparse2, state o, action a (ignores ctx and history)"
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
 "cpu_hours": 2.0
}
```

**Dependencies.**
```json
{
 "code": "src/clr/mech",
 "generator": "clr.bench.eb10_continual_rl v1 (clr.worlds, clr.planning)"
}
```

**Training command.** `PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-EB10/run_proxy.py <seed> [levels]; experiments/RES-E-EB10/run_control.py <seed> [levels]`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py`

**Expected outputs.**
- results/RES-E/EB10proxy/L<level>__<learner>__s<seed>.json
- results/RES-E/EB10control/L<level>__<agent>__s<seed>.json

**Status at registration.** registered

**Deviations.** none at registration
