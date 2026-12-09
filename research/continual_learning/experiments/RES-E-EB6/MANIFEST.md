# RES-E-EB6 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `e7e441fb36df7f06fca2a0bfb8bcf6c006cee5cf25558b7334f65154693c6dea`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** On E-B6 (A -> B -> C -> A -> B silent mechanism switches, no task labels), does label-free mechanism versioning re-use stored versions on recurrence (savings in prequential error) better than cumulative ridge, discounted ridge, MLP + replay and X3's VFML run end-to-end, without allocating duplicate versions?

**Hypothesis.** [HYP] H-EB6-1: mech has positive savings (1 - AUC first 10 events after a recurrence / AUC first 10 events of the first appearance) > 0.3 on every recurrence in calib and long, larger than cum-ridge, discounted ridge and MLP+replay. H-EB6-2: mech's learned versions per output equal the true number of distinct mechanisms of that output (purity >= 0.95, duplicates = 0, incorrect reuse = 0) in >= 2/3 seeds for calib, sparse and long. H-EB6-3: under heavy-tailed training noise (calib_t) mech keeps the version count (no false discoveries) while X3 fragments. H-EB6-4 (cued): mech learns the cue association without being told its meaning and its end-of-phase scores are >= those of calib.

**Refutation criterion.** H-EB6-1 refuted if mech's mean savings over recurrences is <= that of the best of cum-ridge / ridge-disc / mlp-replay in calib or long (seed mean). H-EB6-2 refuted if mean duplicates + incorrect reuse >= 1 per run in any of calib/sparse/long. H-EB6-3 refuted if mech's false discoveries in calib_t exceed those of calib by >= 1 per run (seed mean). H-EB6-4 refuted if no ctx association is learned in >= 2/3 seeds.

**Git commit at registration.** `ca9802fdc3e60d8c4156d74854ffc7874d2d31fe`

**Architecture configuration.**
```json
{
 "cum-ridge": "AnalyticLearner relu 512, lam 10 (BENCH calib)",
 "mech": "clr.mech.MechLearner defaults (as RES-E-CAL); cued: layout {inputs: x cols, ctx_chunks: [cue cols]} (public column split only)",
 "mlp-replay": "clr.neural_replay.Replay hidden (128,128), lr 3e-3, 4 steps, budget 1000 (BENCH calib)",
 "oracle-seg-ridge": "PRIVILEGED diagnostic: one cum-ridge per true regime",
 "ridge-disc.995 / .98": "same with per-sample forgetting gamma",
 "x3": "X3 VFML full parent mode, end-to-end"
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
 "code": "src/clr/mech, clr.analytic, clr.neural_replay, proposals/X3/proto/fml.py (read-only)",
 "generator": "clr.bench.eb06_revision v1"
}
```

**Training command.** `PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-EB6/run.py <seed>`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py`

**Expected outputs.**
- results/RES-E/EB6/<config>__<learner>__s<seed>.json

**Status at registration.** registered

**Deviations.** none at registration
