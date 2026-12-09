# RES-E-EB9 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `e771b87e81b982325d09d0864dba16ec8bd844825bdf2d569116e5833dc373d3`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** On E-B9 (novel compositions of known mechanisms, independently drawn sealed evaluation worlds), does a label-free mechanism learner predict unseen combinations zero-shot, does accumulated knowledge make few-shot adaptation to novel combinations more sample-efficient than a fresh learner (forward transfer), and how does it compare with cumulative ridge, MLP + replay, X3 end-to-end and a privileged oracle-factored model?

**Hypothesis.** [HYP] H-EB9-1: with (noisy) codes, mech's zero-shot novel_sealed R^2 is within 0.1 of its trained-variant R^2 and >= 0.2 above cum-ridge and mlp-replay. H-EB9-2: after the 2 adaptation events, the cumulative mech copy beats a fresh mech learner on novel_sealed (positive forward transfer), whereas BENCH found negative transfer for cumulative ridge (0.42 vs 0.84). H-EB9-3: without context, zero-shot novel performance of every learner collapses; mech's few-shot adaptation recovers more than the baselines'. H-EB9-4: novelslot (a mechanism on a variable where it was never trained) is NOT solved by mech (no cross-variable sharing without typed slots).

**Refutation criterion.** H-EB9-1 refuted if mech's novel_sealed < trained - 0.1 or < max(cum-ridge, mlp-replay) + 0.2 under calib (seed mean). H-EB9-2 refuted if cumulative <= fresh after 2 events for mech under calib. H-EB9-4 refuted (positively) if mech novelslot >= its novel_sealed - 0.05.

**Git commit at registration.** `ca9802fdc3e60d8c4156d74854ffc7874d2d31fe`

**Architecture configuration.**
```json
{
 "baselines": "cum-ridge relu 512 lam 10, mlp-replay (BENCH calib), x3 VFML sparse2 (state s, action a)",
 "mech": "MechLearner, layout {inputs: s, a; ctx_chunks: ctx split into n_state chunks (association learned)}",
 "oracle-factored": "PRIVILEGED LabelledMechLearner: true parents + true mechanism ids"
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
 "generator": "clr.bench.eb09_novel_causal v1"
}
```

**Training command.** `PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-EB9/run.py <seed>`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py`

**Expected outputs.**
- results/RES-E/EB9/<config>__<learner>__s<seed>.json

**Status at registration.** registered

**Deviations.** none at registration
