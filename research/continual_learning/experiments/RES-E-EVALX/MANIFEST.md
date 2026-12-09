# RES-E-EVALX (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `b41ad3292da3cc574b936aa8e27921fc0527f71ce65439ab1b046b0dc8a85270`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Cross-check: do the in-process RES-E-EB4 numbers for the label-free mechanism learner (mech-typed) hold under the independent, process-separated evaluator clr.evalx (task_free setting, mixed-context and single-sample queries, canaries, persistence through a killed process, fresh-learner reference)?

**Hypothesis.** [HYP] mech-typed's final sealed scores on E-B4 calib seed 0 under clr.evalx equal the in-process RES-E-EB4 values within 0.01; save -> kill -> load is bitwise exact; no leakage or canary flags.

**Refutation criterion.** Any difference > 0.01 in mean final sealed score, a persistence mismatch, or a leakage/canary flag.

**Git commit at registration.** `ca9802fdc3e60d8c4156d74854ffc7874d2d31fe`

**Architecture configuration.**
```json
{
 "cum-ridge": "clr.evalx.learners:build key analytic relu 512 lam 10",
 "mech-typed": "clr.mech.factory:build(learner=mech, layout = typed slots parsed from E-B4 public_info.x_layout '[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]')"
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
  0
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu_hours": 0.2
}
```

**Dependencies.**
```json
{
 "evaluator": "clr.evalx v1.3",
 "generator": "clr.bench.eb04_hidden_mech v1"
}
```

**Training command.** `PYTHONPATH=src taskset -c 98-99 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-E-EVALX/manifest.json --results results/RES-E/EVALX`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python -m clr.evalx.runner summarize experiments/RES-E-EVALX/manifest.json --results results/RES-E/EVALX`

**Expected outputs.**
- results/RES-E/EVALX/<config>__<seed>/

**Status at registration.** registered

**Deviations.** none at registration
