# RES-F-EB3 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `de428ac4e987d65509896610e361175b4f662dc23c4380ee48bb6588dccff488`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** DIRECTIVE §18 / E-B3: does a closed-form admissible step on the head plus projected ('both') Adam steps below beat all-layer projected Adam ('disp', 'both') on E-B3, and how large is the gap between exact preservation of the protected samples and retention of the capability on fresh old-task samples, boundary regions, unseen regions and novel compositions?

**Hypothesis.** (a) all protected learners keep the protected split's outputs within 1e-9 relative (anchor drift) while their sealed (fresh-sample) forgetting is > 0.05; (b) both-cfhead has higher acquisition (just-trained sealed score) than disp and both, and higher final sealed score than both; (c) the protected-to-sealed, sealed-to-boundary and sealed-to-unseen gaps are positive for every learner; (d) the unprotected analytic RF ridge (exact joint ridge, no protection) has the best final sealed score.

**Refutation criterion.** (a) refuted if any protected learner's anchor drift > 1e-9 or its mean sealed forgetting <= 0.05 at matched acquisition; (b) refuted if both-cfhead mean acquisition <= both mean acquisition (3 seeds); (c) refuted if any mean gap is <= 0; (d) refuted if a protected learner's final sealed score exceeds analytic's by more than the seed CI.

**Git commit at registration.** `1304f0e49`

**Architecture configuration.**
```json
{
 "learners": {
  "analytic-rf1024": {
   "key": "analytic",
   "lam": 0.1,
   "width": 1024
  },
  "both": {
   "batch": 32,
   "hidden": [
    256,
    256
   ],
   "key": "txn",
   "lr": 0.003,
   "name": "txn-both",
   "proj": "both",
   "protect_n": 16,
   "steps": 8,
   "tol": 1e-09
  },
  "both-cfhead": {
   "batch": 32,
   "cf_lam": 0.001,
   "head_mode": "closed_form",
   "hidden": [
    256,
    256
   ],
   "key": "txn",
   "lr": 0.003,
   "name": "txn-both-cfhead",
   "proj": "both",
   "protect_n": 16,
   "steps": 8,
   "tol": 1e-09
  },
  "both-cfhead-grow": {
   "batch": 32,
   "cf_lam": 0.001,
   "grow": 8,
   "head_mode": "closed_form",
   "hidden": [
    256,
    256
   ],
   "key": "txn",
   "lr": 0.003,
   "name": "txn-both-cfhead-grow8",
   "proj": "both",
   "protect_n": 16,
   "steps": 8,
   "tol": 1e-09
  },
  "cfhead-frozen-trunk": {
   "batch": 32,
   "cf_lam": 0.001,
   "head_mode": "frozen_trunk_cf",
   "hidden": [
    256,
    256
   ],
   "key": "txn",
   "lr": 0.003,
   "name": "txn-cfhead-frozen",
   "proj": "both",
   "protect_n": 16,
   "steps": 8,
   "tol": 1e-09
  },
  "disp": {
   "batch": 32,
   "hidden": [
    256,
    256
   ],
   "key": "txn",
   "lr": 0.003,
   "name": "txn-disp",
   "proj": "disp",
   "protect_n": 16,
   "steps": 8,
   "tol": 1e-09
  },
  "ft": {
   "batch": 32,
   "hidden": [
    256,
    256
   ],
   "key": "txn",
   "lr": 0.003,
   "name": "txn-ft",
   "proj": "none",
   "protect_n": 16,
   "protect_rule": "none",
   "steps": 8,
   "tol": 1e-09
  }
 },
 "notes": "protect_n = 16 = E-B3's designated protected samples (first 16 samples of each segment); protection committed at end_task"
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
 "cpu_hours": 0.6
}
```

**Dependencies.**
```json
{
 "clr.bench E-B3": "version 1",
 "clr.evalx": "v1.2",
 "numpy": "2.5.4",
 "torch": "2.14.1+cpu"
}
```

**Training command.** `PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-F-EB3/manifest.json --results results/RES-F/EB3`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-F-EB3/analyze.py`

**Expected outputs.**
- results/RES-F/EB3/<config>__<seed>/{R.npz,metrics.json,DONE.json,...}
- results/RES-F/EB3/SUMMARY.md

**Status at registration.** registered

**Deviations.** none at registration
