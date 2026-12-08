# RES-G-G (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `5779a325c1b49ca5b024186e3884fb7f7468074ae26f43121525de7a31a28fe1`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** DIRECTIVE Part 5 §19 Component G: does a sparse high-dimensional analytic memory with structured co-activation (routed block ridge, exact per cell, lazily allocated) beat equally budgeted plain hash maps, nearest neighbours, dense random-feature ridge and MLP + replay on recall capacity (E-B12 over E-B2 random associations) and on generalisation (E-B12 over E-B4 hidden mechanisms), counting ALL persistent bytes?

**Hypothesis.** [HYP] G1 (capacity, E-B2): at every budget the plain hash map and/or kNN recall at least as many facts (protected / sealed final accuracy) as the routed analytic memory, which in turn beats dense RF ridge at equal bytes (routed storage is linear in D, dense quadratic). G2 (generalisation, E-B4): the routed memory is below dense RF ridge and MLP + replay on fresh-sample R2 at budgets >= 256 KiB (routing fragments data, H1 E4), and hash maps are worst. G3: the routed memory shows zero cross-cell interference by construction but its forgetting is not zero once cells saturate (effective rank = b in saturated cells).

**Refutation criterion.** G1 refuted if routed > max(hashmap, knn) on E-B2 sealed final accuracy at any budget (mean over dev seeds, CI excluding equality) or routed <= rfridge at budgets >= 64 KiB. G2 refuted if routed >= max(rfridge, replay) on E-B4 final R2 at >= 256 KiB. Budget violations (max persistent bytes > budget) are excluded at that budget and listed.

**Git commit at registration.** `5f36e3f2a12d8af752b829866ba7fec866110ba9`

**Architecture configuration.**
```json
{
 "budget_rule": "src/clr/components/sparse_memory.py module docstring",
 "memories": [
  "routed",
  "hashmap",
  "knn",
  "rfridge",
  "replay"
 ],
 "tuned": {
  "EB2": {
   "hashmap": {
    "sig_bits": 16
   },
   "knn": {
    "k": 1
   },
   "replay": {
    "lr": 0.003
   },
   "rfridge": {
    "lam": 10.0
   },
   "routed": {
    "b": 16,
    "lam": 0.001
   }
  },
  "EB4": {
   "hashmap": {
    "sig_bits": 20
   },
   "knn": {
    "k": 5
   },
   "replay": {
    "lr": 0.003
   },
   "rfridge": {
    "lam": 10.0
   },
   "routed": {
    "b": 32,
    "lam": 0.1
   }
  }
 },
 "tuning": "results/RES-G/g/tuning.json (tuning seed 100, budget 256 KiB)"
}
```

**Environment configuration.**
```json
{
 "accounting": "E-B12 strict (max persistent bytes over evaluation rows)",
 "benchmark": "clr.bench E-B12 v1 with base E-B2 (calib: 2,000 facts, d_key 32, 10 classes) and base E-B4 (calib)",
 "budgets_bytes": [
  16384,
  65536,
  262144,
  1048576
 ],
 "eval": {
  "canaries_per_row": 16,
  "curve_points": 2,
  "eval_batch": 128,
  "fresh_reference": false,
  "persistence": [
   "final"
  ],
  "recovery_budget_events": 0,
  "schedule": "eval_points",
  "setting": "task_free",
  "single_per_cap": 4
 },
 "setting": "task_free"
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
 "cpus": "48 only",
 "memory_gb": 2,
 "threads": 1,
 "wall_estimate_min": 60
}
```

**Dependencies.**
```json
{
 "numpy": "2.5.4",
 "python": "3.12.16",
 "scipy": "1.18.1",
 "torch": "2.14.1+cpu"
}
```

**Training command.** `cd research/continual_learning && PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-G-G/manifest.json`

**Evaluation command.** `cd research/continual_learning && PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-G-G/analyze.py`

**Expected outputs.**
- results/RES-G-G/<base>-<memory>-<budget>__s{0,1}/ (evalx cells)
- results/RES-G/g/RESULTS_TABLES.md, results/RES-G/g/analysis.json

**Status at registration.** registered

**Deviations.** none at registration
