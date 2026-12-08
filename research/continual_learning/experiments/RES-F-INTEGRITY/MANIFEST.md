# RES-F-INTEGRITY (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `57366d6e19eb4b9a96b0f3835a7c4cca3e429314e7405d6b42bb8f77ea7b70c8`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** DIRECTIVE §17: do protected computations fail closed or explicitly downgrade when any element of their dependency closure (protected value, query encoder, routing threshold, normalisation and running statistics, output bias, positional table, keys, signature constants, gate rule, planner configuration, dependency version, code, batch protocol, thread count, numpy dispatch, serialised state) is changed? Do the H2 digest gaps (R2-PROT) close?

**Hypothesis.** The clr.protect closure manifest yields 0 silent-drift events in every mutation class; an H2-style locked-value digest and a 64-probe output check each miss some classes.

**Refutation criterion.** Any silent-drift event (served at bitwise level with a changed output bit, or at tolerance level outside the tolerance) for the full checker in any class.

**Git commit at registration.** `1304f0e49`

**Architecture configuration.**
```json
{
 "checkers": [
  "full closure manifest + checksummed state + lineage ledger",
  "H2-style locked digest",
  "64 output probes"
 ],
 "protected_read_path": "clr.protect.demo (BLAS-free and BLAS kernels)"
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
  2026
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu_hours": 0.15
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

**Training command.** `PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-F-INTEGRITY/run.py`

**Evaluation command.** `(in-run)`

**Expected outputs.**
- results/RES-F/INTEGRITY/integrity.json

**Status at registration.** registered

**Deviations.** none at registration
