# RES-F-H3BOTH (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `1873ba3403eee4b132dae6cd2fe5f82e4ce75e54a48974ca46683b2bc6555aa6`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Q-H3-3 / Q-R2PROT-4 / D-R2PROT-2: at H3's 100-task scale, how much of the plasticity loss of H3's exact null-space learners is caused by the operator choice (project only the committed Adam displacement, 'disp') rather than by the A3 duality / nullity budget? Rerun H3's streams with 'both' (project the raw gradient before the moment update AND the committed displacement).

**Hypothesis.** H1: 'both' keeps protected-probe exactness at the same tolerance (max rel dev <= 1e-12) as 'disp'. H2: 'both' raises just-trained accuracy (learning_acc) and final ACC of nsp-probe, nsp-probe-m2 and nsp-exact on cig and perm relative to H3's published 'disp' runs (same seeds, same config); H3: the plasticity of 'both' still decays over the 100 tasks (duality/nullity binds later), i.e. late just-trained accuracy < early.

**Refutation criterion.** H1 refuted if any 'both' run has probe max rel dev > 1e-12. H2 refuted if the paired (same seed) difference both - disp in learning_acc is <= 0 for the majority of (stream, learner) pairs. H3 refuted if late-phase (last 20 tasks) just-trained accuracy is >= 0.95 x early-phase (first 20 tasks) for nsp-probe-both on cig.

**Git commit at registration.** `1304f0e49`

**Architecture configuration.**
```json
{
 "change_vs_H3": "Opt(proj='both') + logging subclass; all other settings identical to proposals/H3/proto/exp_streams.py:build",
 "code": "proposals/H3/proto (read-only) via experiments/RES-F-H3BOTH/run.py",
 "dtype": "float64",
 "hidden": [
  256,
  256
 ],
 "learners": [
  "nsp-probe-m2",
  "nsp-probe",
  "kns-ridge-m2",
  "nsp-exact"
 ],
 "optimiser": "Adam lr 1e-3 (H3 stream lr)"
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
 "cpu_hours": 1.2,
 "note": "cig 3 seeds x 4 learners; perm seed 0 x 3 learners + seed 1 x 2 learners; queue order puts cheapest paired cells first"
}
```

**Dependencies.**
```json
{
 "H3 proto": "proposals/H3/proto at e787e46d9",
 "clr.core.run_stream": "src/clr/core.py",
 "numpy": "2.5.4",
 "torch": "2.14.1+cpu"
}
```

**Training command.** `PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-F-H3BOTH/run.py queue`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-F-H3BOTH/analyze.py`

**Expected outputs.**
- results/RES-F/H3BOTH/<stream>__<learner>-both__<seed>.json
- results/RES-F/H3BOTH/<...>.DONE
- results/RES-F/H3BOTH/SUMMARY.md

**Status at registration.** registered

**Deviations.** none at registration
