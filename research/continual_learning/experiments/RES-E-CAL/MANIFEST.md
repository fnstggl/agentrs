# RES-E-CAL (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `3a566995c20d07a17b030568f63a08700c64d92cf094410dc5ab77bb46cc471f`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Does label-free mechanism versioning allocate spurious versions (false discoveries) or switch spuriously when nothing changes but the noise is heavy-tailed, heteroscedastic, larger than the prior assumes, or the mechanism is misspecified; does it distinguish a noise-level change (observation reliability) and a continuous drift from a new mechanism; how fast does it detect an abrupt change and re-activate a recurring version?

**Hypothesis.** [HYP] H-CAL1: with robust scoring (predictive dof capped at 4, per-row log-LR contributions capped at 4 nats, six-step protocol with a reliability step) the mechanism learner (clr.mech.MechLearner, detector glr) makes <= 1 false spawn per 3000 rows in every null scenario, while the same code without robustness (mech-naive) and X3's VFML prototype (end-to-end, published hyper-parameters) make more under heavy-tailed or larger-than-prior noise. H-CAL2: a noise-scale jump is classified as a reliability event (no new version); a drift produces revisions within one lineage (lineages per output = 1). H-CAL3: abrupt changes are detected within <= 32 rows and the old version is re-activated (no duplicate).

**Refutation criterion.** H-CAL1 refuted if the robust learner's mean false spawns over seeds exceeds 1 per 3000 rows in any null scenario, or if mech-naive and X3 are not worse (mean spawns) in null_t3/null_t2.5. H-CAL2 refuted if noise_jump creates a confirmed version for output 0 in >= 2 of 3 seeds, or drift ends with > 1 lineage for output 0 in >= 2 of 3 seeds. H-CAL3 refuted if the median detection delay exceeds 32 rows or the return to A creates a new version in >= 2 of 3 seeds.

**Git commit at registration.** `ca9802fdc3e60d8c4156d74854ffc7874d2d31fe`

**Architecture configuration.**
```json
{
 "learners": {
  "mech": "clr.mech.MechLearner defaults (n_rff 128, ls 1.5, alpha 1e-2, a0 3, b0_frac 0.01, dof_cap 4, clip 4, tau_new 12, tau_switch 6, tau_rel 2, lag 32, detector glr)",
  "mech-bocpd|cusum|ppc": "robust defaults, different alarm monitor",
  "mech-naive": "dof_cap None, clip None, reliability/revise/resplit off",
  "x3": "proposals/X3/proto/fml.py MechLibrary(parent_mode=full), published hyper-parameters, end-to-end online"
 },
 "tuning": "defaults chosen on tuning seed 100 only (scratch checks); frozen before seeds 0-2"
}
```

**Environment configuration.**
```json
{
 "cpus": "98-99 (taskset)",
 "gpu": "none",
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
 "cpu_hours": 0.5,
 "rows_per_run": 3000
}
```

**Dependencies.**
```json
{
 "code": "src/clr/mech, src/clr/bench/_common.py, proposals/X3/proto/fml.py (read-only)",
 "numpy": "venv",
 "scipy": "venv",
 "torch": "venv (X3 import only)"
}
```

**Training command.** `PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-CAL/run.py <seed>`

**Evaluation command.** `PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py`

**Expected outputs.**
- results/RES-E/CAL/<scenario>__<learner>__s<seed>.json

**Status at registration.** registered

**Deviations.** none at registration
