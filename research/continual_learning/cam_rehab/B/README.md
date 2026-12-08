# REHAB-B components (CAM Live learning rehabilitation; research copy only, nothing deployed)

Code: `cam_rehab/B/rehab_b/`. Tests: `tests/test_cam_rehab_b.py`. Experiments: `experiments/CAM-REHAB-B1..B6`,
results `results/cam_rehab/B/`. Results and claims: `RESULTS.md`; KB lines: `KB_ENTRIES.md`.

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHONPATH=src taskset -c <cpu> /workspace/venvs/clr/bin/python -m pytest -q -p no:cacheprovider tests/test_cam_rehab_b.py
bash cam_rehab/B/scripts/run_all.sh            # all registered experiments, resumable
python cam_rehab/B/scripts/analyze.py          # SUMMARY.md per experiment from the raw result files
```

## 1. Unified learning operator (`operator.py`)

```python
from rehab_b.operator import StateRegistry, LearningOperator, FnValidator, Verdict
R = StateRegistry()
R.add_module("model", lambda: model)                       # every parameter AND buffer (non-persistent ones too)
R.add_optimizer("experiential", lambda: opt)               # moments + step counts per parameter name + hyper-parameters
R.add_aux("fast", fast.state_dict, fast.load_state_dict)   # any other learned state (optional digest view)
R.add_rng("learner_rng", rng)                              # torch / python / numpy generators
op = LearningOperator(R, "audit.jsonl")
op.declare("frequent", ("param:model.*", "opt:experiential:*", "rng:learner_rng"), [validators...])
op.protect("param:model.frozen_part.*")                    # static check against every declared write set + dynamic
tx = op.apply("frequent", real_update_fn, *args)           # snapshot -> propose -> validate -> commit | rollback
with op.guard("evaluation"): ...                           # a block that must not write learned state
op.export_state() / op.import_snapshot(snap)               # full state for persistence (persistence.py)
```

- Bypass detection: sha256 of every entry after each commit / rollback; `verify_sealed` at the start of every
  transaction, in `guard` blocks and before export -> `BypassError` naming the entries written outside the operator.
- Write-set enforcement: a change outside the pathway's declared write set -> rollback + `UndeclaredWriteError`; a
  change to a protected entry -> rollback + `ProtectedWriteError` (dynamic RET-G INV); `declare` / `protect` refuse
  overlapping patterns (static INV).
- Rollback restores parameters, buffers, optimiser moments **and** step counts (lazily created moments are removed
  again), hyper-parameters, auxiliary state and RNG states bitwise (CAM's refusal path clears the moments instead,
  credit/checkpoint.py:1186-1206).
- Audit log: one hash-chained JSON line per transaction (pathway, status, changed entry groups, per-module step
  length, evidence, validator verdicts, state digests before / after). `verify_log` detects edited or removed lines.
- No gradient / displacement projection is implemented (protection = write sets + validators + rollback). A
  projection option added later should project both the raw gradient and the committed displacement (R2-PROT).

`sim.py` wires the research copy (`camsim.py`) into the operator: pathways `frequent`, `per_decision`,
`consequence_refresh`, `meta_policy`, `ema`, `fast`, `anchor_add`, `analytic`, `warm_start`, `restore`.
`adapter_a.py` does the same for REHAB-A's research copy (`cam_rehab/common/camrehab`) without modifying it.

## 2. Evidence-aware updates (`evidence.py`)

`classify_targets` -> verified / bootstrapped / near-zero-information per target; `bernoulli_information` = the KL
belief change of a Bayesian logistic readout over frozen reference features (formula and derivation in the module
docstring; equals CAM's own Gaussian-update KL with pseudo-noise 1/h, cross-checked in the tests). `UpdatePolicy`
implements the compared strategies (cam, gate_info, scale_lr_info, weight_targets, gate_gradnorm, sgd, verified_only).

## 3. Versioned analytic head (`analytic_head.py`)

`FeatureSnapshot(model)` freezes every module that determines phi and hashes it (parameters, buffers, source files,
dtype). `VersionedAnalyticHead(snapshot, fast_prior.prior("real"))`: float64 NIG sufficient statistics per version,
forgetting 1.0 (anything else requires `nonstationary=True`), `update` refuses other versions, `reversion` creates a
new version with exact backfill and archives the old block, predictions from a materialised posterior, state
round-trips bitwise and is refused if the snapshot does not hash to its recorded version.

## 4. Lineage registry and gate (`lineage.py`)

`LineageRegistry(path)` (atomic, hash-chained, inherited by every warm start) keeps the historical best of each
registered `Capability` (head / encoder / routing / policy; refused checkpoints never become references; explicit
`retire` for revisions). `LineageGate` blocks a candidate whose drop from the lineage best exceeds the tolerance and
is statistically supported (McNemar / paired t / Wilson). `CamRunGate` is a replica of CAM Live's per-run gate;
`replay_audit()` replays the published live promotion attempts.

## 5. Persistence (`persistence.py`)

`save_full(op, path)` / `load_full(op, path)`: everything governed, via `clr.verify.save_state` (no pickle, three
checksum layers); the load is an audited `restore` transaction. `cam_checkpoint_loss` lists what a CAM-style
checkpoint would not carry.
