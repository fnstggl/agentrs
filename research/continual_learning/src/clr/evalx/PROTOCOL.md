# CLR evaluation protocol v1 (coordinator, 2026-12-08, session 2)

Shared contract between the evaluator (`src/clr/evalx/`, owner EVAL-HARDEN), the benchmark generators
(`src/clr/bench/`, owner BENCH) and every learner (baselines, proposals, V0-V6, CAM-REHAB variants).
Owners may extend it; any incompatible change bumps the version line above and is announced in
`src/clr/evalx/CHANGELOG.md`. Implements DIRECTIVE Part 5 §11, §28, §32.

## 1. Learner contract (unchanged from `clr.core.Learner`)

`observe(x, y, task_id=None)`, `end_task(task_id=None)`, `predict(x, task_id=None)`, `state_dict()`,
`load_state_dict(sd)`, `resources()`. `task_id` is always `None` and `end_task` is never called unless the run's
`Setting` declares it (`clr.core.Setting`); oracle settings are diagnostics only and are labelled as such in every
result file. Optional extensions a learner MAY implement (the evaluator probes with `hasattr`):
`observe_event(event: dict)` for richer public events (action/outcome histories, delayed rewards),
`predict_uncertainty(x)`, `integrity_manifest() -> dict` (checksums of protected state, see `clr.verify`),
`diagnostics() -> dict` (free capacity, rank, dormant units, routing decisions).

## 2. Process separation

- The **evaluator process** owns: sealed seeds, generator ground truth (mechanism ids, contexts, parents, task labels),
  held-out test inputs AND outputs, scoring, frozen reference snapshots, the final manifest.
- The **learner process** is a separate OS process (`multiprocessing` spawn or `subprocess`) that receives only
  public training events and evaluation *inputs*. It never receives evaluation targets, sealed seeds, generator
  objects, `Task.meta`, or scores.
- Evaluation queries are sent in randomised task order, in both single-sample and mixed-context batches.
- Persistence check (E-B11): the evaluator may kill the learner process, start a fresh one, `load_state_dict` from
  disk, and re-query; outputs are compared bitwise and within tolerance, reported separately.

## 3. Benchmark generator contract (`src/clr/bench/<family>.py`)

```
make(config: dict, seed: int) -> Episode
Episode.train_events : list[dict]    # public: {"x": array, "y": array, ...public fields}; delivered in order
Episode.boundaries   : list[int]     # indices in train_events where a hidden task/regime changes (evaluator-only)
Episode.capabilities : list[Capability]
Capability: capability_id, learned_at (event index), kind ("regression"|"classification"), n_classes,
            splits: {"dev_anchor": (x, y), "sealed": (x, y), optional "boundary": ..., "unseen_region": ...,
                     "novel_combination": ...},
            private: dict  # mechanism ids, context, parents, regime — evaluator-only
            valid_until: Optional[int]  # event index after which the ground truth legitimately changed (revision)
```

Public seeds (dev/tuning) and sealed seeds (final evaluation) are disjoint; sealed seeds are drawn by the evaluator
from a salt stored outside the repository and are recorded in results only as hashes until the run is final.

## 4. Experiment artefacts

- `experiments/REGISTRY.jsonl` — append-only; one line per registration or status change:
  `{exp_id, version, event: "registered"|"started"|"completed"|"failed"|"deviation", time, git_commit, manifest_sha256, ...}`.
- `experiments/<EXP_ID>/MANIFEST.md` (human) + `manifest.json` (machine): the fields of DIRECTIVE Part 5 §32
  (question, hypothesis, refutation criterion, commit, architecture config, environment, seeds, budget, dependency
  versions, train/eval commands, expected outputs, status, deviations). Registered and committed BEFORE the run.
- `results/<EXP_ID>/<run_id>/`: `R.npz` (R[t,i] matrix, NaN = not yet learned / not evaluated, plus mask arrays for
  "revised" cells), `metrics.json` (§11 A-H), `resources.json`, `env.json` (`clr.verify.numerical_env()`),
  `events.jsonl` (progress), `DONE.json` (completion marker, written last, atomically) or `FAILED.json` (traceback,
  partial-progress pointer). Partial progress is written atomically (write temp + `os.replace`). A run without
  `DONE.json` is never reported as complete.
- Runner: resumable per (exp_id, config, seed); a finished cell is skipped; a crashed cell is retried at most once and
  then recorded as failed.

## 5. Metrics (DIRECTIVE Part 5 §11) — computed only by the evaluator

A protected-computation integrity (closure checksums unchanged + deterministic execution declared);
B numerical drift (abs, rel, bitwise flag, dtype, condition number, env);
C old-task generalisation on fresh samples: F_i(t) = max(0, max_{k∈[i,t]} R[k,i] − R[t,i]); mean, median, p95,
  p99 (only when ≥ 100 tasks), worst, worst transient, BWT, final;
D plasticity: acquisition, sample efficiency, learning-curve AUC, ratio to fresh learner and to best matched baseline,
  early/middle/late learning speed;
E irreversible loss: accessible-now vs recoverable-within-declared-budget;
F revision: current-regime and recurring-old-regime accuracy separately; revised cells are excluded from C and reported
  under F;
G cumulative generalisation: novel-combination performance, forward transfer, sample efficiency vs fresh learner;
H reliability: per-update, per-query, task-level and lifetime failure rates are reported separately with their
  measured scope and the number of independent trials; no extrapolation beyond the rule-of-three bound.
Scores with different scales are never averaged without an explicit, declared normalisation.
