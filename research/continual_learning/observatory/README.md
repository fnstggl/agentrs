# Continual Learning Observatory

Static scientific report + local dashboard for the CLR lab (DIRECTIVE Part 5 §31-32). It shows whether systems learn
and whether forgetting is actually reduced, using **only real experiment artefacts**.

## Rebuild and open

```
cd research/continual_learning
PYTHONPATH=src taskset -c <your cpu> /workspace/venvs/clr/bin/python -m observatory.build      # ~30 s, 1 thread
# open observatory/site/index.html in a browser (works offline from the file system)
```

Options: `--out DIR` (write elsewhere), `--root DIR` (another checkout). The build only reads artefacts and writes
`observatory/site/` (`*.html`, `exp/*.html`, `data/*.json|csv`, `provenance.json`). No network, no GPU.

Tests: `PYTHONPATH=src taskset -c <cpu> /workspace/venvs/clr/bin/python -m pytest -q -p no:cacheprovider tests/test_observatory.py`
(~40 s: one build into a temp dir, then every number and chart is re-derived from a fresh load of the artefacts).

## Pages

| page | content |
|---|---|
| `index.html` Overview | registry status, legacy experiment groups, reproduction index, candidate (PLANNED), tasks, regressions, integrity failures, checkpoints, source-file states; per-experiment table (tasks, learners, seeds, runs, regressed final cells, parameters, persistent state, FLOPs, wall time) |
| `retention.html` | complete R[t,i] heatmaps (x = training time, y = task, oldest at top) for the highlighted comparators; every run on its experiment page |
| `forgetting.html` | mean / worst / p95 forgetting, oldest-cohort score (seed mean + 95% t band), transient worst; revision under silent mechanism shifts |
| `plasticity.html` | just-trained score over time, ratio to a fresh learner, learning-curve area, effective rank, dormant units, free capacity |
| `cumulative.html` | out-of-distribution / held-out transfer, novel configurations, zero-shot planning return |
| `growth.html` | parameters, persistent bytes, stored samples vs experience; growth classification; recorded resource fields |
| `mechanisms.html` | learned vs true mechanism counts, modules over the stream, false/true spawns |
| `integrity.html` | bitwise / fresh-process / drift / residual / orthogonality checks, claimed vs measured-property verdicts, E-A1 error vs conditioning |
| `comparison.html` | per experiment: seed dots, mean, 95% t-interval for score, worst forgetting, learning, memory, compute; category labels |
| `pareto.html` | retention vs learning, vs memory; transfer vs memory; plasticity vs protection; performance vs compute (non-dominated points labelled) |
| `experiments.html`, `exp/<id>.html` | every experiment: question, notes, privileged-information flags, evaluator metrics (PROTOCOL v1), final table, forgetting curves, all heatmaps, integrity checks, measured series, source list with sha256 and last commit |

## Guarantees (enforced by `tests/test_observatory.py`)

- **No hand-typed numbers.** A number reaches a page only through `Ctx.num(derivation, **args)`; the derivation is a
  registered pure function of the loaded artefacts (`observatory/derive.py`). `site/provenance.json` records
  derivation, arguments, value, text and source files (sha256 + git state) for every number. Tests re-load the
  artefacts and re-execute every derivation; page text outside tracked spans must contain no measurement-like number.
- **Charts are generated from raw files by code.** Each chart's plotted data is written to `site/data/<id>.json`
  (+ CSV table view) with its derivation and sources; tests re-derive it. Each chart carries drill-down links: source
  file (and all files of the experiment), manifest (or, for legacy work, "none registered" + the team report), git
  commit of the source (or "excluded by .gitignore" / "uncommitted"), and the data JSON.
- **Labels copied from sources** (learner, stream, scope, manifest questions) are verified to occur in their file.
- **Planned panels** say "PLANNED — no data"; panels without artefacts say "no data yet — will be filled by ...".
- Concurrent writes by other agents: records whose inputs changed between build and test are skipped (at least half
  must verify); rebuild to refresh.

## Definitions (declared, shown on the pages)

- R[t,i]: score of task i after training through t (higher is better; X1's MSE is transformed to 1 − MSE/yvar).
  Cell states: not yet learned (legacy streams scored these zero-shot; value kept in the source), not evaluated (NaN
  or evaluator failure), retained, regression (forgetting > 0.02, DIRECTIVE §29 Level-3 threshold), intentional
  revision (PROTOCOL v1 `mask_revised`; no legacy source has one).
- Forgetting (PROTOCOL v1 §5 C): F = max(0, best earlier score of the task, including its just-learned score − current),
  statistics over old tasks; p95 only with ≥ 20 old tasks; oldest cohort = first 10% of tasks. The implementation is
  cross-checked against the independent evaluator's `metrics.json` (exact agreement on every completed cell, test
  `test_forgetting_matches_independent_evaluator`).
- Intervals: seed mean with two-sided Student-t 95% interval (only with ≥ 2 seeds); seeds are always drawn as dots.
- Growth: increments since the first measurement, log-log fit per seed (≥ 4 later points, R² ≥ 0.9 per seed); with
  ≥ 2 seeds the 95% interval of the exponent decides linear (inside [0.9, 1.1]) / sublinear / superlinear, otherwise
  inconclusive; constant resources are "constant".
- Integrity verdicts: pass/fail only from a source flag, a pre-registered criterion, or an identity between two
  fields of one record; "claimed" guarantees are separated from measured properties and unprotected ablations.
- Categories in the architecture comparison are an observatory display label (`adapters/families.py`), not a claim.

## Code map

`prov.py` (source registry, git state, derivation registry) · `model.py` · `metrics.py` · `adapters/` (`evalx` =
PROTOCOL v1, `legacy_r` = Round-1 R matrices, `legacy_other` = integrity/growth/mechanisms/revision, `repro`,
`families`) · `derive.py` · `svg.py` (theme-aware SVG; heatmaps are 1-pixel-per-cell PNGs for light and dark) ·
`html.py` · `views.py` · `build.py`. Data sources and what is not yet adapted: `SOURCES.md`.

## Known limitations

- Legacy Round-1 results were produced by the building teams without the independent evaluator; they are shown as
  measured but unverified. Several used privileged information (⚑ on the pages: oracle task id, oracle routing,
  context codes).
- `results/baselines_sanity/runs/` is excluded by the repository `.gitignore` (`runs/`): those raw files exist only in
  this working tree. The pages flag it.
- Not adapted yet: see `SOURCES.md` (ICL E3/E5-E8 summary rows, causal identification, several H1/H2/X1/X3 auxiliary
  studies, BENCH calibration cells, E-A1b raw rows).
- The generated `site/` is ~35 MB (mostly per-chart data JSON and provenance); commit it selectively or rebuild.
