# OBSERVATORY progress (session 2)

Agent: OBSERVATORY (lane CPU 54). Write scope: observatory/, tests/test_observatory.py.

## Done
- ~22:10 UTC read preamble, README, DIRECTIVE Parts 5-6, RECOVERY, STATUS, kb/SCHEMA, evalx/PROTOCOL.md.
- Inventory of legacy artefacts -> observatory/SOURCES.md (what each file family contains, what is adapted).
- Code: prov.py (sha256 + git state incl. .gitignore-excluded files; derivation registry), model.py, metrics.py
  (cell status / forgetting per PROTOCOL v1 §5 C, row stats, CI, Pareto, growth rule), adapters/ (PROTOCOL v1 runner
  layout; legacy R matrices: IMPL-N, H3, H2, worlds, X1, X2, H1; legacy integrity/growth/mechanism/revision; repro
  index), derive.py (all registered derivations), svg.py (themeable SVG charts, PNG-in-SVG heatmaps), html.py,
  views.py (all §31 views + per-experiment pages), build.py.
- tests/test_observatory.py: 14 tests pass (~36 s, CPU 54): build runs; every number span and every chart's data is
  re-derived from a fresh load of the artefacts (records whose inputs changed during the run are skipped; >= 50% must
  be verified); no measurement-like number outside tracked spans; labels occur in their source; drill-down links
  resolve; planned/no-data panels labelled; cell-status reference loop; growth rule; PROTOCOL v1 adapter fixture.
- PROTOCOL v1 artefacts ingested as soon as they appeared (results/EVALX-VALIDATION): evaluator metrics table,
  fresh-process / canary / batch-invariance checks, sealed-seed cells labelled by their cell name.

- README.md, KB_ENTRIES.md written; observatory/site/ built (77 pages, ~1,245 charts, ~11k provenance-tracked numbers,
  ~33 MB). tests/test_observatory.py: 15 passed (incl. exact agreement of the observatory's metric C with the
  independent evaluator on all completed EVALX-VALIDATION cells).
- Integrity verdicts split into claimed guarantees vs measured properties / unprotected ablations; the only claimed
  failures are 7 ICL-E1 rows (literal-threshold variants and float32 null-safe) exceeding ICL-IMPL's derived bound.

## Running
- nothing in background.

## Next / open
- Not adapted yet (listed in SOURCES.md): ICL E3/E5-E8 summary rows, worlds ident, X3 events/stress, H1 E1-E3/E9,
  H2 saturation/drift, X1 exp3/long, BENCH calibration cells, E-A1b raw rows.
