# Snapshot test check before the first paid call (PREREG_neo_ab_dev §3)

- Run: 04:46–04:48 UTC, 2026-12-10, from `/home/user/swm_ext/p2_snapshots/neo/r2_806963498841`, AB venv, with
  `PYTHONPATH=<snapshot>/src`, over `tests/swm2/skills` and `experiments/p2/neo_ab/test_neo_ab.py`.
- Result: 118 passed, 46 skipped, 3 failed, 2 collection errors. All of them come from the snapshot location, not
  from the code:
  - The 2 collection errors (`review3_regressions`, `review4_elem_e2e`) import fixtures through
    `Path(__file__).parents[3] / "archaeology/raw/P2_skills_impl/..."`. That folder is not part of a snapshot, so
    `GMAIL_CODE` is empty and the module-level variant patch asserts. The skips have the same cause: fixture
    missing, skip.
  - The 3 NEO failures:
    - `test_launcher_refuses_and_runs` asserts that the snapshot's PREREG is still a draft, and it is now final.
    - `test_ledger_is_pinned` and `test_cost_model_scenarios_are_ordered` read the track's `results/` ledger,
      which a snapshot does not contain.
- The same source passed in the repository location at about 04:45 UTC: AB-venv swm2 suite 297 passed, 4 skipped,
  0 failed (Team NEO's and Team SW's runs). The snapshot's `swm2/skills` is HEAD 2443057.
