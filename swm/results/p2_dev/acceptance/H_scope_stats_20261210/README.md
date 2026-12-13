# Toy-fake H with scope-local BM25 statistics ($0, 2026-12-10)

- The command for both runs: `acceptance.py H --env toy --llm fake`, working tree, `PYTHONPATH=src`.
  - `scope/` uses the new default, BM25 statistics over the entries eligible at the query scope
    (`swm2.knowledge.view.BM25_STATS_DEFAULT = "scope"`).
  - `global/` uses the old whole-repository statistics. It is the same code with the module default set to
    `"global"` by a wrapper. This run is for comparison only.
- Results:

| run | mean recall | per-probe recall | verdict |
|---|---|---|---|
| scope | **0.9418** | 0.941, 0.944, 0.941, 0.941, 0.941 | pass |
| global | 0.6275 | 0.588, 0.667, 0.647, 0.588, 0.647 | fail |

- Both runs have 131 small entries, 2,853 large entries, and score 1.0 for both small and large over 3 pairs.
- The global run reproduces the toy-H regression measured earlier (0.6275).
- The live H number, 0.743, is unchanged and not re-scored (see `PREREG_live_H2.md`).
- The raw `system_*` dirs are archived next to them as `.tar.gz` (knowledge repo excluded, bundle included) and are
  git-ignored.
- Knowledge benchmark: `results/p2_dev/knowledge_scope_stats/bench_20261210.json`.
