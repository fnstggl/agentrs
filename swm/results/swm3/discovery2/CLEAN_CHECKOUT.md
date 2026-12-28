# Clean checkout

Commit `989466a96eb7` cloned into an empty folder on 2026-12-28 13:10 UTC; same machine, same Python packages.


Repeated from nothing, without any archived file:

| Job | Runs | Largest difference to the archived record | Seconds |
|---|---|---|---|
| G.build.train | yes | 0 | 169.7 |
| G.build.fresh | yes | 0 | 11.4 |
| G.build.dev | yes | 0 | 17.6 |
| E4.train.gp_raw | yes | 0 | 1.5 |
| E4.test.gp_raw | yes | 0.0 | 137.2 |
| E8.identity | yes | 0.0 | 1.0 |
| A0.prefixes | yes | 0.0 | 1.4 |
- quick tests: exit 0, 42 passed, 3 skipped, 1 warning in 28.61s

- archive: 3875 files, 0 with another hash; 30 large packs from the second archive
- audit in the clone: exit 0 (working copy: 0); verdicts of all 18 conclusions and states of all 20 experiments identical
- SECOND.json, computed again from the archived records: identical
- ENCOUNTERS.json, computed again from the archived records: identical
- BRIDGE.json, computed again from the archived records: identical
- CROWD.json, computed again from the archived records: identical
- ARRANGEMENTS.json, computed again from the archived records: identical

Result: passed.
