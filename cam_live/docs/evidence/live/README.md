# CAM Live run logs

CAM Live's own recorded logs, one directory per live run, kept across run transitions. The current run's logs are
exported every 30 minutes (supervisor program `camlive_logsync`, `cam_live/tools/export_live_logs.py`).

| run | directory | decisions |
|---|---|---|
| 8 | [run-08_discord-100-live-20261201T062427Z](run-08_discord-100-live-20261201T062427Z/README.md) | 263 |
| 9 | [run-09_discord-100-live-20261201T231705Z](run-09_discord-100-live-20261201T231705Z/README.md) | 108 |
| 10 | [run-10_discord-100-live-20261202T204943Z](run-10_discord-100-live-20261202T204943Z/README.md) | 80 |
| 11 | [run-11_discord-100-live-20261203T080614Z](run-11_discord-100-live-20261203T080614Z/README.md) | 60 |
| 12 | [run-12_discord-100-live-20261203T131540Z](run-12_discord-100-live-20261203T131540Z/README.md) | 36 |
| 13 | [run-13_discord-100-live-20261203T153055Z](run-13_discord-100-live-20261203T153055Z/README.md) | 72 |
| 14 | [run-14_discord-100-live-20261203T200151Z](run-14_discord-100-live-20261203T200151Z/README.md) | 60 |
| 15 | [run-15_discord-100-live-20261203T234638Z](run-15_discord-100-live-20261203T234638Z/README.md) | 36 |
| 16 | [run-16_discord-100-live-20261204T015910Z](run-16_discord-100-live-20261204T015910Z/README.md) | 36 |
| 17 | [run-17_discord-100-live-20261204T043153Z](run-17_discord-100-live-20261204T043153Z/README.md) | 36 |
| 18 | [run-18_discord-100-live-20261204T071323Z](run-18_discord-100-live-20261204T071323Z/README.md) | 36 |
| 19 | [run-19_discord-100-live-20261205T073710Z](run-19_discord-100-live-20261205T073710Z/README.md) | 72 |
| 20 | [run-20_discord-100-live-20261205T204716Z](run-20_discord-100-live-20261205T204716Z/README.md) | 110 |
| 21 | [run-21_discord-100-live-20261206T025356Z](run-21_discord-100-live-20261206T025356Z/README.md) | 26 |
| 22 | [run-22_discord-100-live-20261206T054034Z](run-22_discord-100-live-20261206T054034Z/README.md) | 193 |

Earlier evidence in this folder (not exported by this tool): [planning_20261128](planning_20261128), [planning_20261129](planning_20261129).

Each run directory holds `decisions/`, `events/`, `learning_updates/`, `meta_updates/`, `predictions/`,
`obstacles/` (and `experiments/` when a run writes one) as JSON Lines split into parts of at most 900 kB, a
`README.md` with a decision index and a `manifest.json` (line ranges, sizes, sha256 of every part).

**What was removed.** The runtime already writes its logs with addresses and credentials redacted
(`[REDACTED:...]`) and Discord members as pseudonyms (`member:<hash>`). The export additionally replaces the literal
values of the instance's credentials and of every value in the runs' credential vaults (account passwords, stored
verification codes), token shapes, e-mail addresses and non-local IPv4 addresses; counts per rule are in each
`manifest.json`. Nothing else is changed: no line is added, dropped or rewritten otherwise, and no reasoning is
generated for the export.
