# Clean checkout

Commit `a17e4017756c` cloned into an empty folder on 2026-12-27 05:22 UTC; same machine, same Python packages.

- quick tests: exit 1, 1 failed, 40 passed, 3 skipped, 1 warning in 15.26s

Repeated from nothing, without any archived file:

| Job | Runs | Largest difference to the archived record | Seconds |
|---|---|---|---|
| G.build.fresh | NO:             ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/claude-0/s/491505468972/scratchpad/clone/swm/results/swm3/discovery2/artifacts/g_fresh.pkl'

 | KeyError('result') | 11.2 |
| G.build.dev | NO:               ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/claude-0/s/491505468972/scratchpad/clone/swm/results/swm3/discovery2/artifacts/g_dev.pkl'

 | KeyError('result') | 17.2 |
| E4.train.gp_raw | NO:          ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/claude-0/s/491505468972/scratchpad/clone/swm/results/swm3/discovery2/artifacts/P_E4.gp_raw.pkl'

 | KeyError('result') | 1.1 |
| E4.test.gp_raw | NO: waiting for ['E4.train.gp_raw', 'G.build.fresh', 'G.build.dev']
 | FileNotFoundError(2, 'No such file or directory') | 0.1 |
| E8.identity | NO: waiting for ['G.build.train', 'G.build.fresh', 'G.build.dev']
 | FileNotFoundError(2, 'No such file or directory') | 0.1 |
| A0.prefixes | yes | 0.0 | 1.2 |

- archive: 353 files, 0 with another hash; 8 large packs left out
- audit in the clone: exit 2 (working copy: 1); verdicts of all 18 conclusions and states of all 20 experiments DIFFERENT

Result: NOT passed.
