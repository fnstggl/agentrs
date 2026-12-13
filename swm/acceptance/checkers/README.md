# Acceptance checkers

`manifest.json` holds the 60 locked requirements; `checkers/attach.py` is the only place that says which checker
decides which (requirement, dimension) cell, and `run_checkers.py` computes every status from exit codes.

    python3 acceptance/checkers/attach.py     # rewrite the `checkers` / `note` fields (titles and dims are asserted unchanged)
    python3 acceptance/run_checkers.py        # about 25 minutes on the macOS host; writes results/latest.json

Exit codes: 0 PASS, 77 BLOCKED (cannot run here, or registered and deliberately not run), 78 evidence not produced
yet (reported UNVERIFIED), anything else FAIL. Within a cell: FAIL > BLOCKED > UNVERIFIED > PASS.

* `pt.py` runs existing pytest targets (one process per test directory), with provider keys removed and a throwaway
  ledger. A target in which ANY test was skipped is BLOCKED, not PASS (the skip reasons are in the recorded tail),
  unless `--allow-skips`. `--vm` targets need the Colima VM and run only with `SWM_ACCEPT_VM=1`.
* `res.py <name>` reads committed result files only and prints the numbers it judged and their limits.

What a PASS means here, per dimension, is defined at the top of `attach.py`. The mapping is coarse (whole test
files). The checkers themselves have not been mutation-tested (VR-1 is UNVERIFIED for that reason).
