# c6-cl-demo-1: WS-CL engineering demo (ENGINEERING EVIDENCE ONLY)

Declared in docs/CONTINUAL_PROTOCOL.md section 13 before it ran. This demo shows that the continual pipeline works on
real harness runs and that the Observatory figures G03, G04, G06 and G07 fill from its records. **It is not
evidence about any learner and never qualifies for any claim.** DEVELOPMENT data. Public development seeds, tag
`cl/v1`.

## Run

| item | value |
|---|---|
| code | stream runs at aea70df5f (clean tree); analysis and report at d6fd46f7c |
| learner | recurrent PPO (`RecurrentPPO`, `benchmarks.runner.L1_PPO`), seeds 0, 1 |
| stream | A-intake, A-ignition, A-mixing. Williams orders: r0 = intake > ignition > mixing; r1 = ignition > mixing > intake |
| phase budget B | 1e5 real transitions. Checkpoints at 0, about 4.1e3 (serves the 1e3 and 3e3 targets), 1.2e4, 3.2e4, 1.02e5 |
| conditions | continual, fresh, weight_only (run); frozen_weights (derived) |
| worlds | 64 training worlds per phase; E_acq 32 val worlds; E_ret 16 test-same worlds; E = 4 episodes, T = 256; signal `intake` |
| lane | CPUs 28-29,84-85, 4 threads; 2026-12-09 00:19-02:00Z |
| cost | 36 phase runs, 1.55 h wall, 3.59 CPU-h (2.47 of it is checkpoint evaluation); D3 confirmations 6 x about 1 min; disk 177 MB |
| raw | `/workspace/crucible6-runs/cl/demo-1/` (sha256 in MANIFEST.sha256) |

## What it shows (pipeline, not learning)

* All 12 units (2 replicates x 2 seeds x 3 conditions) completed their 3 phases.
* Lifetime accounting is exact in every unit (`summary.json` lifetime_accounting: all ok):
  * continual and weight_only: lifetime = the sum of the phase incrementals;
  * fresh: lifetime = the phase's own incremental;
  * stream total = the sum of the incrementals.
* Every condition's phase 1 is bit-identical across conditions (determinism: 4 of 4 (stream, seed) groups identical).
* CRIT-B was never met. Every acquisition is right-censored, in all 48 unit x capability outcomes, frozen_weights
  included. All 540 retention cells are `unacquired`. Forward transfer is reported as NOT ESTIMABLE for every
  capability and position, never as 1.
* This matches WS-EXP Phase 2: recurrent PPO stays at chance on Family A up to 1e7 transitions under `intake`.
* CRIT-D3 at every phase-final checkpoint (continual, 2 seeds): REJECTED on reproducibility in all 6 cases.
* G03, G04, G06 and G07 render as MEASURED from these records (`figures/`). G04 shows "not estimable" panels.

The files here are copies: `summary.json`, `acquisition.csv` and `retention_matrix.csv` from `continual.analysis`,
plus the four Observatory figures.
