# SWM3 status (written 2026-12-12 ~11:00 UTC)

Resume point for the SWM3 work. Authoritative details are in the files named here; numbers are from committed results.

## Branches and worktrees
- `swm3/main` (worktree `agentrs-swm3`): all SWM3 code. Baseline tag `swm3-baseline-20261212` (= 8da0ac526 on
  `claude/laughing-fermat-i2q85b`).
- `swm3/diag` (worktree `agentrs-swm3-diag`): baseline code + `experiments/swm3/diag.py`; diagnostic D1/D1b.
- `swm3/d3` (worktree `agentrs-swm3-d3`): D2 snapshot + the three D3 changes; follow-up D3.
- Detached snapshots `agentrs-swm3-run`, `-run2`, `-run3`, `-run4`: code the D2 runs executed (do not edit).

## Decisions by the user (2026-12-12)
- ServeLearnBench is the PRIMARY benchmark; AutomationBench is secondary.
- Top priority: skills must do real work. Then: what the learner writes (generic, reusable) and when it reaches
  the agent (task start). Further audit rounds, predictor and consolidation polish are paused.
- Reserved SLB scenarios (banking_l3, retail_l2, retail_l3, pitch_l1–l3) stay sealed until the configuration is
  frozen; then one pre-registered final run. Develop on banking_l1, banking_l2, retail_l1 only.

## Live results so far (all pre-registered; see the PREREG.md / RESULTS.md beside each)
- D1/D1b (`agentrs-swm3-diag/swm/results/swm3/diag1*`): the earlier round-1 store beats fresh at 20 turns
  (+0.151 [+0.046, +0.263]) and at 50 turns (+0.083 [+0.004, +0.166]); the A-R5 store does not.
- D2 (`results/swm3/dev2/`): AutomationBench, 35 held-out tasks x 2 reps. plain 0.733, notes 0.826, fresh 0.786,
  new learned store 0.734, Opus-built 0.749, earlier store via the new controller 0.823. Learned > fresh / plain
  NOT supported; notes beats the new store (−0.091 [−0.172, −0.020]). Diagnosis tables in `dev2/diagnosis/`.
- D3 (`agentrs-swm3-d3/swm/results/swm3/dev3/`): same store, selection fix + procedure channel off + principles
  preamble → 0.818 (level with notes 0.826); scaling rule not met; efficiency advantage lost.
- Skills live (`results/swm3/slb/p3x_slb_skills_*`): ServeLearnBench banking_l1 window 0. Skills learned
  automatically and executed with verified postconditions in 46/84 serving and 25/41 test tasks (run c). Own
  actions per test task 6.71 vs 7.59 without skills; total actions and prompt tokens went UP (skills are thin).

## In progress when this was written
- "Thick skills" (gather / act skills, read-only admission path, sub-family units): an agent is editing
  `src/swm2/skills/**` in the `agentrs-swm3` working tree (uncommitted), with a pre-registered live run to follow
  (`results/swm3/slb/p3x_slb_thick_PREREG.md`).

## Verification state
- Acceptance manifest: `acceptance/` (60 locked requirements; checkers not yet registered — statuses there are
  still UNVERIFIED and must be filled from checker runs, not from this file).
- Independent audits: round 1 (`tests/swm2/audit`, `results/swm3/audit`) and round 2 (`tests/swm2/audit2`,
  `results/swm3/audit2`); all 820 reproducer/pass tests pass on macOS at 9f333c81c (11 VM-only skipped). No third
  round has been run on the repairs or on the skills pipeline.
- Linux sandbox: Colima VM, `scripts/vm/` (bootstrap, run, test, README); self-test 25 properties.

## How to run (macOS host)
- Tests: `cd swm && PYTHONPATH=src <main>/swm/ext/AutomationBench/.venv/bin/python -m pytest <dir> -q` (run test
  directories separately). VM: `scripts/vm/run.sh <cmd>`; SLB venv via `SWM_VM_VENV=~/swm/slb-venv`.
- Live runs go through `experiments/swm3/vm_live.sh` (AutomationBench) or `experiments/swm3/slb/vm_slb.sh` (SLB);
  one shared ledger `<main>/swm/results/cost_ledger.jsonl`; API keys are forwarded from the environment, never on
  a command line. An episode whose executor call failed is an infrastructure failure and is re-run.

## Spend (ledger, 2026-12-12 ~11:00 UTC)
DeepSeek about $61 of the $87.35 cap. Anthropic $8.00 (Opus-as-builder arm; $2.78 of it was an invalid first run).

## Known open problems
- The new architecture has not beaten the notes baseline anywhere yet.
- Skills do not yet reduce the agent's own actions materially or its token use.
- The ds-flash learner runs out of turns in most tasks; the `[outcome]` hygiene rule refuses many valid writes.
- Trigger procedures are a separate channel outside the controller's budget (off in the D3 arms).
- The interpreter backend has no OS isolation; use `interp-proc` on macOS or nsbox in the VM for live runs.
