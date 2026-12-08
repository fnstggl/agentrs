# RES-F progress (workstream F: protected learning and routing; session 2)

Agent RES-F. CPU 51 only, one process at a time, 1 thread. Write scope: `src/clr/routing/`, `src/clr/protect/`,
`tests/test_routing.py`, `tests/test_protect.py`, `experiments/RES-F-*/`, `results/RES-F/`.
Covers all three parts of the brief: (1) routing = Component D, (2) constrained nonlinear learning = Component F,
(3) protected computations = Component E.

## Done
- 22:20 read preamble, README, DIRECTIVE Part 5 (§1-§36) and Part 6, RECOVERY, STATUS, kb/SCHEMA,
  theory/ROUTING_IMPOSSIBILITY.md, theory/FORGETTING_TAXONOMY.md, R2-PROT on H2/H3, R2-ROUTE on H3/X3, THEORY-R2
  (H2/H3/X3 rows, §7.5-7.8), evalx PROTOCOL/README/CHANGELOG, bench contract + E-B3/E-B5/E-B6, clr.verify,
  H3 proto (nsp.py, learners.py, exp_streams.py), X3 §2.
- 22:24-22:39 RES-F-H3BOTH registered + run (17 registered cells done: cig 3 seeds x 4 learners, perm s0 x 3, s1 x 2).
- Code (all new):
  - `src/clr/protect/closure.py` ClosureManifest / Verdict (value, config, code, protocol, env items; bitwise /
    tolerance-downgrade / refused); `bank.py` ImmutableBank, WriteMask, CommittedState (masks on COMMITTED state),
    TorchCommitGuard (AdamW decay, momentum, BN running stats cannot move protected entries);
    `guard.py` ProtectedComputation (fixed-shape evaluation protocol = batch invariance, fail-closed serve,
    checksummed save/load via clr.verify.save_state, out-of-band lineage ledger, fresh-process verification);
    `demo.py` read path with every §17 element; `constrained.py` TransactionalLearner (groups protected / shared /
    renewable silent-growth / sparse slot / routing; transactional step with full rollback of weights, Adam m/v/t,
    EMA copy, torch + numpy RNG; projection none|grad|disp|both; moments carry|reset|project; closed-form admissible
    head; §18 monitors); `learners.py` evalx factory.
  - `src/clr/routing/modules.py` NIG linear modules on fixed RFF (exact sufficient statistics, merge evidence);
    `routers.py` RoutedLearner with 11 routers (global, fixed, sparse, bayes, prederr, history, comp, unc, versioned,
    protected, oracle-diagnostic); persistent module uids, checksummable state, load_state_dict;
    `harness.py` evaluator-side prequential harness + §16 metrics; `leak.py` RI §6.3 leak detector.
  - tests: `tests/test_protect.py` 30 passed; `tests/test_routing.py` 16 passed (23:05 UTC, CPU 51).
- 23:08 manifests registered: RES-F-MOMENTS, RES-F-INTEGRITY, RES-F-ROUTE; RES-F-H3BOTH deviation (queue
  extension) recorded.

## Running
- Background chain `experiments/RES-F-ROUTE/chain.sh` (log `results/RES-F/chain.log`): H3BOTH extension ->
  MOMENTS -> INTEGRITY -> ROUTE (all resumable: re-run the chain or any step; finished cells have `.DONE`).

## State at hand-back (~23:01 UTC, run ended by the harness before the experiments finished)
- Chain still running in the background (nohup; pid of `experiments/RES-F-ROUTE/chain.sh`), writing to
  `results/RES-F/`. Nothing beyond the H3BOTH registered cells and the in-session smoke runs has been analysed.
- Registered and NOT yet run: RES-F-EB3 (`python -m clr.evalx.runner run experiments/RES-F-EB3/manifest.json
  --results results/RES-F/EB3`), RES-F-ROUTE-EVALX (same with its manifest, `--results results/RES-F/ROUTE-EVALX`).
  Smoke script for one EB3 cell (bypasses the registry, scratch output): see scratchpad `eb3_smoke.py` pattern
  (calls `clr.evalx.runner.run_cell`).
- New test `tests/test_routing.py::test_protected_routing_closure_fails_closed` written but NOT yet run.

## Next (for whoever resumes)
1. When `results/RES-F/chain.log` shows CHAIN_DONE: run the analysis scripts
   `experiments/RES-F-{H3BOTH,MOMENTS,ROUTE}/analyze.py` (each writes SUMMARY.md + summary.json); integrity results
   are in `results/RES-F/INTEGRITY/integrity.json`.
2. Run RES-F-EB3 then RES-F-ROUTE-EVALX (one process at a time), then `experiments/RES-F-EB3/analyze.py`.
3. Run the full tests (`tests/test_protect.py`, `tests/test_routing.py`).
4. Fill `KB_ENTRIES.md` from the SUMMARY files.
