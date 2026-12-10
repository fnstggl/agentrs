# I1 progress log (radical architect, MDL / program-induction vantage)

Brief: design a lifelong learner whose capabilities compound. Reason independently: read only
`AGENT_PREAMBLE.md` and this folder. CPU 103 only, one thread, runs of 10 minutes or less.

## Status

- [x] Read `AGENT_PREAMBLE.md` (hard rules). No other research file was read.
- [x] Bitboard grid DSL with a numpy-reference test: `grids.py`, `test_grids.py` (16 primitives pass).
- [x] Toy: `toy_libra.py`. Methods: frozen, prior, macro (OOPS-like), libra_syn, libra (semantic MDL), libra_c
      (semantic MDL + reuse-weighted cache), and frozen + perfect raw memory with ORACLE retrieval
      (rawmem_eq / rawmem_inf).
- [x] Non-oracle raw-memory baseline: `rawmem_sim.py` (similarity retrieval).
- [x] Main batch: `run_batch.sh`, 5 seeds × p_noise ∈ {0.5, 1.0}, plus adversarial flat / nocurr / shuffled streams
      × 3 seeds. Results go to `results/main`, `results/adv`, `results/rawsim`.
- [x] `PROPOSAL_I1.md` (A = LIBRA, B = EGG), `FAILED.md`.
- [x] `RESULTS.md` written from `python analyze.py results/main results/rawsim`, `results/adv` and `results/guard`.
      Saved analysis output: `logs/analysis_{main,adv,guard}.txt`.
- [x] Guarded variants (`libra_cg`, `macro_g`): `run_guard.sh` → `results/guard`.
- [x] `PROPOSED_REGISTRY_EDITS.md`.

## State: COMPLETE (session 1)

The next experiment is in RESULTS.md §8 and the final report: a generator ≠ learner DSL, depth 1-5, solve rate vs
per-decision compute curves against non-oracle and oracle raw memory.

## How to resume

1. `bash run_batch.sh > logs/batchN.log 2>&1 &` and record the PID in `logs/`.
2. `python analyze.py results/main results/rawsim`
3. `python analyze.py results/adv`

## Notes

- **LOG.jsonl:** the brief forbids reading other `dni/` files, including `dni/lab/record.py`. Runs are therefore
  described in `RESULTS.md` (run ids = result file names) for the coordinator to import. Nothing was written
  outside `dni/teams/I1/`.
- **PIDs I started:** 114670, 114674 (batch1), 116285 (rawsim dev), 118542 (rawsim batch), 119940 (seed-2
  rerun), 139210 (guard batch). All have exited; the python children were pinned to CPU 103.
