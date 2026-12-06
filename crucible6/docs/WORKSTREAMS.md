# Crucible 6.0 workstreams

The technical lead owns contracts (`config.py`, `schema.py`, `rng.py`, `docs/INTERFACE_CONTRACTS.md`,
`docs/ARCHITECTURE.md`), integration into `feat/crucible-6-universe`, and milestone verification. Each workstream
works in its own git worktree on branch `c6/<ws>`, touches only its owned paths, commits often, and pushes its
branch (`git push origin c6/<ws>`) at every coherent step. The lead merges into `feat/crucible-6-universe` only after
running the tests independently. Status records: `crucible6/docs/status/<ws>.json` (owned by the workstream).

Rule learned from Crucible 5: no workstream may report a capability that has no executable test or experiment at a
recorded commit; "passed" without an integrated run on the milestone branch does not count.

## M1 assignments (active)

| WS | Scope for M1 | Owned paths | Depends on |
|---|---|---|---|
| A | C5 regression baseline on the recovered branch; reproducible env (venv, datasets, weights) | `crucible/docs/v5/evidence/recovered/`, `crucible6/docs/REPRODUCIBILITY.md` (env section) | provisioned venv |
| CD | generator (chemistry, terrain, sources, admission) + reference backend + invariant tests | `crucible6/src/crucible6/{gen,ref}/`, `crucible6/tests/test_{gen,ref}_*.py` | contracts |
| M | batched JAX backend, bit-equivalence suite vs reference, throughput profiling | `crucible6/src/crucible6/jaxb/`, `crucible6/tests/test_jaxb_*.py`, `crucible6/bench/` | contracts; CD's ref for equivalence |
| B | kernel: canonical serialisation, run store, checkpoint/replay/fork, trace levels, learner checkpoints | `crucible6/src/crucible6/kernel/`, `crucible6/tests/test_kernel_*.py` | contracts; ref (replay) |
| EL | experience interface (observe, signals, VecEnv) + Track A learners (random, frozen, recurrent PPO) + L1 experiment | `crucible6/src/crucible6/{env,learn}/`, `crucible6/tests/test_{env,learn}_*.py`, `crucible6/scripts/` | contracts; jaxb (fast path), ref (tests) |
| N | experiment registry tooling, statistics, L1 protocol review, acceptance runner for E1/E2/E6/E10/E12/L1 | `crucible6/src/crucible6/evalx/`, `crucible6/tests/test_evalx_*.py` | EL, B |
| O | (a) fix the C5 source-readable learner jail on the recovered branch; (b) C6 isolation design + learner-process prototype | `crucible/src/crucible/sandbox/learnerhost.py` (+ tests) on `c6/o-legacy`; `crucible6/src/crucible6/iso/` | none |
| R | independent skeptical reviewer for each M1 claim (no owned code) | `crucible6/docs/reviews/` | everything |

Later milestones add F (artifacts, computation), G (populations, communication), H (formal maths), I (science
interface), J (exchange/social), K (open-ended generation) per MASTER_SPEC Part 21, each starting only after the
shared primitives it builds on are merged and stable.
