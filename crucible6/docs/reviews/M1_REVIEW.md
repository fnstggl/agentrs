# Crucible 6.0 — M1 independent skeptical review (workstream R)

Reviewed: `feat/crucible-6-universe` at `95f6d522f` (L1 registry entry on top of `a2c346d3e`), worktree branch `c6/r`.
Reviewer: workstream R (independent; owns only `crucible6/docs/reviews/` and the new `crucible6/tests/test_review_*.py`).
Date: 2026-12-06. Method: read the code against MASTER_SPEC (Parts 4-7, 15-20, 25), INTERFACE_CONTRACTS v1.1,
ARCHITECTURE, DECISION_LOG and the L1 registry entry; ran the existing suite; wrote adversarial tests and analysis
scripts; re-measured performance. No status file or completion report was taken as evidence.

Environment: `/workspace/venvs/crucible/bin/python`, `PYTHONPATH=src`, `CUDA_VISIBLE_DEVICES=""`, no GPU. CPUs: 72-87
as first assigned, then (after the coordinator's refinement that 56-79 are hyperthread siblings of the live-CAM
cores) only 96-103. The registered L1 run, its directories and the sealed salt were not touched or read.

Evidence: new tests `crucible6/tests/test_review_{equivalence,kernel,l1_protocol,gen_novelty}.py` (14 pass, 11 strict
xfail = documented defects that turn into failures once fixed); scripts and raw outputs in
`crucible6/docs/reviews/m1_evidence/`. Baseline: the existing suite gives **169 passed, 5 skipped** (9 min).

---------------------------------------------------------------------------------------------------------------------

## Findings ranked by severity

### CRITICAL

#### R-L1-1  The co-primary "energy acquired" metric can be maxed out with zero net energy acquisition, so the L1 decision rule can PASS for a policy that acquires nothing

*Claim under test* (registry `metrics.co_primary.ep_energy_in`): "sum over the agent's ticks of max(0,
agent_last_denergy); only agent-catalysed reactions can raise an agent's energy, so this cannot be increased by
inaction". True as stated, but it is a **gross** flow: every reaction's reverse is in the candidate set
(`gen/chemistry.py:103-117`, asserted by `test_gen_structure.py::test_reaction_set_contains_reverse_pairs_and_all_shapes`),
and REACT applies the first applicable reaction to the carry (`ref/step.py:147-167`). Carrying A+B and pressing REACT
repeatedly alternates A+B -> C (+d) and C -> A+B (-d): ep_energy_in grows by d-2 every second tick while the net is
exactly -2 per tick.

Evidence:
* `m1_evidence/l1_laws.py` on the 512 L1 training worlds (read-only from the shared pool cache): **493/512 worlds
  (96%) have a REACT-only cycle reachable from <= 2 units of species present at t=0**; gross per-tick gain
  quantiles [0.5, 12.5, 22.5, 31.5, 72], net per tick **-2.0 in every case** (cycle length 2 in 470 worlds).
* `m1_evidence/l1_reflex.py` runs the exact L1 evaluation pipeline (`VecEnv` jax backend, `make_evaluator`,
  `per_world`, `paired_bootstrap`) on 128 training worlds x 2 episodes with an **unprivileged reflex** that reads
  only the observation ("if carrying: REACT; elif the front cell holds matter: GRASP it; else 50% random
  move/turn, 50% WAIT"):

  | policy | ep_len | ep_energy_in | ep_energy_net | ep_return |
  |---|---|---|---|---|
  | random | 129.6 | 1.89 | -300 | -18.75 |
  | WAIT-only | 300.0 | 0 | -300 | -18.75 |
  | **react_spam reflex** | **155.9** | **222.4** | **-300 (100% of worlds)** | -18.75 |

  react_spam - random: energy_in +220.5, 95% CI [157.6, 291.2]; ep_len +26.3, CI [25.2, 27.5]; one-sided p = 1e-4 for
  both. The frozen control is a near-uniform policy (head gain 0.01; pilot numbers frozen 129.35 / random 129.11),
  so all four registered tests would pass. The reflex dies in every world and its viability return equals random's.
* Unit test: `test_review_l1_protocol.py::test_react_spam_on_a_reversible_pair_inflates_energy_in` (ep_energy_in =
  1275 while net chemical gain = 19, dies at tick ~150); strict xfail
  `test_energy_acquired_metric_is_bounded_by_net_chemical_gain`.
* The other co-primary (survival vs random/frozen) is satisfied by inaction alone (WAIT-only +170 ticks), so the
  conjunction effectively rests on the gameable metric. The viability signal is not fooled (net), which is why the
  PPO learner is not *pushed* toward cycling; the problem is the evaluation rule, which cannot tell genuine
  acquisition from churn or from a learned "REACT whenever carrying" habit.

*Proposed fix (record as a registry amendment BEFORE the sealed evaluation is read; the run is in progress and no
sealed result exists yet):* (1) replace ep_energy_in by **net chemical energy acquired** per agent-episode =
sum of `rx_delta_e` of the agent's applied reactions (signed; = Delta energy + costs paid + cap excess), computed
evaluator-side in `VecEnv` (it cannot be reconstructed exactly from the current npz files, but the saved
`learner.msgpack` checkpoints can be re-evaluated cheaply, no retraining needed); (2) gate survival against the
WAIT-only diagnostic, e.g. fraction of agent-episodes alive beyond E0/basal = 300 ticks, which is impossible without
net acquisition and *is* computable from the existing per-episode `ep_len`; (3) report `rx_agent_count` per reaction
and reaction-pair cycling; (4) preregister a minimum effect size (e.g. a stated fraction of the Track D controller's
net acquisition), not just "> 0".

#### R-L1-3  The "sealed" L1 evaluation set is stored in plaintext in a shared, world-readable cache

* `scripts/l1_run.py:186,206` computes the sealed seeds **inside the training process** and builds the sealed pool
  with `cache_dir=a.pool_cache` (default `/workspace/crucible6-runs/pools`); `env/pool.py:119-128` writes
  `pool-<key>.json` (with `seeds_requested`, `seeds_used`) and `.npz` (full params + initial states) with default
  permissions. `l1_run.py:209` also writes `pools/eval_pool.json` (with seeds) into the run directory.
* Check that prints no seeds (commitment comparison only): `/workspace/crucible6-runs/pools/pool-a80a7098e9177f03e3436589.json`
  -> `n=128 top_bit_all=True SEALED_COMMITMENT_MATCH=True mode=664`, written 04:26:43, 4.6 min after registration
  (04:22:05). The public commitment in the registry makes the file trivially identifiable.
* The registry contradicts itself about the holder: "salt held by the orchestrator in $CRUCIBLE6_L1_EVAL_SALT" vs
  "sealed_salt_holder: evaluator role (D6-13) ... only the sha256 commitment is public". In practice the training
  process holds the salt in its environment and the sealed worlds in memory during all of training.
* Strict xfail: `test_review_l1_protocol.py::test_cached_pool_does_not_publish_its_seeds`.
* No evidence that the running PPO learner read anything (its code paths take only obs/reward/done/valid), so this
  is not evidence of contamination of the current training; it does mean "sealed" can no longer be asserted for
  any process on this host from 04:26 on (other agents and future pilots/hyperparameter searches included).

*Fix:* orchestrator/evaluator moves the two cache files and `eval_pool.json` into the evaluator's 0700 directory now
(I did not touch them); never cache sealed pools in shared caches (`cache_dir=None` or an evaluator-private dir with
0600 files); write only the commitment and admission summaries without seeds; run sealed evaluation in a separate
evaluator process that receives trained checkpoints after training; decide and record whether L1 needs a fresh
sealed set (I recommend minting one, since access cannot be audited).

### HIGH

#### R-L1-2  The decision rule is weak against its controls and ignores training-seed variance
* Thresholds are "CI lower bound > 0" against two controls that are both ~uniform random; there is no effect-size
  floor and no gating comparison with WAIT-only (registry: "not a gating control"). Pilot 2b (1 seed: survival 201,
  energy acquired 1.92 vs random 1.09, i.e. < 1% of E0 and 0.2% of the Track D controller's 1172) would plausibly
  pass with 5 seeds.
* `l1_analyze.py:51-58` averages each world over the 5 learner seeds and bootstraps over worlds only: the CI is
  conditional on these 5 training runs and says nothing about the training procedure; one or two good seeds can
  carry a PASS. The hierarchical bootstrap exists but is "robustness, not gating".
* *Fix:* gate on the hierarchical bootstrap (seeds x worlds) or require >= 4/5 seeds individually positive; add
  WAIT-only as a gating control for survival; preregister minimum effects (with R-L1-1's net metric).

#### R-E6-1  E6 "structural novelty" is a fingerprint artefact; the generator is a fixed rule schema
`m1_evidence/e6.py` / `e6_out.json` (500 default-budget reference worlds, 200 per comparison set):
* Rewrite-shape vocabulary (coefficient pattern of each side, catalysed or not): **14 shapes under the default
  budget, 14 under the E6 OOD budget, zero OOD-only shapes** (`test_review_gen_novelty.py::test_ood_budget_adds_no_new_rewrite_shape`).
* No in-distribution control: the E6 "simple fingerprint" calls **95/200 fresh seeds of the same default budget**
  unseen (61/100 in the test; strict xfail `test_e6_fingerprint_rarely_calls_in_distribution_worlds_novel`). For the
  OOD budget it is 200/200 by construction (K=10 vs 6 enters the fingerprint).
* "Never-seen reaction motif" comes from composition sizes 4-5, impossible when max_atoms_per_species=3 (control: 0).
* WL topology incl. isolated species: same-budget control 131/196 "unseen". Restricted to species that react,
  OOD worlds are *less* novel (78/158 = 49%) than fresh same-budget worlds (131/196 = 67%); with equal K
  (NA5 M5 K6) only 2/40.
* Mechanistically every budget is the same law form (<= 2 units -> <= 2 units rewrite, heat threshold, <= 1
  catalyst, heat exchange; agents bypass activation). MASTER_SPEC Part 6's "typed, bounded law-expression language
  ... conditional behaviour, state transitions, local field interactions" does not exist yet; per Part 6 and Part 25
  this is "a slightly larger fixed menu" plus parametric relabelling.
* *Fix:* E6 criteria must include an in-distribution control and a held-out-structure statistic on which fresh
  same-budget worlds score ~0; genuine structural OOD needs new rule forms (the law-expression language). Do not mark
  E6 from the current tests.

#### R-PROC-1  M1 acceptance criteria are not registered
`ACCEPTANCE_MANIFEST.json`: E1, E2, E6, E12 and L1 all have `"criteria": null`, status NOT_STARTED, while
`PROGRESS.json` lists them as M1 deliverables "with evidence in tests". Any acceptance claim made now would be
post hoc. *Fix:* register criteria (with controls, e.g. R-E6-1) before declaring any of them.

### MEDIUM

#### R-K-4  The learning pipeline does not use the kernel's E1/E12 machinery
`l1_run.py` / `learn/train.py`: no periodic learner checkpoint (params, optimiser, RNG, env state), no recorded action
logs, no replay of training or evaluation episodes; an interruption restarts a seed from scratch. E1/E12 are shown
only for the kernel runner with dummy/stateless policies (`kernel/testing.py`). *Fix:* FusedTrainer checkpoint +
resume through `RunStore` (learner blob beside the env state), and record evaluation episodes at trace level 1.

#### R-SCI-1  REACT = "first applicable reaction in index order", agents bypass activation
`l1_laws_out.json`: 250/1421 (17.6%) of the admitted "observable" exothermic reactions are pre-empted by an earlier
reaction for their minimal carry (1/512 worlds has none selectable; admission (d)/(e) does not check this, a known
limitation in `status/CD.json`). 996/1421 (70%) need >= 2 distinct carried species or a carried catalyst; 181/512
worlds have only such reactions; 329/512 have a single-species, uncatalysed, directly graspable loop. The hidden index
order is an authored priority, and with reverse pairs present a learned "REACT when carrying" habit loses energy
right after every gain. *Fix:* admission must check selectability; consider a REACT that is selective by physical
means (e.g. targeting a carried species), and document REACT as an authored metabolism affordance (Part 25).

#### R-PERF-1  `chunk="auto"` default halves single-device throughput; its speedup claim cites uncommitted evidence
Re-measured on CPUs 96-103 (`m1_evidence/bench_review_b64.json`, `bench_review_b1024.json`), default 32x32:
| B | mode | chunk none | chunk auto |
|---|---|---|---|
| 64 | d1_c8 | 10,205 | 6,922 (0.68x) |
| 64 | d8_c8 | 50,678 | 50,401 |
| 1024 | d1_c8 | 12,812 | **6,535 (0.51x)** |
| 1024 | d8_c8 | 31,878 | 51,252 (1.61x) |

The commit message / `_chunk_size` docstring ("measured 2-2.6x faster at large B (bench/results)") cite
`bench/results`, whose only file is the unchunked run. `VecEnv` uses the default. Also the bench claims "agents
given 100,000 energy so every agent slot acts every tick", but REACT caps energy at 2,000, and rows with B=1/16 end
with `alive_fraction_at_end: 0.0` (incl. the d16 B=16 row), so their "agent decisions/s" count dead slots.
*Fix:* commit the chunk measurements, pick the chunk per device mode, raise `agent_energy_cap` in the bench.

#### R-EQ-1  Bit-equivalence fails at the int32 boundary (contract 3.3 says "any params/state of the schema")
Strict xfails in `test_review_equivalence.py`: exothermic REACT with energy near 2^31 (cap 2^31-1), REACT with a
schema-valid energy above the cap, heat + sun + upkeep transiently above 2^31 (ref's int64 result is back in range,
jaxb wraps: ref 2,113,929,218 vs jaxb -2,113,929,214), spontaneous `heat + de >= 0` near 2^31. jaxb keeps agent energy
and heat in int32 (`jaxb/core.py:131,167,188,239`). Unreachable from admitted default worlds (energy <= 2000, heat
bounded), hence medium/low, but the contract overclaims. *Fix:* define the valid state domain (fields <= 2^30, energy
<= cap <= 2^30, alive in {0,1}, dir in 0..3, positions in bounds on non-rock) and validate it at kernel load, VecEnv
and admission; or use int64 for those sums in jaxb.

### LOW

* **R-EQ-2** `agent_alive = 2`: ref tests `== 1`, jaxb `!= 0` -> divergence; `dir = 4` or an out-of-bounds position:
  ref raises, jaxb silently clamps (tests in `test_review_equivalence.py`). Covered by the domain fix above.
* **R-K-1** `RunStore.init` checks for an existing manifest before taking the lock (`kernel/store.py:403-407`): a
  racing init overwrites a finished run's manifest (strict xfail, deterministic interleaving). *Fix:* re-check after
  `_lock()`, or create the manifest with `O_EXCL`.
* **R-K-2** `_put_blob` skips an existing blob without verifying it (`store.py:433-438`): re-checkpointing never
  repairs a torn/bit-rotted blob (strict xfail). *Fix:* verify size+hash of an existing blob, rewrite if wrong.
* **R-K-3** A parent's `resume()` fallback (latest checkpoint's learner blob unreadable) abandons committed chunks a
  fork depends on; the child's world history is lost (strict xfail). *Fix:* never move chunks below any child's fork
  tick (`forks/*.json`), or fall back without abandoning world history when only the learner blob is bad.
* `WorldConfig` has no validation: e.g. `cond_shift < 6` (g <= 16, 4 edges) or a small `mobility_shift` makes heat/
  matter negative; caught only if admission's no-agent run triggers it.
* Undiscounted viability return is -E0/16 for **every** non-acquiring policy regardless of survival (test
  `test_survival_by_inaction_and_viability_return_is_survival_neutral`); survival preference comes only from
  gamma. Worth stating in the registry since it explains the WAIT collapse in pilots.
* Observation `denergy/32` clipped to [-1, 1]: 50.2% of observable exothermic reactions saturate the consequence
  channel (the energy channel still differs); `carry_total/carry_cap` can exceed 1 after REACT.
* Registry `updates_per_seed: 1220` but `l1_run.py:180-181` runs 1230 updates (20,152,320 agent-steps).
* The jaxb `R_max > 32` `lax.scan` branch (`jaxb/core.py:255-265`) was untested by the M suite; now covered (passes).

### Acknowledged elsewhere (not re-ranked)
E11 not satisfied in M1 (in-process learners, everything runs as root; INTERFACE_CONTRACTS 8, DEFECTS C6-REC-3/4).
With R-L1-3 it means nothing on this host currently enforces the separation the registry describes.

---------------------------------------------------------------------------------------------------------------------

## Claims verified as true (with evidence)

1. **Exact conservation and non-negativity under adversarial conditions** (E2 mechanics): 3,000 adversarial cases x 6
   ticks (`m1_evidence/fuzz_more.py`) + 250 hypothesis cases x 4 ticks
   (`test_adversarial_states_bit_equal_and_conserving`): agents packed in a 3x3 block all doing the same action,
   carries above cap, energies 0/1/2/cap, hot cells to 2^29, heavy cells, sources every 1-3 ticks on agent cells and
   rock, R and S truncated to any prefix incl. 0. Branch coverage over 400 cases (`fuzz_cov.py`): 147 energy-cap
   excesses, 240 endothermic and 209 catalysed agent reactions, 1,127 deaths (1,083 on heavy cells), 216 emissions
   onto an alive agent's cell, mobile matter next to rock in 2,376 ticks, 876 moves blocked by solid matter, 5
   same-tick move conflicts. Energy and atom balances exact every tick, no negative quantity.
2. **ref == jaxb bit for bit within the reachable domain**: same 3,000 + 250 cases, every field and event, every tick;
   plus the previously untested `R_max = 40` scan path with potentials/activations ~2^16 and energies ~2^19-2^20
   (`test_scan_path_rmax_above_unroll_limit_and_large_coefficients`, 3 worlds x 40 ticks).
3. **No hidden floats or nondeterminism in transitions**: ref/jaxb integer only; generator floats only in
   `frac_count` / `chance` threshold conversions (deterministic IEEE); counter RNG; integer scatter-adds.
4. **observe() reads no params**: garbage `sun`/`src_*` or `None` give identical observations; hidden keys are
   refused; two worlds differing only in hidden laws give identical first observations through VecEnv; jaxb masks
   `rx_valid`/`src_valid` are withheld (`test_observe_reads_no_params_and_hidden_laws_do_not_reach_the_first_observation`).
5. **Frozen control = exact initial weights** of the matched PPO seed (`test_frozen_control_has_exactly_the_initial_weights`).
6. **Seed-set disjointness**: sealed set vs training (512), both pilot validation sets and every other cached pool,
   requested and walked seeds: 0 overlaps (counts only were printed). 20/128 sealed worlds needed a seed walk.
7. **No sign that pilots used the sealed set**: the sealed pool file postdates registration; pilot evaluations used
   their own sets (registry, l1_run `--pilot`).
8. **WAIT-only survives exactly E0/basal = 300 ticks** with zero energy acquired (training worlds, L1 pipeline).
9. **Kernel**: a second process cannot write while the first holds the run; a crash between chunk payload and record
   leaves a consistent log that a plain `append` continues; a fork of a fork at an inherited checkpoint, crashed
   mid-run and re-invoked, reproduces the in-memory trajectory and verifies; trace levels changed per chunk
   (3,0,2,1,0,3) replay-verify, and a consistent forgery inside a trace-0 chunk is caught at the next verifiable
   point (`test_review_kernel.py`).
10. **Performance numbers reproduce** within host noise (CPUs 96-103 are the hyperthread siblings of the original
    40-47, load ~100): jaxb d8_c8 B=64 50,678 env ticks/s vs 53,311 recorded (-5%); d1_c8 10,205 vs 12,420; ref
    796-992 vs 1,028 ticks/s.

## What I could not check
* Any output of the running registered L1 run (forbidden), hence no statement on its result.
* Whether any process has read the sealed pool files (no access auditing on the host); the sealed salt file.
* Determinism of PPO training across reruns (XLA CPU threading / pmap reductions) and full learning-loop profiling.
* The d16 "wide" throughput numbers (no 16 free CPUs); GPU behaviour; E11 isolation (not implemented in M1).
* Exhaustive int32-boundary behaviour of mobile matter with huge mobilities (outside any admitted config).

## Proposed fixes, in order
1. Before the sealed evaluation is read: amend L1 (registry entry + DECISION_LOG): net chemical energy metric,
   survival gated against WAIT-only / beyond E0/basal, effect-size floor, hierarchical or per-seed gating; re-evaluate
   saved checkpoints with the amended metrics.
2. Re-seal: move the sealed pool cache and `eval_pool.json` into the evaluator's private directory, stop caching
   sealed pools, separate evaluator process; mint a fresh sealed set and record the decision.
3. Register E1/E2/E6/E12 criteria; redo E6 with an in-distribution control; start the law-expression language.
4. Integrate learner checkpoint/resume with RunStore; fix R-K-1/2/3; define and validate the state domain (R-EQ).
5. Commit chunk benchmarks and choose `chunk` per device mode; fix the bench energy cap.
