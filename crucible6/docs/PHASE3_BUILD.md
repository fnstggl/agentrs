# Phase 3 build (WS-P3B, rounds R1 to R4)

**Status: engineering only. Phase 3 is NOT registered and was not run.** No real salt was generated or committed,
the sealed root `/root/.crucible6_sealed` was never opened, created or listed, and nothing was trained, minted or
scored under the registered experiment id. Every sealing test ran against a temporary stand-in directory; every run
on disk is a smoke run (`c6-phase3-smoke`, seeds 950/951 and 960/961) under `/workspace/crucible6-runs/p3b/`.

* Branch `c6/p3b-1` from `origin/feat/crucible-6-universe` 2463c115a, with `origin/c6/p3-1` 2bc80ab76 (the draft,
  revision 2) merged.
* Design: `docs/PHASE3_PREREG_DRAFT.md` revision 2; rulings D6-101 to D6-106; review `REV_PHASE3_DRAFT.md`
  (c6/rev-1 a2d4c1512).
* Status file: `docs/status/R1_P3B.json`.
* Round 2: WS-REV's review `docs/reviews/REV_PHASE3_BUILD.md` (c6/rev-1 cd7c88f5a) and the lead's
  round-2 rulings, mapped in section 8.
* Round 3 (this revision): WS-REV2's final review `docs/reviews/REV_PHASE3_FINAL.md` (c6/rev-2 e01c8f657, READY WITH
  CONDITIONS) and the lead's rulings D6-111, mapped in section 10. Draft: revision 4 (`origin/c6/p3-1` d908af695).

## 1. Draft build items and where they are

| draft item (section 7, item 9) | code | tests |
|---|---|---|
| (a) the verification learner process, LEARNER_BATCH_KEYS boundary (O2) | `src/crucible6/learners/remote_protocol.py` (frames, schema), `src/crucible6/learners/remote_host.py` (the learner process), `src/crucible6/learners/arm_factory.py` (one constructor for training and the learner process), `src/crucible6/discovery/o2.py` (LearnerProcess, split fused engine, RemoteArm / RemoteObjectArm, O2DiscVerifier) | `tests/test_o2_learner_process.py` |
| (b) no-privileged-path test; bit-equivalence test against the in-process path | as (a); real configurations: `experiments/discovery/phase3/o2_equivalence.py` | `tests/test_o2_learner_process.py`; evidence in section 3 |
| (c) the Phase 3 driver (train / evaluate / score / contrast / tau / floor / confirmation, `-conf` runs) | `experiments/discovery/phase3/phase3_driver.py`, `contrast.py`, `smoke.sh` | `tests/test_phase3_build.py`; the contrast decision also `tests/test_phase3_contrast_cross.py` (section 7) |
| (d) frozen-control table reuse across claim checkpoints, bit-identity test (draft 1.4.1) | `phase3_driver.cmd_score` (one O2DiscVerifier per arm, type and block; `<arm>@init` episodes reused; table ledger) | `test_d3_scoring_reuses_the_frozen_control_table_and_its_ledger_is_bit_identical` (fused and object path) |
| (e) `p3_seal.py` (init-salts, build-train-pool, mint --role eval / confirm, verify, refusals) | `experiments/discovery/phase3/p3_seal.py` | `test_salts_train_pool_mint_and_verified_load_against_a_temporary_root`, `test_selection_skips_colliding_candidates_and_is_deterministic` |
| (f) launcher refusals on the mint receipts and salt-like variables (replaces L4-T's refusal) | `experiments/discovery/phase3/guards.py`, called first by `phase3_driver.cmd_train` | `test_launcher_refuses_once_the_role_mint_receipt_exists`, `test_driver_refuses_training_after_the_receipt_and_confirmation_without_a_discovery` |
| (g) the protocol module and protocol_sha256 | `experiments/discovery/phase3/protocol.py` | `test_protocol_constants_match_the_draft` |
| (h) the start-moved set builder | `src/crucible6/discovery/start_moved.py` | `test_start_moved_set_moves_every_agent_to_another_reachable_free_cell` |
| (i) the fused-path input spy test | - | `test_fused_arms_receive_only_learner_batch_keys_in_training_and_evaluation` (ppo, ppo_icm, wm_dreamer) |
| (j) the scorer manifest with argv and registry path | `phase3_driver.score_manifest` | in the scoring test |
| (k) the map guard | `disc_study.release_jit_maps()` between scoring and evaluation units | - |

## 2. The separate learner process (O2)

**Topology.** The evaluator starts one learner process per arm (`LearnerProcess(cfg, arm_spec)`): a fresh
interpreter (`python -I -B remote_host.py`, never a fork), with a whitelisted environment (thread counts, XLA / MKL
flags, the allocator preload; never a salt-like variable), a private 0700 scratch directory as its home, and two
pipes. The process holds, per slot, one fresh learner built from checkpoint bytes and wrapped in `FrozenView`.

**What crosses the boundary** (`remote_protocol.SCHEMA`; checked by the sender and again by the receiver; no
pickle, no paths, no free-form objects):
* to the learner: `grid`, `vec`, `first`, `action`, `reward`, `terminated`, `truncated`, `valid`
  (LEARNER_BATCH_KEYS) and `key`, the fused policy's per-tick action-sampling subkey (an opaque uint32[2] PRNG
  output, the same subkey the in-process scan hands the policy); the checkpoint bytes (once per process, then named
  by sha256); at `init`, the training world configuration (identical for every A2 type) and the arm's own
  constructor spec;
* from the learner: actions (and the fused policy's own `logp` / `value`), sha256 digests, status scalars.
* never: world parameters or states, mechanism records, detector outputs, set ids, key labels, verdicts.

**Restriction** (`remote_host.restrict`, applied before any third-party import, while the process is still
single-threaded):
* Landlock (the filesystem layer of the iso jail): read access to the Python installation, the virtual
  environment, the crucible6 source tree, the system libraries and CPU / memory description files only; write
  access to its scratch directory; no TCP bind or connect (ABI 4 here). It cannot open the evaluator's record
  directories, run directories, scratch areas or the sealed root, and cannot read the evaluator's memory
  (`/proc/<pid>/mem`) or environment.
* seccomp (round 2; the construction of the iso jail's filter): no `socket()` / `socketpair()` of any family and no
  `connect`, `bind`, `listen`, `accept`, `send*` or `recv*` call (so no UNIX pathname or abstract socket, no UDP, no
  netlink), no `kill` / `tkill` / `tgkill` / `rt_*sigqueueinfo` aimed at any pid but its own, no `ptrace`, no
  `process_vm_readv/writev`, no `pidfd_*`, no `kcmp`.
* **Corrected statement (WS-REV).** Revision R1 of this document said only "no TCP bind or connect" about channels;
  under Landlock alone, UNIX-domain sockets (pathname and abstract), UDP and signals to other processes were OPEN
  (WS-REV's canaries). With the seccomp filter they are closed (`test_learner_process_cannot_read_evaluator_files_
  or_reach_the_evaluator`: WS-REV's UNIX, abstract, UDP and kill canaries fail under the filter, succeed without
  any restriction, and stay open under Landlock alone).
* Still open, as disclosed: `stat()` of a guessed path (existence, size and times; never content). Not done (unlike
  the full E11 jail): uid change and chroot. The scorer's output names encode the arm and type being scored; the
  block's type is not secret (the scoring order is declared), and nothing a frozen learner could do with it changes a
  verdict.
* The configuration sent at `init` must equal the training pool's `cfg_json` (`LearnerProcess(...,
  expected_config_json=...)`, `phase3_driver.learner_process`); today it is type-free only because the A2
  configurations serialise identically.

**Engines.** Object arms (CAM): `rollout.run_object_episode` unchanged, with a `RemoteObjectLearner` in place of
the in-process FrozenView. Fused arms: `o2.run_split_episode` runs per tick the operations of `episode_fn`'s scan
body (observation; `key, k = split(key)`; policy step on the flat observation with `first` at t = 0; actuator map;
world tick with the detector; observation projection), each jitted on its own, with the policy step in the learner
process. `O2DiscVerifier` is `DiscVerifier` with the fused rollout call replaced; cache keys, key labels, tables,
statistics and verdicts are DiscVerifier's. DISC_D3 v1 / v2 / v3, the levels protocol and the learner interface are
unchanged.

## 3. Bit equivalence and overhead

**Equivalence on real configurations** (`experiments/discovery/phase3/o2_equivalence.py`, evidence `/workspace/crucible6-runs/p3b/o2-equivalence/`, committed copy `experiments/discovery/phase3/results/o2-equivalence/`): Phase 2 development checkpoints (read only), A2 development block 90000+, DISC_D3 v3, `levels.VERIFIER` (4,000 resamples, E = 4), the configuration horizon (256 ticks), FULL verification (every check). Each claim is verified twice: in process (the calibrated path, arms built as Phase 2 / WS-DX / WS-STAT build them) and through the learner process. 'identical' compares the whole result (verdict, every check and statistic; wall time and the transport block excluded); 'mismatches' counts rollout records (every array of every cached episode, same cache keys) that differ. Wall / CPU were measured on a shared 4-CPU lane with other jobs running, so they are indicative only; the isolated timings are the next table.

| configuration | worlds x E x ticks | rollouts | identical result | rollout mismatches | verdict | wall s (in-process / O2) | CPU s (in-process / O2 incl. learner process) |
|---|---|---|---|---|---|---|---|
| cam60-1e5-intake | 8 x 4 x 256 | 31 | yes | 0 | REJECTED | 1060 / 1180 | 1912 / 2035 |
| cam60-1e5-thermal | 8 x 4 x 256 | 31 | yes | 0 | REJECTED | 994 / 1980 | 1810 / 2521 |
| frozen-init-catalysis | 16 x 4 x 256 | 48 | yes | 0 | REJECTED | 103 / 141 | 192 / 235 |
| ppo-1e6-ignition | 16 x 4 x 256 | 48 | yes | 0 | REJECTED | 95 / 160 | 211 / 291 |
| ppo-1e6-intake | 16 x 4 x 256 | 48 | yes | 0 | REJECTED | 127 / 188 | 288 / 378 |
| ppo_icm-1e6-thermal | 16 x 4 x 256 | 48 | yes | 0 | REJECTED | 115 / 150 | 240 / 303 |
| wm_dreamer-1e6-mixing | 16 x 4 x 256 | 48 | yes | 0 | REJECTED | 138 / 203 | 239 / 367 |

**Overhead at the registered block size** (W = 64 worlds tiled E = 4: 512 actors x 256 ticks, one rollout, run alone on the lane; fused rollouts after a warm-up of the same shapes):

| unit | seed | size | in-process wall s | O2 wall s | overhead | identical |
|---|---|---|---|---|---|---|
| scale-cam60-1e5 | seed 0 (first pair) | 512 actors x 256 ticks | 467.2 | 481.2 | +3% | (not compared) |
| scale-cam60-1e5 | seed 0 | 512 actors x 256 ticks | 473.4 | 428.3 | -10% | yes |
| scale-ppo-1e6 | seed 0 | 512 actors x 256 ticks | 9.7 | 8.7 | -11% | yes |
| scale-ppo-1e6 | seed 1 | 512 actors x 256 ticks | 9.7 | 7.7 | -20% | yes |
| scale-ppo-1e6 | seed 2 | 512 actors x 256 ticks | 10.2 | 7.8 | -23% | yes |

**Reading.** Every real configuration is bit-equivalent: 6 full verifications (5 fused, PPO / ppo_icm / wm_dreamer
trained to 1e6 and the frozen arm; CAM-baseline 6.0 at 1e5 on intake and thermal), 302 rollouts, 0 differing
records, every check's statistics identical; and the 5 registered-size rollouts. Per D3 unit at the registered design
(S = 5, W = 64, E = 4; `full=False`, which in practice stops at reproducibility: 5 candidate rollouts, plus 5
frozen-control rollouts on a block's first claim checkpoint, reused afterwards; the random, WAIT and replay controls
are evaluator code and run in process on both paths):
* CAM: about 470 s per rollout in process and 428-481 s through the learner process: a unit of 10 rollouts is about
  78 min either way (O2 within -10 % to +3 %, i.e. within run-to-run noise). The learner process used 874 CPU-s per
  CAM rollout (131,072 decisions), about 1.9 CPU-h per 1e6 decisions, under the 4.5 the draft plans.
* Fused (PPO at 1e6): 9.9 s per rollout in process and 8.1 s through the learner process; a 10-rollout unit is
  about 1.6 min vs 1.4 min (O2 11-23 % faster at 512 actors: the per-tick dispatch is amortised and the policy step
  runs in its own process's thread pool). At 128 actors (the W = 16 configurations above, compile included, shared
  lane) O2 was 30-69 % slower in wall time; fused D3 is about 2 % of the plan's CPU.


## 4. Sealing and the order of operations (O1)

* `p3_seal.py init-salts`: three `secrets.token_hex(32)` salts in `<root>/disc/<exp>/salts/` (0700 / 0600) and a
  public receipt with the commitments `sha256("crucible6/<exp>/salt-commitment/<role>/" + salt)` only.
* `p3_seal.py build-train-pool`: the training pool from the train salt (first n admitted A2-mixed train worlds,
  seeds with the top bit set, collisions with any development pool manifest or other sealed set skipped and
  counted); pool and manifest in the run tree (learner-visible), records in the 0700 evaluator directory, a public
  train receipt in the sealed directory.
* Training: `phase3_driver.py train` refuses (guards.py) a primary run once `eval/receipt.json` exists (or an eval
  mint has started), a confirmation run once `confirm/receipt.json` exists, a salt-like variable, a seed outside its
  role, a smoke run naming the real root, and a confirmation run no discovery triggered. It replaces L4-T's
  "refuse while the sealed directory exists", which cannot hold once salts exist at registration.
* `phase3_driver.py sums --role primary`: the manifest of every kept checkpoint's sha256, the initial checkpoint's
  sha256 and the run record's final hash; the lead commits and pushes it.
* `p3_seal.py mint --role eval`: refuses with a salt-like variable, while a primary training process lives, when the
  role's blocks exist, when the manifest is not tracked and clean in git (with `--require-pushed`: not on a remote
  branch), when a run has not ended, or when a run's checkpoints, kept bytes or run record differ from the manifest.
  It derives F_t / N_t per type (the draft's seed rule), skips colliding candidates, re-checks disjointness, writes
  the blocks and their records 0600, and writes the public receipt LAST.
* `p3_seal.py verify` / `load_verified`: permissions, salt against its commitment (and the registry's), seeds equal
  the salt's candidates at the recorded indices, skipped indices as recorded, content hashes against the receipt,
  spot-checked worlds and records regenerated.
* Confirmation: `confirm-plan` lists (arm, type) pairs with a first VERIFIED claim (registered runs: from the
  primary scores only; a forced plan exists for smoke runs only); confirmation training to the planned g_k* with
  seeds 60-65; `sums --role confirm`; `mint --role confirm`; `score --role confirm` on F'_t / N'_t with the fresh
  seeds' initial weights as the frozen control (`<arm>-conf@init`).

## 5. The driver

`phase3_driver.py` models the Phase 2 pilot driver: training per arm and seed to its budget with no in-process
evaluation; the kept grid (fused arms every log target; CAM the claim grid and the latest resume state, its initial
checkpoint regenerated and checked against the sha256 recorded before the harness touched the learner);
pause / crash / resume with the lost segment's compute kept and a consistent state; exact accounting identities
(active + inactive = 2 x world ticks, evaluation transitions 0 in training, PPO replayed = 3 x active). The training
entry point imports no `crucible6.discovery`, `crucible6.evalx`, `crucible6.gen` or `crucible6.iso` module and not the
sealing script (a test lists what a fresh interpreter imported). `evaluate` and `score` run learner code through the
learner process only. `contrast` implements draft 1.4-1.5 (delta, delta_k, p-values, TOSTs, floor, verdicts, Holm in
F1 / F2, descriptive tau / rho) and `contrast.discovery_readout` the T_VER rule of 1.3. Since round 3 CAM also keeps
a pruned resume state every 250k transitions between claim checkpoints (section 10).

**Smoke run** (`experiments/discovery/phase3/smoke.sh`, `/workspace/crucible6-runs/p3b/smoke/run1`, 1.3 GB):
init-salts on a stand-in root -> training pool from the stand-in train salt (10 worlds; every development pool
manifest under /workspace/crucible6-runs scanned for collisions) -> familiar and start-moved sets -> ppo, ppo_icm,
wm_dreamer and CAM-baseline 6.0 (unchanged) trained with seeds 950 / 951 to 3e3 -> checkpoint manifest committed in
a scratch git repository -> eval mint (F / N blocks for intake and thermal, 4 worlds each) -> a primary training
resume REFUSED by the eval receipt -> verify (permissions, salt, seeds, hashes, every world regenerated) -> post hoc
evaluation of every learning arm and D3 scoring of every arm (random and frozen at g0) through the learner process
(Landlock ABI 4 in every learner process) -> contrast (every pair NOT ANSWERED (floor), as expected at 3e3) ->
confirm-plan empty (nothing VERIFIED) -> a smoke-only forced plan (ppo, intake, 1e3) -> confirmation training with
seeds 960 / 961 -> confirm mint -> confirmation scoring on F'_intake / N'_intake. Every step ran; every verdict was
REJECTED at reproducibility, as expected for untrained development learners.

## 6. What the draft asked that this build does not do, or does differently

Decisions for the lead (each is a transport or engineering choice; none changes DISC_D3, the levels protocol, CAM
or the learner interface):

1. **Landlock + seccomp instead of the full iso jail.** The learner process restricts its filesystem view with
   Landlock and its sockets, signals and tracing with seccomp (round 2), and runs as a separate interpreter, but
   keeps root's uid and has no chroot. The E11 jail's
   learner role runs a bundle of `crucible6.learn` only and refuses any other crucible6 import; CAM's adapter needs
   `crucible6.learners`, `crucible6.env`, torch and the vendored sl core, so putting it in the E11 jail means a new
   bundle and read set (and a uid with DAC access to the venv). Landlock gives the property the O2 ruling asks for
   (no evaluator file or memory is reachable; tested) without that. Residual: `stat()` of a guessed path is not
   mediated; isolation of the sealed directory during TRAINING stays procedural (draft 3.4).
2. **One field outside LEARNER_BATCH_KEYS crosses:** `key`, the fused policy's per-tick action-sampling subkey. It is
   an opaque PRNG output (uint32[2]) computed by the evaluator from the calibrated key label; the label itself (which
   contains the block's set id) never crosses. Without it the fused path cannot be bit-equivalent. At `init` the
   learner process also receives the training world configuration (identical for every A2 type) and its own arm
   spec.
3. **lambda is the exact trapezoid weight vector** (`protocol.LAMBDA`); the draft's (0.1615, 0.3385, 0.3385,
   0.1615) is its rounding to four decimals. The registry entry should say "exact".
4. **Smoke settings:** directory `/workspace/crucible6-runs/p3b/smoke/` (the draft names `.../p3/smoke/`), learner
   seeds 950/951 and confirmation seeds 960/961 (so the registered seeds 50-55 / 60-65 stay unused for the
   registration re-check), grid 1e3 / 3e3, 4 world slots, 4-world blocks, types intake and thermal.
5. **Keys of the secondary (familiar / start-moved) evaluation:** `crucible6/<exp>/eval/<set>/<arm>/s<seed>`, fixed
   per (set, arm, seed), identical across checkpoints (draft 1.4.1 last bullet; the label format is new).
6. **The frozen control's table ledger key** is (`<arm>@init`, block set id, seeds, E, DISC_D3 v3 sha prefix); within
   one scoring process the table is reused through the verifier's episode cache, across processes it is recomputed
   and must hash as recorded.
7. **The training pool's manifest carries the world configuration JSON** (`cfg_json`), so the training entry point
   needs neither the generator nor the evaluator to load it.

Round 2 closed the round-1 gaps: the discovery-registry records, the D1 / D2 decision (CUT) and the compute view
(section 8). Still not built: the report renderer (it formats the contrast and score JSON only; before the results
review, per WS-REV), and the training-time Landlock (section 8, item R).
The extension checkpoints (PPO and ppo_icm at 1e7) are scored with `score --extension` and never enter a plan or a
contrast.

## 7. The contrast decision: two independent transcriptions

The lead asked for the primary-contrast decision of draft 1.4.2-1.4.4 to be implemented twice, independently:
`experiments/discovery/phase3/contrast.py` (this build, from the draft text) and WS-STAT's
`statval/p3_contrast.py` (origin/c6/stat-1). Neither imports the other. Both apply the lead's tie ruling: every
weighted sum over checkpoints is correctly rounded (`math.fsum`, checkpoints ascending) and bootstrap p-values count
ties inclusively within 1e-12. CI decisions are strict.

`tests/test_phase3_contrast_cross.py` runs this build's `contrast.evaluate_family` (the agreed API) against WS-STAT's
8 fixture families (`tests/data/statval_p3_contrast_fixtures.json.gz` at e43ed56cc: every verdict, a case decided
only by the 4-of-5 seed rule, one decided only by Holm, an F2-shaped family with a per-type m*) and against
WS-STAT's module run live (read from the pinned commit until it is merged):

* **With the same lambda, the two agree bit for bit:** every estimate, CI, p-value, Holm-adjusted p-value, floor
  flag, condition, seed count and verdict.
* **One reading differs: lambda.** This build reads "lambda is the trapezoid rule on log10(n) over [log10 1e5,
  log10 3e6], normalised to sum 1" as the exact weights (0.16150375, 0.33849625, 0.33849625, 0.16150375). WS-STAT
  uses the printed vector "lambda = (0.1615, 0.3385, 0.3385, 0.1615)". On the fixtures this moves only the AUC
  estimate and its CI95 (by at most 8.1e-7); every verdict, p-value and per-checkpoint number is identical. The
  lead rules which lambda the registry carries (`protocol.LAMBDA` or `protocol.LAMBDA_PRINTED`); the default here
  stays the exact one until then. **Ruled: the exact weights** (WS-STAT's v2 and v3 fixtures use them); since round 3
  the r2 cross-test is pinned to v1 (printed lambda) AND v2 (exact lambda), both bit for bit (section 10, R3).

**Superseded by section 9 (D6-109).** WS-STAT round 3 found the drafted primary contrast anti-conservative: its FASTER /
SLOWER size is about 12 % with kappa-4 seed heterogeneity, because the hierarchical bootstrap with 5 seeds per arm
understates the between-seed variance. The inference will be redesigned around seed-level inference (for example
an exact 5-vs-5 permutation test or Welch's t on per-seed AUC), chosen after WS-STAT's diagnostic and re-validated
before registration. The build is ready for it: in `contrast.py` the inference method is ONE swappable component
(`HierarchicalBootstrap`, the drafted method, behind the interface `compare(cam [S, W], x [S, W], stream)` ->
`p_le`, `p_ge`, `p_two`, `ci`, `arm_ci`; `analyse(..., inference=...)`, `evaluate_family(..., inference=...)`).
The gain over the initial weights, the fsum log-axis weights, Holm, the seed-agreement rule, the TOSTs, the floor
and the verdict logic only call that interface (`test_the_inference_method_is_one_swappable_component`). No
alternative is implemented yet. The cross-test above still proves that this transcription of the drafted method and
WS-STAT's fixtures agree.

## 8. Round 2: WS-REV's review and the lead's rulings

| item | what changed | code | tests |
|---|---|---|---|
| 1a | a registered run, mint, salt or pool command refuses any sealed root other than the real one (`guards.check_root`; `Ctx`, `p3_seal._check_root`, `p3_seal.main`) | guards.py, phase3_driver.py, p3_seal.py | `test_rev_a_a_registered_run_refuses_any_sealed_root_but_the_real_one` (WS-REV's bypass reproduced: receipt in the real root, run pointed elsewhere) |
| 1b | `is_real_root` compares `os.path.realpath` on both sides | guards.py | `test_rev_b_a_symlink_to_the_real_root_is_the_real_root` |
| 1c | the live-training scan reads `--role X` and `--role=X`; every training run holds an exclusive flock on `runs/<run>/training.lock` for its life, and the mint refuses while any lock of the role is held | guards.py, phase3_driver.cmd_train | `test_rev_c_live_training_is_seen_in_both_argv_forms_and_through_its_lock` |
| 1d | `--require-pushed` is forced on for every non-smoke mint (the flag cannot switch it off) | p3_seal.mint | `test_rev_d_e_registered_mint_needs_the_pushed_manifest_and_marks_before_the_salt` |
| 1e | the mint writes `<role>/MINTING` (training refused from then on) before it reads any salt, checks live training after writing it (a training run re-checks the guards after taking its lock: one of the two always sees the other), and re-checks live training immediately before writing; a failure after the marker leaves training closed (a deviation for the lead) | p3_seal.mint, guards.training_refusals | same test (the marker exists and refuses training when the salt is read; a training lock taken during world selection aborts the mint before anything is written) |
| 2 | seccomp filter in `restrict()`; corrected O2 statement (section 2) | learners/remote_host.py | the canary test above; every O2 test re-run with the filter (bit-equivalence unchanged); real CAM with the filter: below |
| 3 | the configuration sent to the learner process equals the training pool's `cfg_json` | o2.LearnerProcess, phase3_driver.learner_process | `test_rev_config_sent_to_the_learner_process_must_be_the_training_configuration` |
| 4 | the mint copies the committed checkpoint manifest it verified into `<role>/checkpoint-manifest.json` (sha256 in the receipt); `load_verified` returns it; the scorer checks every scored checkpoint (initial included) against it, not only against the run state | p3_seal.py, phase3_driver.check_against_manifest / kept_blob | the 1d/1e test (agreeing and tampered checkpoints, a tampered copy) |
| 5 | discovery-registry records in the existing schema (`discovery.registry`): per claim a `candidate` and a `verification_outcome` record in the candidate store, written once; a primary VERIFIED is only a first VERIFIED claim; the verified store gets one record per primary seed run (learner_id = run id, as the Observatory attributes them) only when the fresh-seed confirmation at the same checkpoint is VERIFIED, with T_VER as the verification interval and both verdicts | phase3_driver.register_claim / register_confirmed | `test_scorer_writes_registry_records_once_and_the_observatory_renders_them` (the Observatory's `collect` + `report.generate` read and render them; under a smoke root they are flagged and never counted) |
| 5' | **bug found while doing 5:** the round-1 scorer built its verifier without a registry, so the GATING novelty check was NOT_TESTED and no claim could ever have been VERIFIED (it would have read INCONCLUSIVE). The scorer now passes its registry (novelty PASS unless the (learner, law) pair is already verified); the equivalence script gives each path a fresh registry | phase3_driver.cmd_score, o2_equivalence.py | the registry test above (outcome records present); the VERIFIED scripted configuration below |
| 6 | D1 / D2 CUT from Phase 3 (lead; D6-102); `protocol.D1_D2`; no driver command scores them | protocol.py | `test_d1_d2_are_cut_and_never_invoked` |
| 7 | the compute-normalised view's numbers: `phase3_driver.py compute-view` reads every run record's `checkpoint` lines (active transitions; cumulative CPU-h including children; wall-clock hours; training and inference FLOPs and their method) | phase3_driver.cmd_compute_view | `test_compute_view_reads_the_run_records` |
| 8 | equivalence script ready for the registration commit: an evidence-only scripted observation-only intake policy (`learners/scripted_adapter.py`, arm spec `scripted_intake`, never a Phase 3 arm) VERIFIES on A2-intake (caused 0.375 vs random 0.021; every gating check PASS) and covers a VERIFIED verdict end to end through the learner process; the registered `DreamerHParams()` wm_dreamer; WS-REV's CAM A2-ignition case; the exact command is in the script's docstring | o2_equivalence.py, learners/scripted_adapter.py | run at the registration commit (not now, per the lead) |
| R | (recommended) Landlock for training processes: NOT done. The driver imports numpy at module level (threads start before a restriction could bind them), and training needs `git` (provenance), the run directory and the pool; a correct read set and an early re-exec are more than "cheap". Training stays procedurally isolated as the draft accepts | - | - |

**Round-2 equivalence check with the seccomp filter** (development; `/workspace/crucible6-runs/p3b/o2-seccomp-check`,
copy in `experiments/discovery/phase3/results/o2-round2-check/`; the registration evidence is still to be generated
at the registration commit). The filter does not break torch / CAM or bit-equivalence:

| configuration | worlds x E x ticks | rollouts | identical result | rollout mismatches | verdict | schema |
|---|---|---|---|---|---|---|
| cam60-1e5-ignition-w4 | 4 x 4 x 256 | 31 | yes | 0 | REJECTED | c0e98afd |
| scripted-intake-verified | 16 x 4 x 256 | 48 | yes | 0 | VERIFIED | c0e98afd |
| wm_dreamer-defaults-init-intake | 16 x 4 x 256 | 48 | yes | 0 | REJECTED | c0e98afd |

The scripted configuration is the first VERIFIED verdict compared end to end through the learner process (every
gating check PASS on both paths, identical statistics); the CAM A2-ignition case exercises the replaced-action
`observe` path (WS-REV's added case), with the filter on.

**Compute-normalised view: proposed formula for the draft (1.6 item 5).** For run (a, s) and kept checkpoint c, from
its `checkpoint` record: n = active transitions, CPU-h = (cpu_seconds + cpu_seconds_children) / 3600, wall-h =
wall_clock_seconds / 3600, and the training / inference FLOPs with their method. The arm's curve against CPU-h is
the held-out caused rate and return at each checkpoint plotted at the mean over its seeds of CPU-h(c); the
compute-normalised AUC is the trapezoid of the gain over log10 of the mean CPU-h at the claim checkpoints, reported
beside the transition-axis AUC and never gating. CPU-h of evaluation and scoring are reported separately (the score
manifests, the learner-process stats).

**Equivalence evidence at the registration commit.** As the lead ruled, it is NOT regenerated now (the committed
evidence predates the round-2 O2 code). The command (o2_equivalence.py docstring), from a clean worktree of the
registration commit, alone on the lane:

```
cd crucible6 && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE PYTHONPATH=src \
  taskset -c <lane> /workspace/venvs/crucible/bin/python experiments/discovery/phase3/o2_equivalence.py run \
  --out /workspace/crucible6-runs/p3/o2-equivalence-<registration commit>
```

## 9. Round 2, item 9: the final contrast rule (D6-109)

The inference component is swapped for the lead's final rule, implemented from the lead's description and the
draft (revision 3 to follow), without reading WS-STAT's code. It is the default of `contrast.analyse`,
`contrast.evaluate_family` and `phase3_driver.py contrast` (`rule="d6-109"`, component `SeedPermutation`); the
revision-2 method stays selectable (`rule="r2"`, `HierarchicalBootstrap`) only for the cross-test against WS-STAT's
v1 fixtures, which still agree bit for bit (section 7).

* **Per-seed data.** A_s = the mean over the shared worlds of the log-axis AUC gain over the arm's own initial
  weights (fsum over checkpoints, ascending); G_{s,k} = the mean over worlds of the gain at claim checkpoint k.
* **Directional.** The exact two-sided permutation test of the difference of the arms' mean A_s over all
  C(2S, S) splits (S-generic: 252 at S = 5, 924 at the registered S = 6); p = the share of splits with
  |T| >= |T_obs| (ties within 1e-12 counted). Holm within the family (F1: A2-intake, CAM vs 3; F2: the other four
  types, over 12). The 4-of-5 seed rule is dropped.
* **Agreement condition.** The permutation-inverted interval {delta : p_two(delta) >= 0.05} (CAM's per-seed values
  shifted by -delta; endpoints found exactly from the splits' break points) must lie strictly on the verdict's side
  of 0. Output field `agreement_interval`, labelled "the agreement condition only, never a 95% CI for delta"; no
  delta CI95 is reported under this rule.
* **NO DIFFERENT.** The permutation TOST of shifted data: p_le(-0.05) (H0 Delta <= -0.05; share of splits with
  T >= T_obs after shifting CAM by +0.05) and p_ge(+0.05) (mirror), at the AUC AND every claim checkpoint; p_ND =
  their maximum, Holm-adjusted within the family as in draft 1.4.4.
* **Floor (d3).** An arm learns detectably iff at some claim checkpoint its per-seed gains pass the exact one-sided
  sign-flip test (all 2^S sign patterns; p < 0.05; min p = 1/64 at S = 6) AND G_hat >= the type's measured m*
  (`protocol.M_STAR_BY_TYPE`, WS-STAT round 5 at S = 6, D6-110: intake 0.233, thermal 0.162, ignition 0.165, mixing
  0.225, catalysis 0.216; no fallback: a type without m* is an error). Neither arm -> NOT ANSWERED (floor).
* **Shape-sensitive label (D6-110; WITHDRAWN in round 3, D6-111: see section 10).** Every record of the final rule carried both arms' per-seed AUC SD, their
  ratio (larger over smaller, as WS-STAT reports it in STAT_PHASE3_R5 9.4; both 0 -> 1, one 0 -> inf) and
  `shape_sensitive` = ratio > 1.4, plus `degenerate_spread` = either arm's per-seed SD is 0, so a report can say
  why a record carries the label (`contrast.shape_label`; lead-confirmed: both 0 -> ratio 1, one 0 -> inf). A label only, computed after the verdict
  (`test_shape_label_never_changes_a_verdict`: every verdict and field identical with and without it). The v3
  cross-test still passes.
* **Report.** Every contrast carries each arm's per-seed AUC and per-checkpoint gains with their spread (`per_seed`).
* **Design constant.** `protocol.PRIMARY_SEEDS` and `CONFIRM_SEEDS` now hold 6 seeds each (50-55, 60-65), the
  registered S = 6 of D6-109 (`protocol_sha256` changed accordingly).

Readings this build had to choose: the statistic is the difference of means (not studentized); the two-sided p
counts |T| >= |T_obs| over all splits (not 2 x one-sided); p-values are exact shares of the enumerated splits (no
+1); the sign-flip floor test is one-sided (gain > 0); p_ND is Holm-adjusted like p_two; the per-seed spread's sd
uses ddof 1.

**Cross-test against WS-STAT's final rule** (`tests/test_phase3_contrast_cross.py`,
`test_d6_109_rule_against_statval_fixtures_v3`; WS-STAT's `p3_contrast.evaluate_family` API v3 and its 8 fixture
families at origin/c6/stat-1 801785793: 7 at S = 6, 1 at S = 5, every verdict, an F2 Holm-over-12 family with a
per-type m*, a case where the floor overrides a passing directional test). Both transcriptions were written
independently from the rule text. Result: **they agree on every family, against the fixtures and against WS-STAT's
module run live**: every verdict, flag, S and p-value (directional, Holm, every TOST, p_ND) EXACTLY; of 621 compared
fields 556 are bit-identical, and the rest are within 3.0e-12 (the agreement-interval bounds, which both sides
locate at break points to within the 1e-12 tie tolerance) or 1.1e-16 (the AUC difference, summation order of the
seed means). No reading differs: every choice listed above matches WS-STAT's.

Tests: `test_seed_permutation_definitions_pinned_on_hand_made_seeds` (split counts, p-values, the sign-flip p, the
agreement interval's endpoints, the TOST, S = 2), `test_seed_level_rule_verdicts_floor_and_reported_spread`
(FASTER without the seed rule, Holm, the sign-flip floor below m* and with mixed-sign seeds, the late-only
difference blocked by the checkpoint TOST, per-seed spread), `test_seed_rule_is_dropped_under_d6_109`,
`test_the_inference_method_is_one_swappable_component` (default and r2).

## 10. Round 3: WS-REV2's final review and the lead's rulings (D6-111)

Branch `c6/p3b-1`, origin/feat/crucible-6-universe 90e3b3341 merged first. Every item below is tested; the tests
named are in `tests/test_phase3_build.py` unless stated.

| item | what changed | where | test |
|---|---|---|---|
| R1 / R2 labels | `shape_sensitive` and `degenerate_spread` (and the ratio) are gone. Every answered record carries `claim_type` (`protocol.CLAIM_TYPE`; FASTER / SLOWER: "distributional, direction by mean difference"; the `_WITHIN` forms add the margin; NO DIFFERENT: equivalence) and `seed_auc_gain`: each arm's six per-seed AUC gains (seed order) with their SD (ddof 1), range (max - min), min and max, raw. Directional records also carry `directional_claim` (`protocol.DIRECTIONAL_CLAIM`: the exact test rejects equal per-seed AUC-gain distributions; direction = sign of the mean difference; a mean-speed reading additionally assumes similar shapes). Nothing is renamed; the decision never reads these fields | `contrast.seed_record` (replaces `shape_label`), `analyse`, `evaluate_family` | `test_claim_type_and_raw_seed_values_never_change_a_verdict` |
| R3 cross-test | **Pinned, not retired.** Every WS-STAT module and fixture is read from a fixed commit with `git show` and loaded as a private package (`crucible6._statpin_<v>`), whatever is in the tree: v1 at e43ed56cc (`evaluate_family`, printed lambda), **v2 at bcd7673bc (`evaluate_family_bootstrap_v2`, `statval_p3_contrast_fixtures_v2.json.gz`, exact lambda)**, v3 at 801785793 (the registered rule). In-tree files are used only if a commit is missing from the object store (and only with a matching api_version and entry point). The r2 tests were kept because the r2 path is still the D6-108 swappable alternative in `contrast.py`; they now pass bit for bit against v1 (printed lambda) AND v2 (exact lambda), replacing the old "only the AUC moves" test. Added: the 8 v3 families re-run with the registered m* table on both sides (REV2 A1 / draft 5.5) | `tests/test_phase3_contrast_cross.py` | 35 passed, also in a trial merge with `origin/c6/stat-1` (see below) |
| R4 tau | The hierarchical-bootstrap verdict is removed (no `verdict`, no replicates, no `EQUIV_DECADES`). `tau_contrast` is descriptive per draft 1.5: g'[a, s, k] = fsum_w (y - y_random) / W (random paired by position), e[a, k] = mean_s g', tau per arm from e and per seed from g' (left-censored at g1, log-linear interpolation, right-censored at B_common), rho = L[CAM] - L[X] with both arms' per-seed tau, NOT ESTIMABLE when both are censored | `contrast.excess_over_random`, `tau_contrast` | `test_tau_is_descriptive_per_arm_and_per_seed` |
| R5 evidence | `o2_equivalence.py` records in `provenance.json` and in every output: the commit, `git status --porcelain` (a dirty worktree is refused unless `--allow-dirty`, which is never registration-grade; checked again at the end), the `crucible6/src` and `crucible6/experiments` tree hashes, protocol_sha256, the learner-process protocol and schema hash, DISC_D3 v3 / levels hashes and the seccomp lists. Default output `protocol.O2_EVIDENCE_ROOT/<commit>/` (= `/workspace/crucible6-runs/p3/o2-evidence/<commit>/`); an `--out` inside src or experiments is refused; a directory holding another commit's evidence is refused. `summary` writes `summary.json` (complete, all_bit_equivalent, one_commit, registration_grade) and `SHA256SUMS`, and prints its sha256 for the registry slot. The order is written in the script's docstring: run at the final code commit C from a clean worktree; the registration commit then adds only the registry entry (C's tree hashes, the evidence path, SHA256SUMS sha256, C, all_bit_equivalent) | `o2_equivalence.provenance`, `check_out_dir`, `summary`, `main` | `test_o2_equivalence_records_its_provenance_and_stays_outside_the_pinned_trees` |
| R5 salts | `p3_seal.registered_salt_commitment` reads the entry `G3-P3-A2-elementary-discovery-v1` of `docs/EXPERIMENT_REGISTRY.json` (`protocol.EXPERIMENT_REGISTRY`) at `seeds.sealed_eval_world_seeds.sha256_commitment` / `seeds.sealed_confirmation_world_seeds.sha256_commitment` (train: `seeds.train_world_seeds.salt_commitment`), refusing a missing or duplicated entry and an unfilled slot. A registered mint compares the PUBLIC receipt with it before writing MINTING (a mismatch closes nothing) and checks the salt itself after; every registered `load_verified` (the scorer's `load_blocks`, `verify`) checks the salt against it. `--registered-commitment` is gone (the registry is the only source) | `p3_seal.py`, `phase3_driver.load_blocks` | `test_rev_d_e_registered_mint_needs_the_pushed_manifest_and_marks_before_the_salt` (temporary registry, stand-in root: slot, wrong value, upper-case hex, two entries, the scorer's load with a wrong registry) |
| R6 Holm | A family's Holm runs over its DECLARED members in the analysis scope; a member whose tables are missing or that is INCOMPLETE (a declared seed of either arm missing, draft 6.4) enters with p = `protocol.HOLM_MISSING` = 1 for p_two and p_ND. The family record lists `members`, `answered`, `missing_or_incomplete` and `holm_missing_member_p`; INCOMPLETE records carry `verdict` INCOMPLETE. `evaluate_family(..., declared=[...])` does the same for the cross-test API (without it, the family is the pairs given, as WS-STAT's API) | `contrast.analyse`, `evaluate_family` | `test_an_incomplete_or_missing_family_member_counts_as_p_one_in_holm` |
| R7 controls | `sums --role confirm` lists only the plan's training arms (`controls_not_trained` records the rest); the mint's manifest check expects runs of training arms only (a manifest naming a control is fine; one naming no training arm is refused); a control VERIFIED on the confirmation block writes `scores/INVALID-<type>.json` and an `inconclusive` outcome noting the instrument failure, never a verified record (`register_confirmed` refuses a control) | `phase3_driver.cmd_sums`, `trains_in_plan`, `register_claim`, `control_tripwire`; `p3_seal.check_checkpoint_manifest` | `test_a_control_in_the_confirmation_plan_neither_blocks_the_mint_nor_becomes_a_discovery` (reproduces REV2's probe: the `random-s960-conf/state.json` read that crashed, then sums, both manifests, the trip-wire) |
| R8 constants | `SEED_RULE`, `EQUIV_DECADES`, `BOOTSTRAP` and `SHAPE_RATIO` are gone from `protocol` and from the hashed declaration (the r2-only resample count is `contrast.R2_BOOTSTRAP`); the declaration now states `claim_type`, `directional_claim`, `holm_missing_member_p`, `tau` (descriptive) and `cam_resume_every`; module docstring revision 4. Seed ranges fixed (50-55 / 60-65) here and in `guards.py` | `protocol.py`, `guards.py` | `test_protocol_declaration_carries_no_withdrawn_rule` |
| 8a SysV IPC | `msgget msgsnd msgrcv msgctl shmget shmat shmdt shmctl semget semop semtimedop semctl` are in the learner-process seccomp filter (EPERM). The ops are denied too because SysV ids are global and usable without the *get call. Canaries: the test process creates a message queue, a segment and a semaphore set; the restricted learner process cannot get them by key nor use them by id (msgsnd, shmat, semop): `denied: EPERM`; unrestricted and Landlock-only controls succeed | `learners/remote_host.py` (`SECCOMP_SYSV`, selftest `--sysv`) | `tests/test_o2_learner_process.py::test_learner_process_cannot_read_evaluator_files_or_reach_the_evaluator` |
| 8b overrides | Registered mode refuses `p3_seal.py mint / build-train-pool --n / --types`, `phase3_driver.py score --dev` (in `load_blocks`) and `contrast --m-star`; `contrast --n-boot` is removed | `p3_seal.main`, `phase3_driver` | `test_registered_mode_refuses_test_configuration_overrides` |
| 8c CAM resume | **Feasible and done.** CAM writes a resume-only checkpoint (targets `resume@<n>`) at every multiple of `protocol.CAM_RESUME_EVERY` = 250,000 transitions that is not a log target (5e5, 7.5e5, 1.25e6, ..., 2.75e6), at the next update boundary; `_retain` prunes it when the next checkpoint is written, so at most one resume state exists per run (the disk peak is unchanged) and a crash costs at most 250k transitions (was up to 2e6). Saving a checkpoint does not change training: the kept claim checkpoints are bit-identical with and without resume states | `phase3_driver.Ctx.resume_marks`, `Phase3Harness._after_chunk` | `test_cam_resume_states_between_claim_checkpoints_change_nothing_and_bound_a_crash` (smoke interval 500: identical claim checkpoints, no resume state left, a crash at 2,700 resumes from `resume@2500`) |

`smoke.sh` follows: `contrast` without `--n-boot`, and the forced confirmation plan includes a control
(`random:intake:0`, scored at g0 without training). The full smoke was not re-run in round 3 (every changed step
is covered by the tests above).

**Re-checks after the seccomp change (item 9).** O2 bit-equivalence with the new filter (SysV IPC denied), the new
`o2_equivalence.py`, from a clean worktree at 3638c918f (provenance: clean at start and end; src tree 72cb81270,
experiments tree 478c93638; protocol_sha256 4dd02b69...; learner-process schema c0e98afd...), output
`/workspace/crucible6-runs/p3b/o2-round3-check/` (SHA256SUMS sha256 9a730612...):

| configuration | rollouts | differing records | verdict (both paths) |
|---|---|---|---|
| ppo-1e6-intake (fused, Phase 2 PPO 1e6 checkpoints, W 16) | 48 | 0 | REJECTED (identical checks) |
| cam60-1e5-ignition-w4 (CAM-baseline 6.0, cam60 1e5 checkpoints, W 4) | 31 | 0 | REJECTED (identical checks) |

`summary.json` reports all_bit_equivalent and one_commit true, and complete / registration_grade FALSE, as it must for
a two-configuration development check (the registration run covers every configuration at the final commit). Wall
times are not comparable this round (the lane was shared with the test runs). Tests: `test_phase3_build.py` 47 and
`test_phase3_contrast_cross.py` 35 (82 passed), `test_o2_learner_process.py` 24 passed. The cross-test also passes in
a trial merge of this branch with `origin/c6/stat-1` f19154b95 (merge-tree, extracted to scratch): 35 passed with the
object store; without it (in-tree fallback) 26 passed and the 9 v1 tests skip, as designed (no v1 in that tree).

## 11. Round 4: runs that can never complete, and the confirm mint (lead, D6-111 / REV2 D5)

* **Resume attempts are counted in the run state** (`state.json` `resume_attempts`, `failed_resumes_from_last_checkpoint`).
  Every `train --resume` opens an attempt under the run's training lock (number, pid, host, start, the checkpoint it
  resumes from) and closes it: completed / budget_exhausted / paused, or `failed:<kind>`. Only `failed:crash` (an
  exception in the run) counts; `failed:timeout` (SIGTERM / SystemExit) and `failed:killed` are signals, and an
  attempt whose process vanished without a failure record is closed as `interrupted` by the next attempt: host or
  infrastructure, never counted. The count is of counted failures that started from the run's CURRENT latest checkpoint
  (a resume that writes a new checkpoint starts a new count).
* **`phase3_driver.py mark-incomplete --run ID --reason TEXT` (lead only).** Grounds: three counted failed resumes from
  the last kept checkpoint (`protocol.MAX_FAILED_RESUMES`), or an unrecoverable error declared by a reason that starts
  with "unrecoverable"; otherwise it refuses. It also refuses a run that is still training (it takes the run's training
  lock itself, non-blocking, and holds it while it writes), a run that has ended, a run of a role whose mint has
  started (receipt or MINTING marker), a missing run and a second declaration. It appends one line to
  `<runs root>/plans/incomplete-runs.jsonl` (append-only, flock, each line chained by `prev_sha256`; a broken chain or
  a duplicate refuses every reader): time, commit and dirty flag, reason, grounds, status before, every resume
  attempt, the count, the latest and the kept checkpoints. The run state becomes `incomplete` (with the line's sha256).
* **From then on:** `train` refuses it with or without `--resume` (never resumed or replaced; checked before and
  after taking the lock); `sums` lists it (`incomplete`); the mint's manifest check accepts a declared INCOMPLETE run
  as ended (and refuses an `incomplete` state the ledger does not declare); `evaluate` reports its kept checkpoints
  with `descriptive_only`; `score` scores each claim checkpoint with the seeds that kept it (the frozen control
  restricted to the same seeds, same tag and cache), writes no registry record, flags the rows and tables
  (`descriptive_only`, `incomplete_runs`, `seeds_scored`), and `first_verified` ignores such rows (never a
  confirmation trigger); `contrast.load_tables` returns the arm as descriptive and every contrast of that arm is
  INCOMPLETE, entering Holm with p = 1 (section 10, R6). The rule is in the hashed declaration (`incomplete_run`,
  `max_failed_resumes`).
* **`mint --role confirm` (REV2 D5)** refuses, before the MINTING marker and before any confirm salt is read, unless
  the eval receipt exists and verifies (`load_verified`: permissions, salt against receipt and registry, seeds,
  hashes, one regenerated world per set, the copied checkpoint manifest) and the confirmation arms are exactly the
  confirm plan's (`<runs root>/plans/confirm-plan.json`, this experiment and the declared confirmation seeds): the
  plan's training arms equal the manifest's, and the plan's arms equal the manifest's arms plus its
  `controls_not_trained`. Declared as `confirm_mint`.

Tests: `test_resume_attempts_are_counted_and_an_incomplete_run_is_never_resumed_and_scored_descriptively` (a real
smoke PPO run: a SIGTERM-like failure not counted, crashes counted, a vanished process closed as interrupted, refusal
below three and under a held lock, the declaration, the ledger chain and its tamper check, refusals to resume or
replace, descriptive scoring with no registry record and no first VERIFIED claim),
`test_mark_incomplete_for_an_unrecoverable_error_and_the_mint_accepts_the_declared_run`,
`test_the_confirm_mint_needs_a_verified_eval_receipt_and_exactly_the_plans_arms` (no receipt, a tampered eval block,
no plan, other seeds, an extra planned arm, a control missing from the plan; then the mint), and the declaration test.

