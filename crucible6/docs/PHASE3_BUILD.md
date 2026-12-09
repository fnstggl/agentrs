# Phase 3 build (WS-P3B, round R1)

**Status: engineering only. Phase 3 is NOT registered and was not run.** No real salt was generated or committed,
the sealed root `/root/.crucible6_sealed` was never opened, created or listed, and nothing was trained, minted or
scored under the registered experiment id. Every sealing test ran against a temporary stand-in directory; every run
on disk is a smoke run (`c6-phase3-smoke`, seeds 950/951 and 960/961) under `/workspace/crucible6-runs/p3b/`.

* Branch `c6/p3b-1` from `origin/feat/crucible-6-universe` 2463c115a, with `origin/c6/p3-1` 2bc80ab76 (the draft,
  revision 2) merged.
* Design: `docs/PHASE3_PREREG_DRAFT.md` revision 2; rulings D6-101 to D6-106; review `REV_PHASE3_DRAFT.md`
  (c6/rev-1 a2d4c1512).
* Status file: `docs/status/R1_P3B.json`.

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

**Filesystem restriction.** Before any third-party import the learner process restricts itself with Landlock (the
filesystem layer of the iso jail): read access to the Python installation, the virtual environment, the crucible6
source tree, the system libraries and CPU / memory description files only; write access to its scratch directory;
no TCP bind or connect (ABI 4 here). It cannot open the evaluator's record directories, run directories, scratch
areas or the sealed root, and cannot read the evaluator's memory (`/proc/<pid>/mem`) or environment. Not done
(unlike the full E11 jail): uid change, chroot, seccomp; `stat()` of a guessed path is not mediated.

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
  seeds 60-64; `sums --role confirm`; `mint --role confirm`; `score --role confirm` on F'_t / N'_t with the fresh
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
F1 / F2, tau / rho) and `contrast.discovery_readout` the T_VER rule of 1.3.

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

1. **Landlock instead of the full iso jail.** The learner process restricts its filesystem view (and TCP) with
   Landlock and runs as a separate interpreter, but keeps root's uid and has no chroot or seccomp. The E11 jail's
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
   seeds 950/951 and confirmation seeds 960/961 (so the registered seeds 50-54 / 60-64 stay unused for the
   registration re-check), grid 1e3 / 3e3, 4 world slots, 4-world blocks, types intake and thermal.
5. **Keys of the secondary (familiar / start-moved) evaluation:** `crucible6/<exp>/eval/<set>/<arm>/s<seed>`, fixed
   per (set, arm, seed), identical across checkpoints (draft 1.4.1 last bullet; the label format is new).
6. **The frozen control's table ledger key** is (`<arm>@init`, block set id, seeds, E, DISC_D3 v3 sha prefix); within
   one scoring process the table is reused through the verifier's episode cache, across processes it is recomputed
   and must hash as recorded.
7. **The training pool's manifest carries the world configuration JSON** (`cfg_json`), so the training entry point
   needs neither the generator nor the evaluator to load it.

Not built in this round (outside the six assigned items; listed so nothing is assumed done):
* discovery-registry records (`discovery.registry` candidate / outcome records, as Phase 2 wrote them) from the
  Phase 3 scorer: it writes verdict rows, tables and the verifier's evidence files only;
* the descriptive D1 / D2 scoring (an allowed cut, draft 4.6 step 3);
* the compute-normalised view (draft 1.6 item 5) beyond the CPU / wall fields already in run states and manifests;
* the report renderer (tables of the contrast JSON).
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
  stays the exact one until then.

**Pending change (D6-108).** WS-STAT round 3 found the drafted primary contrast anti-conservative: its FASTER /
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
