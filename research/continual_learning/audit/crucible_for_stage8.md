# Stage 8 preparation: audited Crucible environments with independent outcome verification

Author: AUDIT-2 (CLR lab), 2026-12-08. Ladder definition: DIRECTIVE Part 1 §13, Stage 8.

**How this was done**
- Crucible 6 (C6) was run only from a private `git archive` copy, `/tmp/claude-0/clr-repos/c6-e44b251e/crucible6`.
- Nothing in `/workspace/agentrs-wt-c6` was read by tools that write, and nothing there was executed.
- CPU only, `taskset -c 48-55,96-103`, 4 threads.
- Prototype scripts and raw measurement outputs: `audit/aud2_scripts/c6_stage8/` (outputs in `outputs/`) and
  `audit/aud2_scripts/c5/`.
- The hands-on work was done by a sub-agent. The lead independently re-ran the end-to-end recipe (§6) and re-checked the
  pin, the license status and the API line numbers.

Tags follow README rule 5. `C6/` = `crucible6/src/crucible6/` at `e44b251e`. `CR/` = `crucible/src/crucible/` at
`c8db8c48a`.

---

## 0. Verdict

1. **C6 is the right Stage 8 substrate, under three conditions.**
   - Worlds are a pure function of (WorldConfig, seed) and run on numpy alone through the reference backend.
   - Outcome verification is exact and can live outside the learner: rebuild the world from the config JSON and
     `seed_used`, replay the action log, check conservation and structure invariants every tick, and compare the
     canonical state hash.
   - C6's own L2 evaluator gives exact, simulator-computed prediction targets to a predictor that sees only
     learner-side observations.
   - Mechanism structure is recorded at four canonical levels (skeleton ⊂ ops ⊂ shape ⊂ exact) plus a network
     fingerprint. A held-out NOVEL-SKELETON split generator also exists.
   - A stream of ≥ 1,000 task shifts with known shared mechanisms, exact recurrences and sealed held-out mechanisms is
     cheap to build: 100 tasks in 130 s on one core [EMP-ours].

   The conditions:
   - **(a)** pin a SHA and never mix SHAs within an experiment;
   - **(b)** run the simulator and evaluator in a separate process, because an in-process learner can reach hidden
     params (demonstrated);
   - **(c)** treat C6 as unlicensed internal code: import it from a pinned archive and never vendor it into `clr/`.
2. **Crucible 4/5 mechanism worlds are a cheaper fallback** (scm/abm/techsys, numpy only, 10–80 ms per episode).
   - Their shared structure is at the motif and functional-form level only. Lever names are randomised per seed.
   - Their verifier re-runs the same simulator code (bit-identical replay), not an independent implementation.
   - `MechExperienceEnv` leaks the task id, from which the hidden mechanism can be rebuilt exactly, so only the numeric
     `MechVecEnv` path is admissible.
3. **What is still missing:**
   - no Crucible world family has a learner that learns much in it;
   - L2 world-model learners failed, and the parametric heads are below uniform;
   - C6 L1/L4 report control returns, not continual-learning metrics.

   Stage 8 therefore needs our own R[t, i] harness on top of C6. The baselines to beat are C6's k-NN, persistence and
   marginal predictors (§2.5), not only fine-tuning.

---

## 1. Candidates compared

| candidate | seedable on CPU, numpy only | independent outcome verifier | per-episode CPU | mechanism ids across tasks | leak status | license | verdict |
|---|---|---|---|---|---|---|---|
| **C6 M4 families** (M4-thermal / -regulatory / -mixed; v4 laws, `rx_cond` programs) | yes [EMP-ours] | replay + invariants + state hash; L2 exact queries | 0.2 s random episode; ~1.1 s full 512-tick estimate; ~1 ms/step | skeleton/ops/shape/exact/network fingerprints, NOVEL-SKELETON split | obs clean of laws (swap test); in-process reach possible | none | **primary** |
| C6 v1 default and M3 F1–F4 | yes | replay + invariants (+ E2 TransitionChecker on v1) | 0.14–0.17 s random; 0.5–0.8 s full | v1: chemistry topology hash only (no `rx_cond`) | same | none | secondary (control/intake streams, ladder levels 0–3) |
| C6 M4-thermal-L2 (gated-chain worlds) | yes, but admission costs 137–529 CPU s per world | as M4 | as M4 | as M4 | as M4 | none | use the published development seeds only |
| C4/C5 mechanism worlds (`CR/mechanisms`, `CR/research/{tasks,envs}.py`) | yes (18 modules, numpy) [EMP-src sub-audit] | same-code replay + operator-side `Task.score/success`, CRN-oracle evaluator | 0.010–0.076 s | family motifs + `truth()` graph per draw | `MechExperienceEnv` leaks the task id → exact mechanism; `MechVecEnv` clean | none | fallback |
| C5 kernel / rapid / digital-economy worlds | heavy (event-sourced kernel, many modules) | hand-written verifiers | 0.12–0.19 s (kernel-hosted mech) | authored menus | partial | none | not recommended |

---

## 2. Crucible 6 in detail

### 2.1 Pin and provenance

**Pin.** `origin/feat/crucible-6-universe` = `e44b251e2274fcc171420f9186fbc67036c855c4` (2026-12-08 09:51Z).
- At the later tip `8004e13fb` (10:17Z), `git diff --stat e44b251e 8004e13fb -- crucible6/src` is empty (re-checked).
- The branch moves several times a day.

**Golden values** for checking a refreshed copy [EMP-ours, reproduced by the lead]:
- `generator_source_hash` = `5833fbb4890bba8b0341aa8d568ffd68aaffdc757d85ae3a01937b24b5d848f1`
- `l2_source_hash` = `7934fac41c8081501873dce67d7599a728e255796a5482ce700e8a696b7e3a9b`
- M4-thermal, seed 1: `seed_used` = 1, `params_hash` prefix `80943834c5dfac0f`, random-policy episode (rng 0) of 147
  ticks, final state hash prefix `a901b9cad41f3a9c`.

**Refresh rule.** `rev-parse`, then archive into `c6-<sha8>`, then recompute the source hashes and golden values.
- If `generator_source_hash` changed, every seed now means a different world: rebuild the mechanism ledgers.
- Never mix SHAs within one experiment.

### 2.2 Dependencies

**Import census.** 180 modules imported, 176 OK; the only third-party module loaded was numpy [EMP-ours
aud2_scripts/c6_stage8/import_census.py]. The four failures are `jaxb`, `learn`, `evalx.l1a2_policies` (all need jax,
which is absent) and `iso.jail` (a script that needs command-line arguments).

**Jax traps on the reference backend.**
- `VecEnv(...).reset(key)` with `order="shuffle"` and a non-None key needs jax [CODE C6/env/vecenv.py:52-56@e44b251e].
  Use `order="sequential"` or `key=None`.
- jax is also imported lazily in `env/public.py:108`, `env/functional.py` and `evalx/l2/rollout.py:87`.

**Side effects.**
- `WorldPool.build` spawns 8 worker processes by default [CODE C6/env/pool.py:86]. Always pass `workers=`.
- `kernel/store.py:198` calls `git rev-parse` (metadata only).
- An audit hook over generate → admit → rollout → verify → L2 queries saw no file access outside src/venv/stdlib, no
  sockets and no subprocesses [EMP-ours file_audit.py].

**C6's own tests in the copy:** 49 passed, 2 skipped, 3 failed. All five non-passes are jax-only [EMP-ours].

### 2.3 API

| step | call | source |
|---|---|---|
| config | `WorldConfig()` (v1); `gen.families.family_config("F1_scout_forager")` (M3: F1–F4); `gen.families4.family_config("M4-thermal" \| "M4-regulatory" \| "M4-mixed", ident_k=4, **overrides)`; `gen.l2.family_config_l2("M4-thermal-L2")`; ladder `env.ladder.level_cfg(level)` with `matches(level, cfg, p, s0)` | [CODE C6/gen/families4.py:22; C6/env/ladder.py:36,91] |
| generate | `params = gen.generate(cfg, seed)`; `s0 = gen.initial_state(cfg, params, seed)` | [CODE C6/gen/world.py:32,62] |
| admit (quality filter, deterministic seed walk, 2,000-tick stability) | `params, s0, report, seed_used = gen.generate_admitted(cfg, seed)` | [CODE C6/gen/admission.py:19,404] |
| step | `s1, events = ref.step(cfg, params, s, actions_int32[A], utter_int32[A, Bw] or None)` | [CODE C6/ref/step.py:432] |
| learner view | v1/v2: `env.observe(np, cfg, public_params(params), s, solid=cell_solid(np, cfg, params, s))`; v3/v4: `sensing=sensing_v3(cfg, params, s)` | [CODE C6/env/observe.py; C6/env/public.py] |
| batched | `VecEnv(cfg, backend="ref", n_worlds=B, pool=WorldPool.build(cfg, seeds, workers=1), order="sequential")`; `obs = reset(None)`; `step(a[B,A], utter[B,A,Bw]) -> (obs, r, done, info)` | [CODE C6/env/vecenv.py] |
| invariants | `ref.invariants(cfg, params, s0, s)["ok"]` | [CODE C6/ref/invariants.py:36-80] |
| hashes | `kernel.canon.state_hash(s, cfg)`, `params_hash(params, cfg)` | [CODE C6/kernel/canon.py] |
| mechanism record (evaluator-only) | `law.fingerprint(rx_cond, K, level, params)` for level in `law.LEVELS`; `law.network_fingerprint(...)`; `gen.fingerprint.topology_hash(params)` | [CODE C6/law/structure.py:27,103,144] |
| held-out mechanism split | `tr_cfg, te_cfg = gen.mechsplit.split_pair(cfg, "NOVEL-SKELETON", (salt_id,))`; filter worlds with `gen.mechsplit.violations(cfg, params)`; register a private salt with `mechsplit.register_salt(salt_id, salt_bytes)` | [CODE C6/gen/mechsplit.py:43,86,171] |
| exact prediction queries | `evalx.l2.evaluate.evaluate_P(cfg, params_list, states_list, aliases, {name: predictor}, select_seed)`; the intervention metric is `evaluate_I(...)`. A predictor implements `predict(LearnerQueryBatch) -> probs[B, A, V, V, C, 4]` | [CODE C6/evalx/l2/evaluate.py:32,69; C6/evalx/l2/isolation.py:37-44] |
| reference predictors | `evalx.l2.predictors.{UniformPredictor, PersistencePredictor, MarginalPredictor, KNNPredictor}` | [CODE C6/evalx/l2/predictors.py:46,59,99,139] |
| development seeds | `gen.families4.dev_seeds(name, n, tag)`; `env.ladder.train_seeds(level, n)`, `validation_seeds(level, n)` | [CODE C6/gen/families4.py:36; C6/env/ladder.py:114,119] |

**Action and observation shapes.** The action space is flat `Discrete(n_actions)` per agent. v3/v4 worlds add utterance
heads `[A, Bw]` over the symbol set. Measured, float32 [EMP-ours smoke_families.py, obs_fields.py]:

| config | grid | n_actions | observation grid | vec | Bw |
|---|---|---|---|---|---|
| v1 | 32×32, 4 agents | 22 | 7×7×17 | 33 | – |
| F1 | 24², 2 agents | 29 | 15×15×27 | 88 | 2 |
| F2 | 16², 2 agents | 39 | 11×11×33 | 100 | 1 |
| M4 | 12×12, 2 agents | 56 | 7×7×36 | 183 | 2 |

### 2.4 Independent outcome verification (what exists, what is independent)

**V1, replay verifier** (`aud2_scripts/c6_stage8/stage8_proto.py: verify_episode`). Input: only (cfg JSON, `seed_used`,
action log, utterance log, claimed outcome). It:
- regenerates the world;
- replays with `ref.step`;
- checks `ref.invariants` every tick (energy and atom balance through ledgers, non-negativity, occupancy, rock,
  v2–v4 structure);
- on v1 worlds also runs the E2 `TransitionChecker` [CODE C6/evalx/invariants.py:72];
- compares tick, alive, energy, credited chemistry and the canonical state hash.

Result: 12/12 episodes matched, 0 invariant failures, 12/12 forged claims (energy + 1) rejected, 0.08–0.21 s per episode
[EMP-ours outputs/proto_run1.jsonl]. State hashes reproduce bit-identically across processes.

**V2, exact prediction targets (C6 L2).** Ground truth comes from stepping the *true* params on forks near a target
mechanism's gate. A "discriminating" filter keeps queries whose answer differs under alternative mechanisms with the same
skeleton. Predictors receive only `LearnerQueryBatch` = {grid, vec, first, plan, h}; a spy predictor confirmed this
[EMP-ours l2_demo.py].
- On a base M4-thermal world: 448 queries, P_primary uniform −1.3863 / persistence −2.1099.
- Re-run by the lead: identical, 1 min 47 s wall, 17 s user CPU.

**Limits of "independence".**
- V1 replays the *same* `ref.step` code that generated the outcome. It catches forged logs and claims, not simulator
  bugs.
- C6 holds a bit-equivalence suite between the numpy reference and the JAX backend (`jaxb/`, INTERFACE_CONTRACTS 3.3).
  That is the nearest thing to a second implementation, and it needs jax, which our venv lacks [HYP: a jax install
  would enable a two-implementation check].
- C6's own `iso/verifier.py` checks formal proofs (theorems), not world outcomes.
- For Stage 8 we define "independent" as: the verifier runs in a different process from the learner, receives only
  logs and claims, regenerates from a pinned SHA, and enforces conservation invariants.

### 2.5 CPU cost

**Per world family** (3 worlds each; core 48 with 1 thread vs cores 52–55 with 4 threads; threads make no difference,
the cost is Python loop overhead, so scale with processes) [EMP-ours outputs/bench_1t.jsonl, bench_4t.jsonl]:

| family | grid, agents | generate | admit | step | observe | random episode | 512-tick episode (est.) |
|---|---|---|---|---|---|---|---|
| v1 | 32², 4 | 20 ms | 1.69 s | 0.67 ms | 0.31 ms | 0.15 s (≈130 ticks) | 0.50 s |
| F1 | 24², 2 | 9 ms | 1.64 s | 0.72 ms | 0.80 ms | 0.14 s | 0.78 s |
| F2 | 16², 2 | 12 ms | 1.55 s | 0.68 ms | 0.83 ms | 0.17 s | 0.78 s |
| M4-thermal | 12², 2 | 26 ms | 11.0 s | 1.34 ms | 0.75 ms | 0.19 s | 1.07 s |

**M4 admission with the identifiability gate** [EMP-ours outputs/admit_rate.jsonl]:

| family | admission rate | mean CPU s per admitted world | max CPU s |
|---|---|---|---|
| M4-thermal | 0.36 | 12.4 | 33 |
| M4-regulatory | 0.20 | 41.5 | 104 |
| M4-mixed | 0.21 | 53.2 | 195 |

- **L2 worlds:** about 1 admitted per 1,209 seeds, at 137 CPU s per admitted world (529 under the split rule) [DOC
  crucible6/docs/status/CD_L2_family.md:218-222,454-462]. Re-admitting a known `seed_used` takes 12–20 s.
- **Process boundary overhead:** out-of-process stepping over C6F1 frames costs 2.84 ms per world-step, against
  ~1.0 ms in-process [EMP-ours boundary_demo.py].
- **Budget implication** [HYP, extrapolated]:
  - A 1,000-task predictive stream built from generated, unadmitted worlds plus a violation filter is about 22 min on
    one core.
  - A 1,000-task control stream with 20 random-length episodes per task is about 1 CPU-h of simulation at the
    boundary. The learner's compute dominates.

### 2.6 Task variation and shared mechanisms

**What varies per seed:**
- chemistry: atoms, species, reactions, energies, activation, catalysts;
- terrain, deposits, sources, sun and agent placement;
- from M2 on, each reaction's condition program `rx_cond` in a typed law language.

The family sets what the conditions read: heat, matter regulators, or a mix [CODE C6/gen/families4.py:17-31].
Mechanism identity levels are skeleton ⊂ ops ⊂ shape ⊂ exact, plus a network fingerprint
[CODE C6/law/structure.py:27,103,144]. **There is no stored mechanism id.** The mechanism record is an evaluator-side
convention [DOC crucible6/docs/INTERFACE_CONTRACTS_v4.md:280-286]; `stage8_proto.mechanism_record` builds it.

**Recurrence in 1,000 worlds per family** [EMP-ours outputs/stream_out.jsonl, stream.py 1000 8; ≈3,500 conditions per
family; "recur" = worlds containing a form already seen earlier in the stream]:

| family | skeleton distinct (recur) | ops distinct | shape distinct (recur) | exact distinct (recur) | network fp distinct |
|---|---|---|---|---|---|
| M4-thermal | 36 (967) | 302 | 714 (945) | 2,083 (781) | 969 |
| M4-regulatory | 37 | 417 | 2,449 (663) | 3,401 (90) | – |
| M4-mixed | 36 | 400 | 2,634 (594) | 3,117 (342) | – |

- In M4-thermal the top 5 skeletons cover 49.6% of conditions.
- Shared shapes across families: thermal & regulatory 30, thermal & mixed 25, regulatory & mixed 153.

**Controls for building streams** [EMP-ours split_check.py, stream_out.jsonl]:
- **Exact recurrence in a new layout.** Chemistry depends only on (ChemistryBudget, seed): the same seed gave the same
  chemistry in thermal and in mixed (50/50). Changing a layout knob (`rock_fraction`, `n_sources`, `deposit_fraction`)
  kept chemistry and `rx_cond` identical in 20/20 cases while terrain and deposits changed in 20/20. This yields exact
  mechanism recurrences with new surface statistics.
- **Held-out mechanisms.** `split_pair(cfg, "NOVEL-SKELETON", (salt,))` with a public salt gave 23 training vs 15 test
  skeletons with 1 overlapping. The overlap came from test worlds with split violations; filtering with
  `mechsplit.violations` (which admission already applies [CODE C6/gen/admission.py:178]) leaves 0.
- **Changing mechanisms and contradictory observations** [HYP, PLANNED]: keep the seed and layout but substitute
  another world's `rx_cond` on the simulator side.
  - The leak check showed such a swap is invisible at t=0, with observations identical until consequences diverge one
    tick later [EMP-ours leak_check.py]. It is therefore a clean "same appearance, different law" shift.
  - Validity of swapped worlds (admission, invariants) must be re-checked per swap.

**Stream prototype** (`stage8_stream_proto.py 100 256`, 130 s on one core) [EMP-ours]:
- 60 new tasks (NOVEL-SKELETON train side), 20 exact recurrences (layout B), 20 held-out (test-side skeletons);
- held-out skeleton overlap with training: 0;
- 59/59 new tasks share a shape with an earlier task;
- 20/20 recurrences have an identical network fingerprint;
- x has 2,003 dimensions (observation plus one-hot action); y is 21 four-bin labels (3 front cells × (K matter + heat)).
- **Caveat:** labels are 89% bin 0, so the plain next-tick target is weak. Prefer C6's near-gate discriminating queries
  (V2) as the supervised signal, or reweight.

### 2.7 What the learner sees; leaks

**Observation contents** [EMP-ours obs_fields.py]:
- an egocentric window: terrain, matter per species, heat, blocked, agents, signals; from v2 on also bonds, excitation,
  marks, messages, assay and records;
- a vector: own energy, Δenergy, last action and ok flag, carry, compass, heard symbols, profile, MEASURE readings.

**Withheld parameters.** Public params are `agent_profile, src_species, src_x, src_y, sun`; 37 keys are withheld
[EMP-ours leak_check.py; CODE C6/env/public.py:42].

**No leak of laws in observations.** Swapping `rx_cond`, `rx_activation`, `rx_delta_e` and `species_mu` with another
world's at the same state gave identical observations [EMP-ours].

**Caveats:**
- **Declared hidden-derived sensors:** `blocked` comes from `species_mass` and the v3/v4 `assay` channel from
  `rx_delta_e` [CODE C6/env/public.py:22-59].
- **Config identification:** observation layout (shapes, `n_actions`) identifies the config class. Keep K, view, symbol
  set and bandwidth fixed within a stream, or the shapes become a task id.
- **In-process reach:** a learner callback walking the Python call stack reached `rx_cond`, `seed` and `species_mu`
  [EMP-ours leak_check.py]. Hence condition (b) in §0.
- **Open C6 defects:** C6-ISO-16 (a 32-bit noise key is recoverable) and accepted residual timing channels of ≥2,000
  bit/s (D6-34). These matter only for adversarial learners.

### 2.8 Process boundary

**Recommended setup:**
- The simulator runs in a child process (C6 on its `PYTHONPATH`) wrapping `crucible6.iso.host.serve`
  [`aud2_scripts/c6_stage8/sim_server.py`].
- The learner process has only `crucible6_client` (stdlib + numpy, C6F1 frames) on its path and cannot import
  `crucible6`.

**Demonstrated** [EMP-ours boundary_demo.py]: the learner received only `hello{spec}`, `reset{grid,vec}` and
`step{grid,vec,reward,done,valid}`.

**Limits:**
- `host` serves actions only; v3/v4 worlds run with silent utterances.
- `host` writes `world_snapshot.npz` (hidden params) into its store. Keep that directory at mode 0700, outside any
  learner path.
- Under the same uid the boundary prevents accidents, not an adversarial learner: file and procfs access remain. This
  is sufficient for our own research learners.

**The C6 jail** (`iso/`: separate uid, chroot, Landlock, seccomp) works on this host (root, Landlock ABI 4). However, it
uses host-wide `/var/tmp/crucible6-jail` and uid claims in 0x5E000000, shared with the C6 team
[CODE C6/iso/fs.py:32-39,104-125]. Do not use it without coordinating with them and setting our own claims directory.

**Sealed sets:** `evalx/l2/sealed.py` defaults to a root-owned C6 path [CODE C6/evalx/l2/sealed.py:54]. Use our own
sealed root and our own salts.

### 2.9 Licensing and import constraints

**No license.**
- There is no `LICENSE`, `LICENSE.md` or `COPYING` at the repo root or in `crucible6/`, at either e44b251e or 8004e13fb
  (re-checked).
- The root `pyproject.toml` has no license field.
- The only third-party attribution is `learn/rnd.py:4` (Craftax/purejaxrl, MIT, "written, not copied").
- MASTER_SPEC asks to "pin versions, document licenses" [DOC crucible6/docs/MASTER_SPEC.md:748].
- **Consequence:** internal research use only.
  - Do not copy C6 files into `research/continual_learning/src/clr/`.
  - Import from the pinned archive at runtime.
  - Statistics and sealing code may be re-implemented from the idea, not vendored.

**Not forbidden.** C6 does not forbid external import. Its integrity rules apply to us as well: learners receive only
`env.observe`; sealed seeds and evaluator probes stay outside learner-readable paths [DOC
crucible6/docs/ARCHITECTURE.md:54-57].

**Using the git archive is safe for the C6 team.** `git archive` reads the shared object database; it neither writes to
nor reads the C6 worktree.

---

## 3. Crucible 4/5 mechanism worlds (fallback)

**Status:** numpy only; deterministic from a seed; no license.

**API** [CODE CR/research/tasks.py:149-174,256-269; CR/research/envs.py:45-207@c8db8c48a]:

```python
from crucible.research.tasks import make_task, train_stream, families_by
from crucible.research.envs import MechVecEnv
t   = make_task("scm_delay", seed, validate=True)          # validate=False: no reference/score (fast)
env = MechVecEnv([t, ...], reward_mode="legacy_shaped_reward")   # ALWAYS pass reward_mode (default differs C4 vs C5)
obs = env.reset()                    # float32 [n, 61]: 16 gauges+mask, 12 levers+mask, reward/rev/cost/funds/time
obs, r, done, info = env.step(a)     # a in [-1, 1]^[n, 12]
recs = env.drain()                   # net, score (0 = defaults, 1 = reference), success, half-episode scores
```

**Ground truth:** `crucible.mechanisms.base.build_engine(make_mechanism(family, mech_seed)).truth()` gives nodes, edges
(sign, lag, kind), regimes and motifs.

**Cost** [EMP-src sub-audit, scripts in aud2_scripts/c5/]:
- random episode 0.010–0.076 s;
- unvalidated task creation 0.003–0.11 s;
- validated task 1–9 s (CEM oracle);
- 100 `train_stream` tasks over 19 families: 3.7 CPU-s to build, 3.5 CPU-s to run.

**Variation:**
- 25 families: 8 scm, 10 abm, 7 techsys. Splits: train 7, val 7, test 11; techsys has no training family.
- Each seed redraws the graph, functional forms, parameters, defaults, which latents are observed, and opaque lever
  names. Slot positions carry no meaning across worlds [CODE CR/research/learner.py:33-34].
- Shared structure is therefore at the motif level only. Across 100 draws: distractor 52, costly 42, saturation 40,
  fork 35.
- `scm_regime` provides a shift inside an episode.

**Verification:** re-simulate the logged actions with `MechSim(make_mechanism(family, mech_seed), world_seed, …)`,
require a bit-identical net, then apply operator-side `Task.score` / `Task.success`. Same code, not an independent
implementation.

**Leak:** never use `MechExperienceEnv` (tool interface). It emits `task.id` publicly [CODE CR/experience/tier1.py:120]
(re-checked), and the hidden mechanism is a pure function of that id [EMP-ours aud2_scripts/c5/leak.py].

**Bar to beat:** C4/C5 `model_based` untrained (exact in-episode Bayesian regression) ties the scripted experimenter on
held-out families (+0.019 [−0.062, 0.097]) [EMP-src crucible/docs ow_learners_heldout.json].

---

## 4. Proposed Stage 8 streams for CLR [PLANNED]

All task metadata (seed, cfg, mechanism record, split) stays in the evaluator process. The learner sees only
observations (control) or `x` (predictive) plus its own reward or label.

**S8-P: predictive mechanism stream (primary; supervised; exact labels)**
- Task = one M4 world. M4-thermal first, because it has the cheapest admission and the most recurrence.
- Examples: (learner observation, action or plan) → simulator-computed outcome bins. Prefer C6 L2 near-gate
  discriminating queries; fall back to next-tick front-cell bins with class reweighting.
- Kinds, interleaved:
  - **new:** fresh train-side skeleton worlds;
  - **recurrence:** an exact earlier mechanism in a new layout;
  - **shape-sharing:** recorded automatically from fingerprints;
  - **held-out:** NOVEL-SKELETON test side with an evaluator-held salt, sealed;
  - **mechanism change / contradiction:** swapped `rx_cond` [HYP, needs a validity check];
  - **independent random facts:** chemistry-only variations.
- Length 100 → 1,000 tasks. Generation is about 1.3 s per task on one core with 256 examples per task (prototype). No
  admission is needed for a predictive stream beyond the violation filter, but record admission status.
- Metrics:
  - full R[t, i] over per-task held-out examples, plus worst-case forgetting;
  - forward transfer to held-out skeletons;
  - growth vs the number of distinct skeletons, shapes and exact forms (the directive's "growth vs independent
    mechanisms" asks for exactly this);
  - log-likelihood with a floor, as C6 L2 does.
- Baselines (reference, from C6, numpy): uniform, persistence, marginal, conditional marginal, k-NN over the learner's
  store; plus our own sequential fine-tuning, replay, joint training and analytic (RLS) learners.

**S8-C: control stream (secondary)**
- Intake/viability episodes over the C6 learnability ladder (levels 0→3) and the M3 families.
- Task shift = a new world pool or level. Retention = re-evaluation on earlier pools; held-out = sealed validation
  seeds minted after training (the C6 L1/L4 procedure).
- C6 PPO-RNN reference numbers for calibration:
  - L1-C: 86.0 net chem on level 0;
  - L4-T: PT-FT 45.94 vs scratch 0.10 on level 1.
- Cost is dominated by the learner. C6 needs about 50M steps for these PPO results, which is beyond our CPU lane for
  many tasks. Use S8-P first.

**Verification for both streams:** V1 replay verifier on a 10% random audit of episodes plus every reported best/worst
case; V2 exact targets; per-run receipts (pin SHA, source hashes, seed lists, commitment hash of the sealed set recorded
before scoring).

---

## 5. Adapter design for `research/continual_learning/src/clr/stage8/` [PLANNED; not written]

| module | role | process |
|---|---|---|
| `pin.py` | `C6Pin(sha, src_dir, gen_hash, l2_hash).materialize()` (git archive into `/tmp/claude-0/clr-repos/c6-<sha8>`) and `.check()` (hashes + golden world) | evaluator |
| `sim_server.py` | `Stage8Simulator`: `configure(TaskSpec)`, `reset`, `step(actions, utter)`, `queries()`. Keeps `seed_used`, params and action logs; never returns params | child process, C6 on its path |
| `client.py` | `Stage8Env.reset()/step()`, `Stage8Queries.next()/answer(probs)` over `crucible6_client.frames` | learner (numpy only) |
| `streams.py` | `TaskSpec(family, seed, layout, split, kind)`; `MechanismLedger` (task → skeleton/shape/exact/network/chemistry hash); `make_stream(n, recur_every, heldout_every, split_type, salt_id)`; `to_clr_stream()` yields learner-visible items only | evaluator |
| `verify.py` | `ReplayVerifier.verify(spec, log, claimed)`, `PredictionScorer` (wraps `evalx.l2.evaluate_P`), `IntakeScorer` | evaluator |
| `sealing.py` | salts in a 0700 directory, `mechsplit.register_salt`, commitment = sha256(json(sorted seeds)) recorded before scoring | evaluator |

Working prototypes of each piece are in `audit/aud2_scripts/c6_stage8/`:

| prototype | covers |
|---|---|
| `stage8_proto.py` | SimWorld, learner view, verifier, mechanism record |
| `stage8_stream_proto.py` | the stream |
| `sim_server.py` + `boundary_demo.py` | the process boundary |
| `l2_demo.py` | the queries |
| `recipe.py` | the minimal end-to-end run |

---

## 6. Copy-pasteable recipe (verified by the lead on 2026-12-08)

```bash
# 1. materialise a pinned private copy (reads the shared object DB only; never touches the C6 worktree)
SHA=e44b251e2274fcc171420f9186fbc67036c855c4      # or: git -C /workspace/agentrs-wt-clr rev-parse origin/feat/crucible-6-universe
S8=${SHA:0:8}; C6=/tmp/claude-0/clr-repos/c6-$S8
mkdir -p $C6 && git -C /workspace/agentrs-wt-clr archive $SHA crucible6 | tar -x -C $C6
# 2. run the end-to-end recipe (world -> learner-view rollout -> independent replay verification -> exact queries)
cd /workspace/agentrs-wt-clr/research/continual_learning/audit/aud2_scripts/c6_stage8
taskset -c 48-55,96-103 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
  PYTHONPATH=$C6/crucible6/src /workspace/venvs/clr/bin/python recipe.py
# expected (reproduced 2026-12-08, 1m47s wall / 17 s user):
# {"seed_used": 1, "params_hash": "80943834c5dfac0f", "ticks": 147, "obs": {"grid": [2, 7, 7, 36], "vec": [2, 183]},
#  "verified": true, "state_hash": "a901b9cad41f3a9c"}
# {"n_queries": 448, "P_primary": {"uniform": -1.3863, "persistence": -2.1099}}
# 3. optional: 100-task mechanism stream prototype (~130 s on one core) and the process-boundary demo
taskset -c 48-55,96-103 env OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$C6/crucible6/src:. /workspace/venvs/clr/bin/python stage8_stream_proto.py 100 256
```

```python
# Core of recipe.py (simulator/evaluator side; the learner would see only `obs`):
import numpy as np
from crucible6 import gen, ref, schema
from crucible6.config import WorldConfig
from crucible6.env import observe
from crucible6.env.public import public_params, sensing_v3
from crucible6.gen.families4 import family_config
from crucible6.kernel.canon import state_hash

cfg = family_config("M4-thermal")
params, s0, report, seed_used = gen.generate_admitted(cfg, 1)          # hidden params stay here
obs_of = lambda s: observe(np, cfg, public_params(params), s, sensing=sensing_v3(cfg, params, s))
Bw, s, log, rng = schema.utter_bandwidth(cfg), s0, [], np.random.default_rng(0)
for _ in range(cfg.horizon):
    a = rng.integers(0, schema.n_actions(cfg), cfg.n_agents).astype(np.int32)   # <- learner's action
    s, _ = ref.step(cfg, params, s, a, np.zeros((cfg.n_agents, Bw), np.int32)); log.append(a)
    obs = obs_of(s)                                                            # -> learner
    if not s["agent_alive"].any(): break

def verify(cfg_json, seed_used, actions, claimed_hash):                       # separate process in production
    c = WorldConfig.from_json(cfg_json); p = gen.generate(c, seed_used)
    x0 = x = gen.initial_state(c, p, seed_used)
    for a in actions:
        x, _ = ref.step(c, p, x, a, np.zeros((c.n_agents, schema.utter_bandwidth(c)), np.int32))
        assert ref.invariants(c, p, x0, x)["ok"]
    return state_hash(x, c) == claimed_hash
assert verify(cfg.to_json(), seed_used, log, state_hash(s, cfg))

from crucible6.evalx.l2 import evaluate as EV, predictors as PR             # exact prediction queries
res = EV.evaluate_P(cfg, [params], [s0], ["w0"], {"uniform": PR.UniformPredictor(),
                                                  "persistence": PR.PersistencePredictor()}, select_seed=7)
```

---

## 7. Risks and open questions

1. **Moving target.** C6 merges several times a day, and D6-88 starts a "discovery programme" that may change the
   generator. Pin, check the golden values, and never mix SHAs.
2. **Learnability.** No Crucible learner has learned the L2 mechanisms; the parametric heads are below uniform. S8-P with
   exact labels avoids the RL exploration bottleneck, but the labels are sparse (89% bin 0), so near-gate queries or
   reweighting are required.
3. **"Independent" verification shares simulator code.** A true second implementation needs the JAX backend (not
   installable here without approval) or our own re-implementation of the laws [HYP].
4. **No license.** Results that depend on C6 cannot be published externally without the owner's licence decision.
5. **Shared host resources.** Admission for the L2 and M4-mixed families costs minutes per world. Use the published
   development seeds or M4-thermal. Keep the 4-thread cap, and never use the C6 jail's uid claim space without
   coordination.
