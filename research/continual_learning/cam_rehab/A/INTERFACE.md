# CAM research copy: interface for REHAB-B and later teams (REHAB-A, session 2)

Status: v1.2 (v1.1 + correction: non-parameter learned state is written outside `apply_step`, see §2; v1.1 = v1 + evaluation-policy switch, measurement calls; implementation in `cam_rehab/common/camrehab/`). Changes are announced at the top of this
file with a version bump. Nothing here is deployed; nothing imports live CAM. The CAM modules are the byte-identical
research copy in `cam_rehab/common/camlive_c8db8c48a/` (blob SHAs in its `PROVENANCE.json`).

## 0. Running

From the research root (`research/continual_learning`):

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHONPATH=src:cam_rehab/common taskset -c <your cpu> /workspace/venvs/clr/bin/python <script>
```
`camrehab` sets `torch.set_num_threads(1)` on import unless `CAMREHAB_THREADS` is set.
Smoke test: `python -m camrehab.selftest` (about 1 minute on one CPU).

## 1. Model: `camrehab.model`

```python
from camrehab.model import ModelConfig, CamResearchModel
cfg = ModelConfig(seed=0)            # d_model 64, 2 layers, 4 heads, d_ff 128, 4 slots, F 16, head hidden 64
model = CamResearchModel(cfg, raw_dims)   # raw_dims from the environment: camrehab.envs.RAW_DIMS
```

Data flow (same tensor contract as `cam_live.nn.api`, CAM modules unmodified):

```
item raw vectors --FrozenProxy (fixed random tanh features; stands in for backbone embedding + detached sem_proj)-->
  VectorTokenizer (trainable content / kind / value channels) --> TokenBatch --> ExperientialCore --> h [B,T,D], b [B,D]
candidate raw --FrozenProxy--> act_enc --> e_a [B,N,D];  goal raw --FrozenProxy--> goal_enc --> e_g [B,D]
z = DecisionTrunk(b, e_a, e_g) + CandidateAttention(e_a, h, pad)                    [B,N,D]
phi = FeatureMap(z, q_emb) (unit norm, last coordinate constant)                     [B,N,1,F]
heads: lcl_value (GoalValueHead, 3 members) [B,N,3] logits; lcl_verified (OutcomeHead) [B,N];
       world (OutcomeHead, Gaussian next-observation change) ; transition (LatentTransition, b_next)
fast layer: FastBeliefState(FastPrior) on phi, outcome kind "real" (verified progress)
```

Main calls:
- `model.decide_forward(batch: DecisionInputs) -> DecisionOut` (fields `b, h, pad, e_a, e_g, z, phi, q_logit,
  ver_logit`). `DecisionInputs` is built by `camrehab.store.make_inputs(records_or_views, ...)`.
- `model.param_groups() -> {"experiential": [...], "heads": [...]}` — the two learner groups of live CAM.
- `model.module_groups() -> {name: [param names]}` — the fine-grained groups used for ablations and mapped to the
  ~86 M live parameters (table in `cam_rehab/A/RESULTS.md` §ablations): `tokenizer, core_blocks, core_state,
  encoders, trunk, feature_map, lcl_attend, fast_prior, lcl_value, lcl_verified, world, transition`.
- `model.new_fast_state()` — as `CamLiveModel.new_fast_state` (forgetting 0.999, change_h 12).
- `model.features(z)` -> phi; `model.frozen_parameter_names()` lists the fixed proxy (buffers, never trained).

## 2. Learner and faithful update schedule: `camrehab.learner`

```python
from camrehab.learner import ScheduleConfig, CamLearner
L = CamLearner(model, store, ScheduleConfig())
```
`ScheduleConfig` defaults are CAM Live's values at c8db8c48a (see `cam_rehab/A/SYMBOLS.md` §3): AdamW lr 1e-4
(experiential) / 3e-4 (heads), wd 0.01 on >= 2-D tensors, clip 1.0 per group, 8-step warm-up, batch 16 with fresh
share 0.25, trigger >= 4 independent matured units, max 8 steps, max_share 0.9, LCL 3 steps per decision with batch
12, gamma 0.9, n-step 3, online bootstrap without target network, retention on 8 anchors in matured steps only,
promotion every 24 matured frequent updates with max validation drop 0.5 / max retention drop 0.1, rollback clears
optimizer moments, fast forgetting 0.999, fast state reset at warm start, optimizer moments carried across warm starts.

Every parameter write goes through ONE method, `CamLearner.apply_step(grads_by_provider, trigger, providers)`
(balancing, clipping, warm-up lr, AdamW incl. weight decay, logging). The other writes are `rollback()` (load of the
promoted state) and `load_state_dict()`. REHAB-B's unified learning operator should subclass `CamLearner` and override
`apply_step` (and `rollback`) — there is no other write path **for neural parameters** (verified on 1,611 agent events:
`results/cam_rehab/A/write_path_check.json`). **Correction (v1.2, D-REHABB-1): learned NON-parameter state is written
outside `apply_step`** and must be governed separately (table below). Each applied step appends a row to
`L.update_log` (trigger, providers, per-provider losses / metrics incl. LCL `y_mean` and `verified_pos`, gradient
norms by group and by provider, weight-delta norms by group and by module group, probe drift of b).

Learned non-parameter state and where it is written (all of it changes behaviour or learning; none passes through
`apply_step`):

| state | influence | written by |
|---|---|---|
| LCL betting tests, reliability, reward scale sigma (`CamAgent.lcl_state`, CAM's `LCLState`) | sets decision authority alpha and the tilt scale | `CamAgent._on_verified` -> `LCLState.mature` (+ `pending` in `_after_decide`) |
| fast Bayesian posterior (`CamLearner.fast_state`) | p / VOI predictions (not used for selection here) | `CamAgent._on_verified` -> `CamLearner.fast_update`; reset in `warm_start` / `rollback` |
| retention anchors (`CamLearner.anchors`: reference b, z, records) | retention penalty targets | `CamAgent.end_episode` -> `AnchorSet.add` |
| retention sets + reference choices (`CamLearner.retention_sets`) | promotion-gate retention metrics | `CamLearner.freeze_retention_set` (from `promote`) |
| promotion history / promoted snapshot (`CamLearner.ckpt`) | rollback target, gate baseline | `CamLearner.promote`; replaced in `warm_start` |
| optimizer moments and schedule steps | update size | `apply_step` (AdamW), cleared in `rollback` |
| experience store, replay / provider RNGs, agent action RNG | which data are replayed; which actions are sampled | `CamAgent` events, `ExperienceStore`, `LCLProvider` / `FastPriorProvider` |
| context / retrieval memories (`BaseAgent.ctx`, `.retr`) | context-proxy prior p_base, retrieval values | `BaseAgent.verified` |

Schedule entry points (called by `CamAgent`, usable directly):
- `L.run_providers(["lcl"], steps=3)` — per-decision steps (only the named providers: no retention, as live).
- `L.poll() -> Optional[UpdatePlan]`; `L.learn(plan)` — matured-outcome frequent updates with all providers
  (`lcl, world_model, fast_prior, retention`).
- `L.maybe_promote(reason)` / `L.promote(reason) -> dict` — CAM's gate on CAM's own held-out losses and retention
  sets, against the last promoted state **of the current run** (live behaviour); refused -> rollback.
- `L.warm_start(run_id)` — new run: new promotion history (no baseline), fast state reset to the learned prior,
  experience store fresh except retention-set records, anchors kept, optimizer moments kept.
- `L.fast_state` — the FastBeliefState; `L.fast_update(phi, y)` absorbs a matured outcome.

## 3. Agents (learner process side): `camrehab.agents`

All agents implement the same event API (called by the evaluator through `camrehab.harness.LearnerHandle`):
`begin_run(info)`, `begin_episode(info)`, `decide(payload) -> {"index": i, ...}`, `result(payload)`,
`verified(list_of_events)`, `end_episode(info)`, `end_run(info)`, `set_mode({"learning": bool, "explore": bool})`,
`predict({"queries": [...]}) -> list of per-candidate predictions`, `diagnostics()`, `save(path)`, `load(path)`.
Conditions (`camrehab.agents.make_agent(condition, **kw)`):

| condition | policy | learns weights |
|---|---|---|
| `frozen` | uniform over proposals (frozen-backbone prior proxy) | no |
| `context` | in-context proxy: kernel estimate over the last 24 decisions in the context window | no |
| `retrieval` | kNN over the whole episodic store, tilt alpha 4 | no |
| `parametric` | LCL tilt of uniform by U = Q + P_verified at fixed alpha 4 (CAM's `alpha_fixed` evaluation switch) | yes |
| `combined` | LCL tilt of the context proxy by mean(U_param, U_retrieval) at alpha 4 | yes |
| `cam_live` | existing CAM: tilt of the context proxy, alpha = 4 x level(ordinary betting test) (starts at 0), probe 0.1 / experiment 0.15 | yes |
| `param_init` | as `parametric` with the update schedule disabled (parametric knowledge at its initial state) | no |

`CamAgent.learner`, `.model`, `.lcl_state` are public attributes (for REHAB-B's subclasses).
Measurement calls on `CamAgent` (all through the handle): `analyze()` (weight norms / stable and effective rank per
module group), `activation_stats({"queries"})` (dormant SwiGLU units, effective rank of b / z / phi),
`supervised_probe({...})` (fresh-target fitting on a COPY of model + optimizer: direct functional plasticity),
`reset_groups({"groups": [...]})` (reset-to-init ablation), `dump(dir)` (update / promotion / decision logs as JSON
lines), `save(path)` / `load(path)` (weights, optimizer moments, schedules, fast state, LCL betting state).
`set_mode({"learning": False, "explore": False, "policy": "learned"})` evaluates LCL's pi_L at full authority instead
of the ordinary policy (evaluation only; never used while learning).

## 4. Environment and sealed evaluator: `camrehab.envs`, `camrehab.harness`

```python
from camrehab.envs import EnvConfig, Evaluator
from camrehab.harness import LearnerHandle
ev = Evaluator(EnvConfig(regime="informative"), n_families=6, sealed_seed=..)   # holds all ground truth
h = LearnerHandle("subprocess", condition="cam_live", agent_kw={...}, cpu=102)       # separate OS process
ev.run_block(h, family=0, n_episodes=40)         # learning episodes (public events only)
ev.heldout_eval(h, family=0, n_episodes=24, policy="ordinary")   # learning off; sealed episodes, common random
                                                 # numbers; verified success, return, normalised return (0 = random,
                                                 # 1 = true-model planner)
ev.prediction_eval(h, family=0, n_states=64)     # learner returns predictions; truth stays in the evaluator
camrehab.metrics.prediction_metrics(**ev.prediction_eval(h, 0, 48))   # evaluator-side scoring
```
Environment: goal-reaching on `clr.worlds.WorldFamily` (4 observed variables, 2 action dims, typed mechanism library);
a task family = one mechanism assignment (variant); each episode = one objective: reach |s_j - tau| < tol within 6
decisions, choosing among 6 proposed actions per decision. Verified outcomes (success, progress, "new verified
progress") are delivered with a lag of 2 decisions (pending = unlabelled, as live). Regimes: `informative` (reachable
targets, tol 0.3), `sparse` (live-like: unreachable targets, tol 0.05, "new" = success, so targets are ~0).
The learner never receives mechanism ids, variants, sealed seeds, true values or scores.

Experiment scripts that use this API end to end: `cam_rehab/A/scripts/a1_lifetime.py` (warm-started lifetime),
`a2_usefulness.py`, `a3_plasticity.py`, `a4_ablation.py`; shared helpers `expkit.py` (resumable cells).
