# CAM Numerical — upstream implementations: provenance, pins, licenses, reuse status

All repositories are cloned at the pinned commit into `$CAM_NUM_HOME/upstream/<name>` (default `/workspace/cam-num`),
treated as untrusted: each learner that runs third-party code gets its own venv under `$CAM_NUM_HOME/venvs/` and is
launched by `scripts/run_isolated.sh` with an explicit minimal environment (no GitHub / Vast / Hugging Face tokens,
offline Hugging Face, wandb disabled). Upstream code is used **unmodified**; CAM-specific glue lives in
`cam_numerical/src/cam_numerical/` and says so in its docstrings.

## Pins and status

| repo | pinned commit | license | framework | role in this workstream | status |
|---|---|---|---|---|---|
| [UT-Austin-RPL/amago](https://github.com/UT-Austin-RPL/amago) | `54c25ab6da9371614c47352f569a56c0fe938d3b` (v3.4.0) | MIT | PyTorch | **N1 learner**: long-context off-policy actor-critic on real trajectories (`amago.Experiment`, `Agent`, `TformerTrajEncoder`, `DiskTrajDataset`, egreedy exploration), unmodified, installed editable in `venvs/amago` | executed (N1) |
| [opendilab/LightZero](https://github.com/opendilab/LightZero) | `003772de4da58df09f11866c383446a5a841f1b0` | Apache-2.0 | PyTorch + C++/Cython MCTS | MuZero-family candidate: UniZero (`lzero/policy/unizero.py:488`, `obs_type='vector'`) is the only LightZero learner with in-episode memory; MuZero-MLP as memoryless control | audited; next (N3) |
| [google-deepmind/mctx](https://github.com/google-deepmind/mctx) | `428bfb7e1c931715cd3d74f9c65e9991afd86df8` | Apache-2.0 | JAX | search only (muzero / gumbel / stochastic policies; root-only `invalid_actions`) | audited; not adopted while the models are PyTorch (LightZero's ctree covers search) |
| [danijar/dreamerv3](https://github.com/danijar/dreamerv3) | `e01491fad6434b2245a3b8ca201dd7faedcc458c` | MIT | JAX | faithful reference for the ARROW fidelity audit | audited |
| [NM512/dreamerv3-torch](https://github.com/NM512/dreamerv3-torch) | `6ef8646d807cd10ce0c88e10a7e943211e7fc44c` | MIT | PyTorch | the only torch DreamerV3; candidate for the imagination arm (N2) | audited |
| [Cerenaut/ARROW](https://github.com/Cerenaut/ARROW) | `cb05e7d97ed83c3cf6e528960db0da6868e29232` | MIT | PyTorch | previous Path B core (vendored on `feat/cam-reuse`, `cam_reuse/third_party/arrow`, byte-identical to upstream `Atari/*.py`) | audited (fidelity table below) |
| [skezle/continual-dreamer](https://github.com/skezle/continual-dreamer) | `77f05bcebc56ad2f9bc22f82f6d4d02e62da87f6` | **none** | TF2 | reservoir + coverage replay ideas only | not usable verbatim |
| [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) | `332f19e4aba4bffe2dc736f45ea7f7bdc585903a` | MIT | PyTorch | decision-oriented latent model; MPPI is continuous-action | queued (needs a discrete / candidate planner) |
| [google-deepmind/acme](https://github.com/google-deepmind/acme) | `1bc05bea97b9…` | Apache-2.0 | JAX / TF2 | reference agents: IMPALA, R2D2, MPO, D4PG, PPO, RND; no V-MPO / NGU / MuZero / SF agent | audited |
| [google-deepmind/rlax](https://github.com/google-deepmind/rlax) | `036c859d6be1…` | Apache-2.0 | JAX (pure functions) | V-trace `vtrace.py:38`, Retrace `value_learning.py:445`, lambda returns `multistep.py:34`, transformed n-step Q `nonlinear_bellman.py:271`, categorical/quantile TD, MPO / V-MPO `mpo_ops.py:75,266`, NGU episodic novelty `exploration.py:155`, PopArt; no successor features | audited; portable line-by-line if needed |
| [google-deepmind/reverb](https://github.com/google-deepmind/reverb) | `a2a6c289def3…` | Apache-2.0 | C++ / pybind | replay tables + rate limiters (`rate_limiters.py:44,64`) | audited; not needed at current scale |
| [google-deepmind/scalable_agent](https://github.com/google-deepmind/scalable_agent) | `6c0c8a701990…` (2019) | Apache-2.0 | TF1 | IMPALA / V-trace reference (`vtrace.py:71,164`) | unmaintained; reference only |
| [google-research/seed_rl](https://github.com/google-research/seed_rl) | `0e1e0ac9178a…` (2022, archived) | Apache-2.0 | TF2 | centralised inference, R2D2, V-trace | archived; reference only |
| [ramanans1/plan2explore](https://github.com/ramanans1/plan2explore) | `f8ba930bf7d1…` | Apache-2.0 | TF1 | disagreement exploration | reference only (dreamerv3-torch has the torch version) |
| [danijar/director](https://github.com/danijar/director) | `a6a649efedc2…` | **none** | TF2 | hierarchical manager/worker | ideas only |
| [modelscope/AgentEvolver](https://github.com/modelscope/AgentEvolver), [OSU-NLP-Group/ACuRL](https://github.com/OSU-NLP-Group/ACuRL) (no license), [aiming-lab/SkillRL](https://github.com/aiming-lab/SkillRL), [microsoft/agent-lightning](https://github.com/microsoft/agent-lightning), [lasgroup/SDPO](https://github.com/lasgroup/SDPO), [microsoft/LMOps `oel/`](https://github.com/microsoft/LMOps) | as on `feat/cam-reuse` (`cam_reuse/UPSTREAM.md`) | | | policy-consolidation side: owned by CAM Reuse and the strategic-RL workstream | not duplicated here |

## Second environment: Crucible (this repository, `crucible/`)

Crucible 4.0 "OpenWorld" (CAM's own environment platform, imported in place, installed editable into `venvs/amago`):
`crucible.research.envs.MechVecEnv` (numeric, batched), `research.tasks.{train_stream, eval_tasks, families_by}`,
`research.learners.make` for its own reference learners. Rules followed: training only on the training seed range;
evaluation only on validation-split families / seeds at a fresh offset (400); the test families and the sealed sets
(`research/sealed.py`, salt in `~/.crucible`, access-logged) are never created, opened or evaluated here. Task cache:
`$CAM_NUM_HOME/data/crucible_cache` (`CRUCIBLE_CACHE`). Costs measured here: unvalidated task 0.00-0.05 s, step
0.09-0.37 ms; validated tasks seconds each (built once, 16 workers).

## Backbone

`ornith-ai/Ornith-1.5-9B` @ `489cb97981b8654bcfcf30ce1f94ed1b62e07b53` (public, MIT per model card), downloaded to
`$CAM_NUM_HOME/hf_home`. ServiceLab embeddings are CAM Reuse's cache (release `ckpt-camreuse-emb-servicelab-*`,
sha256-verified): CAM Live's `embed` (mean-pooled taps 15 / 23 / 31, standardised, d = 12288) of 922 texts, plus
Path B's fixed PCA projection (obs 128 / goal 32 / action 64).

## Python environments

* `venvs/amago`: `uv venv --system-site-packages` on `/venv/main` (Python 3.12.16, torch 2.14/2.15 cu132 for the
  RTX 4080 SUPER, sm_89, driver CUDA 13.2), `amago` editable from the pinned clone, `gymnasium==0.29.1` (AMAGO's
  pin). No FlashAttention build: AMAGO's `VanillaAttention` (exact attention) is selected explicitly.

## Audit 1 — fidelity of the previous ARROW adaptation to DreamerV3 (read-only, file:line in `$CAM_NUM_HOME/upstream`)

DV = danijar/dreamerv3, NM = dreamerv3-torch, AR = ARROW (vendored = upstream), AD = `cam_reuse/src/cam_reuse/path_b/arrow_agent.py`.

| property | reference | Path B | verdict |
|---|---|---|---|
| symlog inputs | DV `rssm.py:188,218` | AD:121-122 | kept (decoder plain MSE, minor) |
| twohot reward head, zero-init | DV `configs.yaml:98` | AR MSE `wm.py:59-66`; AD C9 twohot opt-in | restored by C9 only |
| twohot critic | DV `configs.yaml:101` | AR `ac.py:59-66` | kept |
| return normalisation (5-95 %, EMA) | DV `utils.py:16-91` persistent | AR `ac.py:208-220`, EMA reset every `train_ac_from_wm` call (`ac.py:199-200`) | partial |
| slow critic + regulariser | DV `utils.py:94-119`, `agent.py:420-422` | none | **lost** |
| value loss on replayed real returns | DV HEAD `repval_loss: True` (`agent.py:218-235,449-479`) | none | **lost** |
| continuation-weighted imagination losses | DV `agent.py:402,413,420` | AR losses unweighted (`ac.py:94,101`) | **lost**: states after an imagined terminal train at full weight |
| replay context / history | DV resumes RSSM latents from replay (`agent.py:94-99,312-340`), batch length 64 | WM windows of 16 from a zero state; imagination contexts of 4 frames (`ac.py:128-137`; AD:328-330) | **lost**: an episode needs ~20 decisions of belief |
| actor unimix 1 %, policy outscale 0.01 | NM `networks.py:714`, DV `configs.yaml:100` | none | lost |
| imagination starts | DV every replayed posterior (~32 / env step) | AD 4 / env step | 8x fewer |
| latent size | DV 32x64 / deter 8192; ARROW 32x32 / 512 | 16x16 / GRU 256 | much smaller |

Ranked explanations: (a) imagined returns above the achievable 1.0: no continuation weighting; latent without
enough history to know a component is already installed, so imagined repeats of the same install collect reward
again; nothing ties the critic to real returns. (b) no in-episode discovery on unseen worlds: no belief over the
whole episode (16-step windows, 4-step imagination contexts), train/act mismatch, policy collapse, scale.

## Audit 2 — LightZero / Mctx (read-only)

* UniZero (`lzero/policy/unizero.py:488`, `UniZeroModel`, `obs_type='vector'`) is the only LightZero learner with
  in-episode memory (KV cache of `context_length` tokens; long-memory recipe `zoo/memory/config/memory_unizero_config.py`:
  `sample_type='episode'`, `num_unroll_steps = game_segment_length`, `td_steps = game_segment_length`).
  Risks: a KV-cache miss silently restarts from the current observation (`world_model.py:1765-1773`); reanalysis
  roots have no history unless `contextual_reanalysis`; C++/Cython build is mandatory; DI-engine git pin; masks
  apply only at the root.
* MuZero / EfficientZero / Sampled / Gumbel / Stochastic MuZero with MLP models have no recurrence (frame stacking only).
* No LightZero model scores actions by semantic embeddings; Jericho maps valid actions to slots; PriorZero mixes LLM
  log-probabilities into the root prior. A candidate-scoring head is a moderate patch (`world_model.py` 6 call sites
  + per-step candidate storage + interior masking).
* Mctx: Apache-2.0, JAX; `RecurrentFn` embedding can carry the candidate set (interior masking possible); adds
  compile-free Gumbel search but no learner, replay or reanalysis.
