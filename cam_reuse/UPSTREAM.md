# CAM Reuse — upstream implementations: provenance, pins, licenses, reuse status

Every repository below was cloned at the pinned commit into `$CAM_REUSE_HOME/upstream/<name>` (treated as untrusted:
no install scripts run, no credentials in the environment). Code that CAM Reuse executes is vendored under
`cam_reuse/third_party/<name>/` byte-for-byte with the upstream LICENSE and a `SHA256SUMS` file.

| repo | pinned commit | license | used for | status |
|---|---|---|---|---|
| [Cerenaut/ARROW](https://github.com/Cerenaut/ARROW) (arXiv 2603.11395) | `cb05e7d97ed83c3cf6e528960db0da6868e29232` | MIT | **Path B core**: `Code/ARROW_and_DV3/Atari/{rssm,wm,ac,replay,vae}.py` vendored verbatim (`third_party/arrow`) | executed (CPU smoke verbatim + adapter; GPU training) |
| [NM512/dreamerv3-torch](https://github.com/NM512/dreamerv3-torch) | `6ef8646d807cd10ce0c88e10a7e943211e7fc44c` | MIT | Path B exploration: `exploration.py` `Plan2Explore` (`_train_ensemble`, `_intrinsic_reward`) vendored (`third_party/dreamerv3_torch`), math reproduced on ARROW's latent | executed |
| [microsoft/LMOps](https://github.com/microsoft/LMOps) `oel/` (arXiv 2603.16856) | `6f53ef41c951de0962bbf27fe3f5819eabc8ce0e` | MIT | **Path A**: `core_algos.kl_penalty` (consolidation loss), textgame v4 `EXPERIENCE_UPDATE_PROMPT`, `_truncate_experience` — loaded verbatim from the vendored sources by AST (`third_party/oel/*.orig`); experience parser, round format and teacher-context template re-typed (a few lines, cited) | executed |
| [danijar/dreamerv3](https://github.com/danijar/dreamerv3) | `e01491fad6434b2245a3b8ca201dd7faedcc458c` | MIT | maths reference for ARROW (JAX; not run) | inspected |
| [skezle/continual-dreamer](https://github.com/skezle/continual-dreamer) | `77f05bcebc56ad2f9bc22f82f6d4d02e62da87f6` | **none** (all rights reserved) | ideas only (reservoir + recency replay = ARROW's) | inspected, not used |
| [danijar/director](https://github.com/danijar/director) | `a6a649efedc25a9d194155682bf39163fba4b5a2` | **none** | goal autoencoder / manager-worker: portable onto ARROW (~300-400 lines) but not vendorable verbatim; deferred | inspected |
| [UT-Austin-RPL/amago](https://github.com/UT-Austin-RPL/amago) | `54c25ab6da9371614c47352f569a56c0fe938d3b` | MIT | competing model-free core; fixed discrete heads (p >= 1e-3 clip breaks masking) | inspected |
| [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2) | `332f19e4aba4bffe2dc736f45ea7f7bdc585903a` | MIT | competing core: `common/world_model.py` imported standalone with 4096-d obs and candidate embeddings (Q(z, e_k)) | executed (probe) |
| [lasgroup/SDPO](https://github.com/lasgroup/SDPO) (arXiv 2601.20802) | `7c457fc1b1f636ae794eb0362ba37d4743b06fbc` | Apache-2.0 | alternative consolidation loss `compute_self_distillation_loss` (core_algos.py:1085), pure torch | inspected; not yet run |
| [microsoft/agent-lightning](https://github.com/microsoft/agent-lightning) | `6d7f272806d0f210f6c98b32081adeccdeb343f7` (v1.0) / `6db3c73dc0af2e50fe80e56873a57c1703f1b2a7` (v0.x) | MIT | **mechanism II (strategic RL)**: LightningRL credit assignment - `verl/rollout_level_advantage.py` (`_broadcast_rollout_scalars`; advantage once per rollout, broadcast to every LLM call) and `verl/per_rollout_loss.py` (`normalize_advantages_by_rollout`, `compute_policy_loss_per_rollout_mean`) vendored verbatim (`third_party/agent_lightning`), loaded by AST in `path_a/rl.py` | executed |
| [volcengine/verl](https://github.com/volcengine/verl) | PyPI `verl==0.7.1` (wheel sha256 `0f7fb1dd...e216`) | Apache-2.0 | `utils/torch_functional.py` `masked_sum` / `masked_mean` (used by Agent Lightning's loss) vendored (`third_party/verl`); GRPO advantage `compute_grpo_outcome_advantage` taken from the pinned OEL fork of verl's `core_algos` (already vendored) | executed |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | release wheel `vllm-0.26.0+cu129` (2026-07-25) in its own venv | Apache-2.0 | rollout / evaluation engine for Ornith with runtime LoRA and sleep mode (`path_a/vllm_engine.py`); not vendored (a server process) | executed |
| [modelscope/AgentEvolver](https://github.com/modelscope/AgentEvolver) | `a5a8db8689d6493b028107dcb4c27415441581dc` | Apache-2.0 | self-questioning / ADCA attribution prompts (later) | inspected |
| [aiming-lab/SkillRL](https://github.com/aiming-lab/SkillRL) | `4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d` | MIT | skill-bank prompts (later) | inspected |
| [OSU-NLP-Group/ACuRL](https://github.com/OSU-NLP-Group/ACuRL) | `fec0b4aeedc72c1c411878849538391d04facf11` | **none** | curriculum ideas only | inspected |

Not used: the verl forks of OEL / OPCD / SDPO / AgentEvolver / SkillRL / ACuRL all pin transformers < 5.2, which
cannot load Ornith-1.5-9B (`qwen3_5`, needs >= 5.2); porting them to verl >= 0.8 + Ray + a flash-attn source build for
sm_86 was judged several days of work for no change in the learning mathematics, so the loss and prompt code is
vendored into a plain transformers + PEFT trainer instead.

## Backbone

`ornith-ai/Ornith-1.5-9B` @ `489cb97981b8654bcfcf30ce1f94ed1b62e07b53` (MIT per model card), `qwen3_5`: 24 Gated
DeltaNet + 8 attention layers, 8.95 B text parameters. Loaded as `Qwen3_5ForCausalLM` (text path) with transformers
5.24.0, flash-linear-attention 0.6.0 (`fla`), causal-conv1d 1.7.0 (built from source for sm_86). Embeddings through
CAM Live's own `build_backbone(...).embed` (taps 15/23/31, d = 12288), identical to CAM Live LC.

## Python environment (`$CAM_REUSE_HOME/venvs/cam-reuse`)

Layered on `/venv/main` (torch 2.11.0+cu128, numpy, triton — read-only, as CAM Live's own `.venv` layered on its
base). PyPI's torch 2.11 is a CUDA 13 build, which this host's 570 driver (CUDA 12.8 max) cannot run, so torch is not
reinstalled. Everything else is in `cam_reuse/requirements.lock.txt`; torch-dependent packages were installed with
`--no-deps` so the resolver could not pull a CUDA 13 torch.
