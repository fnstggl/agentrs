# CAM audit and Crucible baseline choice (WS-CAM, Phase A)

Date 2026-12-08. Workstream WS-CAM, Crucible 6 discovery programme (directive Part I section 4; Part III sections 4, 5,
16 and 21; WORKSTREAMS_D.md). Development work only: nothing here is a confirmatory result.

**How this was read.** Every CAM branch was read with `git show <ref>:<path>` / `git grep <ref>`. The chosen commit
was also checked out as a new detached, write-protected worktree `/workspace/agentrs-wt-c6-cambase` at `190daabe6`.
Its own test file was run there, and so were the measurements in section 6, all on CPU lane 32-35/88-91 with 8
threads and `CUDA_VISIBLE_DEVICES=""`. Nothing ran inside `/workspace/agentrs`. No CAM branch was checked out or
committed to. No live CAM process, run directory, service, configuration, vault or credential was opened. No
pretrained backbone was loaded.

## 1. Verdict

* **Baseline: the pure-CAM superlearner core `agentrs.sl`, commit `190daabe6d2ea901df42c73c401ea16e0e9d93cc`**
  (branch `feat/superlearner`, tag `sl-exp-v18`, 2026-11-20).
  * The code under `src/agentrs/sl/` is byte-identical at that commit and on every later CAM branch:
    `feat/superlearner` b9f5e30be, `feat/superlearner-4`, `feat/cam-6.1`, `feat/cam-7.0` and `feat/cam-live`
    (`git diff 190daabe6 <ref> -- src/agentrs/sl` is empty).
  * The baseline hyperparameters are `configs/sl/base.yaml` at that commit: the Phase-1 base learner shared by every
    pre-registered arm.
  * The repository names this core "Superlearner (pure CAM)" and keeps it as the B0 baseline of later CAM work
    (`docs/CAM2_ARCHITECTURE.md:5,21` on `feat/superlearner-4`). CAM 6.1 lists it in the CAM lineage as "pure-CAM
    Superlearner" (`superlearner/docs/CAM61_RESULTS.md:16` on `feat/cam-6.1`).
* **Why this one (section 3).**
  * It is the only CAM version whose complete learning core runs on Crucible's grid-and-vector observations and
    discrete actions without changing a line of the network or the learner. Its world interface was built for that:
    egocentric image cells, named numbers and labelled discrete or slot actions. It already ran Melting Pot grid
    worlds that way.
  * It is from scratch (Track A).
  * Its evidence is the most rigorous in the lineage: 20 pre-registered hypotheses with mechanical verdicts,
    including negative and disproved ones, and ablations of every mechanism it has.
* **GPU verdict: the baseline does not need a GPU.**
  * It has 25,521,102 trainable parameters, all from scratch (computed, section 4.1).
  * On CPU (8 threads) in a real Crucible VecEnv: about 1.6 ms of acting per decision and about 14 ms of PPO update
    per learned transition (section 6).
  * CAM Live, the newest CAM, does require its 9.4-billion-parameter Ornith-1.5-9B backbone: every observation,
    action, goal and candidate proposal goes through it. Its own measurements are 16.6-32 s per decision on GPU
    (section 7). It was not chosen; section 7 says what running it would take.
* **Caveat that must travel with every CAM result.** The baseline's world model is only an auxiliary loss. It has no
  planner. Its ensemble disagreement is used nowhere. Its skills were measured as almost inert. Its recorded results
  are mostly negative or at-the-bar (section 5). Ablations are therefore possible only for the mechanisms that exist:
  world-model loss, episodic memory, cross-episode memory, skills, recurrence and trial objective. CAM-no-planning and
  a separate CAM-no-causal-prediction do not exist.

## 2. The CAM implementations

Parameter counts come from each version's own measured documents, except the baseline's, which was recomputed here.
"Results" means what each version recorded about itself.

| version | ref (head) / code | core | trainable params | pretrained model | observation / action interface | recorded results and failures (where) |
|---|---|---|---|---|---|---|
| CAM v1 | `feat/cam` 78a56e5d5; `src/agentrs/cam/{model,learner,train}.py` | token transformers, GRU belief, MLP multi-horizon dynamics (features, events, verified progress, termination, success), goal-value, 8 options, GRU grammar decoder; PPO+GAE + predictive losses | 12.82 M (`docs/cam.md` table) | none | environment-specific token grammars; "a new environment needs new tokens" (`docs/CAM2_ARCHITECTURE.md` 1.2) | product 0 % validation, 100 % bankruptcy (reward defect), the same in the no-world-model ablation (`docs/cam.md` "Product-family fix" on `feat/cam-v2`); planning only at evaluation (`docs/cam.md` "Honest limitations"); run outputs git-ignored |
| CAM-v2 / 2.1 / 2.2 | `feat/cam-v2` 948ba742f; `src/agentrs/cam/v2/` | RSSM (GRU + 16x16 categorical), twin-Q / expectile V, IQL / AWR / SAC, dream learner, Go-Explore archive (simulator snapshots), task contract with verifier milestones | 25.02 M (`CAM2_ARCHITECTURE.md` 1.1) | none | same token grammars | "CAM-v2's off-policy learners had not learned negotiation at matched budgets" (`docs/cam_hybrid.md`, `feat/cam-hybrid`) |
| CAM hybrid | `feat/cam-hybrid` fa602a7c0 | CAM-v2 + frozen Qwen3-0.6B / 4B encoder + bridge | CAM-v2 + bridge | Qwen3 | natural-language renderings | `docs/cam_hybrid.md` |
| **pure-CAM superlearner (baseline)** | `feat/superlearner` b9f5e30be; code **190daabe6** `src/agentrs/sl/` | hashed-symbol set-transformer perception, GRU belief, per-trial key/value episodic memory, 8 skills, pointer head over hashed labels, 3-member world-model ensemble as auxiliary loss; recurrent PPO | **25,521,102 (computed)** | none | generic `World`: tokens, named numbers, entities, egocentric image cells; labelled discrete or slot-grammar actions | pre-registered H1-H20, ablations, Melting Pot phase; section 5 (`docs/superlearner.md` at b9f5e30be) |
| CAM 2.0 | `feat/superlearner-4` (`src/agentrs/cam2/`, `docs/CAM2_*.md`) | 65 M CAM beside a frozen LLM, recurrent PPO + world-model loss | 65,242,894 | Qwen3-1.7B | MiniWoB / AppWorld tools | does not beat the frozen LLM; "world model and planning did not help" (`docs/CAM2_EXPERIMENTS.md` summary) |
| Superlearner 4.0 | `feat/superlearner-4` 58c18ce44; `superlearner/` | program controller over Crucible 3 tools, LLM grounding, meta-researcher | 19,667,591 (`superlearner/docs/STATUS.md`) | frozen LLM | internet / service tool calls | the hub returns held-out outcomes to the learner (`CAM61_RESULTS.md:23`, citing `world/core.py:259-278`) |
| CAM 6.1 | `feat/cam-6.1` 2ebe8f38f; `superlearner/src/superlearner/unified/` | structured-variable encoder, GRU + categorical RSSM, slot memory, action-effect heads, one-step imagination planner, program generator; Crucible 4 learner | about 3 M small / 3.6 M adaptive | none | Crucible 4 lever / gauge worlds | failed its success criterion; −0.236 vs the model-based baseline; memory test failed (`superlearner/docs/CAM61_RESULTS.md`) |
| CAM 7.0 | `feat/cam-7.0` f3cee12d5; `superlearner/src/superlearner/cam7/` | 0.53 M transformer + exact normal-inverse-gamma posterior + knowledge-gradient value of information | 0.53 M | none | levers and gauges only (`cam7/agent.py` `_Episode`: lever settings `x`, outcomes `(revenue, cost)`) | C-1, C-2a, C-4a demonstrated; C-2b-d, C-3a-c, C-4b-d failed (`superlearner/docs/CAM7_RESULTS.md`) |
| CAM 7.0 unified | `feat/cam-7.0-unified-complete` 3a8e0e7ae; `superlearner/src/superlearner/cam_unified/` | token-state transformer, particle belief, archive memory, learned reward; 1B-scale gates | not established | semantic LM channel | token sets | integration gates only; "0/147 engineering-complete" at creation (`superlearner/docs/CAM_UNIFIED_LEDGER.md`) |
| CAM Live | `feat/cam-live` c8db8c48a; `cam_live/` | frozen VLM backbone + LoRA + latent bridge + 50 M experiential core, fast Bayesian layer, world / transition / evaluator heads, latent planner, R_psi meta-learned reward, RUDDER / COCOA credit, LCL heads, continual learner, live harness | 81,469,430 trainable + 9,409,813,744 frozen (`cam_live/docs/MODEL_ARCHITECTURE.md:109-115`) | **Ornith-1.5-9B** | text records, tool calls proposed by the backbone | central question "not established"; CAM's learned score had weight 0 in every decision (`RESEARCH_REPORT.md:15-31`); LCL ServiceLab learning 6/8 vs 1/8 without updates (`LCL.md:64`); live objective 0 members |
| derived research branches | `feat/cam-reuse`, `feat/cam-numerical`, `feat/cam-superlearner`, `feat/superlearner-reval`, `research/cam-continual-learning` | CAM Live experiments; AMAGO / DreamerV3 comparisons around an Ornith critic; LCL re-validation ("no detectable difference from LCL alone"); continual-learning research framework (started 2026-12-08) | – | Ornith (most) | – | not separate architectures |

## 3. Choice of the baseline

### 3.1 Criteria

1. **Identifiable.** One commit, its own tests passing.
2. **Unmodified core.** The network and learner can run on Crucible's observation (egocentric grid + internal vector)
   and action space (configuration-resolved ids + symbols) with only an observation / action adapter.
3. **Track A.** No pretrained weights or language, so the comparison with random, recurrent PPO and a model-based
   learner is matched on priors (Part III section 21).
4. **The directive's mechanisms exist.** World model, causal prediction, planning, memory, weight updates, reusable
   behaviour; ideally as switches with prior measurements.
5. **Evidence.** Measured results, including failures, with records.
6. **Feasible.** CPU only, 8 threads, about 1e5-1e7 environment steps per learner seed.
7. **Isolated.** Importing it pulls in no live harness, network, browser, account or authorisation code.

### 3.2 Decision matrix

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| CAM v1 | yes | no: new tokens, env-defined features / events / verified progress heads | yes | WM, options; planning only at evaluation | weak, outputs uncommitted | yes | yes |
| CAM-v2 | yes | no: task contract with verifier milestones, Go-Explore needs simulator snapshots | yes | RSSM, dream learner, archive | off-policy arms did not learn | yes | yes |
| **pure-CAM superlearner** | **yes (14 pass, 4 skip, section 4.10)** | **yes (generic World; Melting Pot already ran)** | **yes** | WM (auxiliary), memory, skills; **no planner** | **strong: pre-registered, mechanical verdicts** | **yes (section 6)** | **yes (6 pure torch files)** |
| CAM 6.1 / 7.0 | yes | no: lever / gauge worlds; 7.0's whole decision rule is lever-specific | yes | 6.1: RSSM, slots, one-step planner; 7.0: exact Bayes + VOI | 6.1 negative; 7.0 partly positive | yes | yes |
| CAM 2.0 / hybrid / 4.0 / unified | yes | no | no (frozen LLMs) | – | mixed | GPU | 4.0: leakage hazard |
| CAM Live | yes | no: text records, backbone-proposed tool calls, goal text | **no (9.4 B frozen VLM)** | richest | mostly null; LCL positive with Ornith | **no (GPU, 16-32 s / decision)** | **no: `agent.py` (5,040 lines) is coupled to the live harness and authorisation, e.g. `agent.py:52` imports `auth_config_hash`** |

### 3.3 Why not the newer versions

* **CAM 7.0** has the best-documented positive results among the from-scratch versions. Its learner is the lever
  problem itself: lever settings, revenue and cost outcomes, posterior-optimal lever moves and single-lever probes.
  Fitting it to a grid world would replace its decision rule, so the result would not be CAM 7.0. Its idea of an
  exact fast posterior plus decision-relevant value of information is a candidate for a later `CAM-improved-*`
  hypothesis.
* **CAM Live** is the operator's current CAM, so it is the version the lead and the operator will expect.
  * It cannot be the *initial* baseline. Its competence lives in the frozen 9.4 B backbone. Its own research report
    says CAM's learned score had weight 0 in every decision under the selection rule in use, and that nothing
    measured shows CAM's experiential learning improving competence (`cam_live/docs/RESEARCH_REPORT.md:15-31`).
  * Running it on Crucible would mean rendering egocentric chemistry grids as text for a pretrained VLM, outside
    Track A, at GPU cost per decision (section 7).
  * Its learning modules are interleaved with the live harness. That harness is outside this workstream's safety
    boundary.
  * It is recorded as a possible later "CAM-Live (pretrained-prior track)", gated on the operator's GPU decision.

## 4. The baseline in detail

Paths are relative to `src/agentrs/sl/` at `190daabe6`. They are also the vendored copies under
`crucible6/src/crucible6/learners/cam/vendor/agentrs/sl/`, with identical line numbers.

### 4.1 Parameters (computed)

Measured by instantiating `SLCore(SLConfig(**base.yaml model))` on CPU with torch 2.14.1+cpu. Scratch script and
JSON: `/workspace/crucible6-runs/cam/measure_base.json`. Re-asserted in `tests/test_cam_adapter.py`.

| group | parameters |
|---|---:|
| perception (`perc`) | 13,457,856 |
| ↳ hashed symbol table `perc.emb` (65,536 x 192) | 12,582,912 |
| action-label table `act_emb` (65,536 x 128) | 8,388,608 |
| `act_mlp` | 33,024 |
| belief GRU | 1,187,712 |
| memory projections `mk` / `mv` / `mw` / `mq` | 24,640 / 66,048 / 385 / 24,640 |
| skills `hi` / `term` / embeddings `skill` | 273,800 / 141,697 / 256 |
| policy `query` / `slot` | 332,288 / 99,072 |
| value | 283,393 |
| world model `wm_next` (3 members) / `wm_aux` | 960,192 / 247,299 |
| `goal_tag` | 192 |
| **total (all trainable)** | **25,521,102** |
| dense part (excluding the two hash tables) | 4,549,582 |

This agrees with the 25.52 M in `CAM2_ARCHITECTURE.md` 1.1. With a single world family, only a few hundred rows of the
two hash tables are ever read: field names, labels and the family token. 83 % of the count is therefore address space,
not capacity. `skills: 1` gives 25,518,183.

### 4.2 Neural architecture

* **Observation.** `world.py:30` `Obs`: tokens, named numbers, image (H, W, 12) uint8, entities, optional text.
* **Featurizer.** `featurize.py:32` is parameter-free. Every symbol and field name is hashed twice with crc32
  (`featurize.py:20`, NB = 65,536 buckets at line 14): once qualified by family, once bare. Limits are at lines 15-17:
  64 tokens, 48 numbers, 112 entities of 16 features, image cells of 12 features, 24 candidates per slot, 5 hashes
  per label.
* **Perception.** `model.py:61-110`.
  * Embeddings: summed hash embeddings for symbols and names (`model.py:65`); symlog + Fourier value features for
    numbers (lines 66, 82-86); a linear layer for entities; a 2-layer MLP for image cells (line 68).
  * Image cells get a free learned position vector per index (line 69) plus a token-kind embedding (line 70).
  * A pre-norm 2-layer transformer with d = 192 and 4 heads, no convolution (lines 71-72), is followed by an
    attention-pooled query (line 74) to a 192-d observation embedding.
* **Goal.** The same perception plus `goal_tag` (`model.py:162`).
* **Belief.** A GRU of width 384 over (observation, goal, previous action label embedding, previous reward features,
  episode flags, last memory read) (`model.py:134, 192-205`).
* **Episodic memory.**
  * A per-row ring buffer of 256 key/value slots (`model.py:169-176`).
  * Writing happens every step, after the consequence, with a learned log-gate (`model.py:207-225`).
  * Reading uses attention with that gate (`model.py:197-202`).
  * The buffer is cleared at a trial start, kept across the episodes of a trial in modes full and gru, and cleared
    every episode in mode episode (`runner.py:420-430`).
* **Skills.** 8 learned 32-d embeddings (`model.py:141`), with a high-level policy `hi` and a termination `term`
  (lines 143-144). Termination is sampled every step and forced at an episode start; the new skill is sampled
  (`runner.py:201-211`).
* **Policy.** A query from (context, skill) (`model.py:146`) scores each candidate label embedding (pointer head,
  `runner.py:249`). Slot-grammar actions advance the query with a GRU cell (`model.py:147`, `runner.py:259-261`).
* **Value.** A head on (context, skill) (`model.py:148`).
* **World model.**
  * Three MLPs predict the next observation embedding from (belief, memory read, action embedding)
    (`model.py:151, 290-294`). One more MLP predicts reward, episode end and elapsed time (`model.py:152`).

### 4.3 Training objectives and weight updates

* **Algorithm.** Recurrent PPO over 32-step segments (`learner.py:181-238`).
  * Each segment row is replayed from its stored starting recurrent state, with the collection-time reset logic
    (`learner.py:64-152`), so log-probabilities are exact before the first gradient step.
  * The `mismatch` statistic checks that. Measured here: 4.0e-8.
* **Advantages and loss.**
  * GAE with λ = 0.95 and the semi-Markov discount (`learner.py:21-32`). With `episode_returns: true` the bootstrap is
    cut at every episode end (`learner.py:189-190`); this is the base learner since amendment 4.
  * Loss = clipped policy gradient + 0.5 × clipped value loss − 0.01 × entropy (action slots + 0.1 × skill) + wm_coef
    × world-model loss (`learner.py:212-215`). wm_coef is 0.5.
* **World-model loss** (`learner.py:136-144`): MSE of predicted symlog reward, plus BCE of predicted episode end,
  plus each member's MSE to the stop-gradient perception embedding of the next observation.
  * **The elapsed-time output `aux[:, 2]` receives no loss.** The `wm_aux` head is declared as "reward, done, dt"
    (`model.py:152`), but only columns 0 and 1 are trained (`learner.py:139`).
* **Optimiser.** Adam, lr 3e-4, eps 1e-5, on every parameter (`learner.py:47`). Gradient norm clipped at 1.0
  (`learner.py:223`). 2 epochs over minibatches of 32 rows, stopped early at KL 0.05.
* Weights change only through this update. There is no replay beyond the current segments, no imagination and no
  meta-learning.

### 4.4 Causal-prediction mechanisms

The world model is the only action-conditioned predictor. It predicts what an action changes in the next observation
embedding, the reward and the episode end, from the current belief and memory.

* **Use.** It is trained as an auxiliary loss. Nothing at decision time reads it.
* **Measured quality** (sl diagnostics, `docs/superlearner.md` "Diagnostics of the transferred core", b9f5e30be):
  * In-domain, a bizdev-trained model reaches next-embedding R² 0.95.
  * Transferred models predict the next state worse than copying the current one, R² −43.8 to +0.66. They carry
    reward and termination calibration, not dynamics.
* There is no explicit causal graph, intervention model or counterfactual estimator.
* **Exposure in Crucible.** The adapter exposes the world model as the v5 capability `predict_action_effect`. Under
  `predict_future` and `plan` the adapter reports *unavailable*; nothing new was built.

### 4.5 World model

The world model is the ensemble described in 4.2 and 4.4. Its documented role is "disagreement is the uncertainty
signal" (`model.py:15-16`). No code computes or uses the disagreement: `grep` finds the world model called only in
`learner.py:136`. All three members share the same inputs and targets, so the disagreement comes only from their
initialisations.

### 4.6 Planning

None. Actions come from one forward pass: perception → belief → skill → pointer policy (`runner.py:177-268`). There is
no search, rollout, imagination or candidate re-ranking. (CAM v1 re-ranked candidates only at evaluation; CAM 6.1 had a
one-step planner; CAM Live has a latent planner. None of them is in this baseline.)

### 4.7 Memory mechanisms

Four kinds:

1. the recurrent belief;
2. the episodic key/value buffer (4.2);
3. the current skill;
4. the weights themselves.

There is no lifelong external memory and no consolidation step. The adaptation modes are full, gru, episode and none
(`runner.py:26, 416-430`); sl used them as switches and as evaluation controls.

### 4.8 Reusable behavioural abstractions

The 8 learned skills. Measured: "the skill hierarchy is close to inert in the decision that dominates behaviour". The
mean pairwise Jensen-Shannon divergence between skills' first-slot distributions was 0.0000-0.0001 (sl diagnostics,
item 3).

### 4.8a Reward

`world.py:129-153` `RewardContract`: native reward + potential shaping on verified progress + verified success bonus −
time cost − violation cost. For Melting Pot, sl used native-only weights (`worlds/meltingpot.py`), and the Crucible
adapter does the same (section 5 of CAM_ADAPTER.md).

### 4.9 What is tested or measured, and what only exists

| mechanism | test (sl suite) | measured effect |
|---|---|---|
| exact segment replay in every adaptation mode | yes (`tests/test_superlearner.py`) | mismatch < 1e-4 in tests; 4e-8 here |
| PPO changes weights | yes | 93 of 99 tensors changed in one update here |
| world-model loss | diagnostic only | in-domain R² 0.95; no transfer; ablation inconclusive (n = 1) |
| ensemble disagreement as uncertainty | none | **unused** |
| elapsed-time prediction | none | **untrained (no loss)** |
| episodic memory | persistence test | ablation inconclusive (n = 1, −0.203) |
| skills | none | **near-inert** (JS ≈ 0); ablation mixed |
| familiarity gate (v16), per-world head bank (v17), source anchor (v18) | yes | off by default in base.yaml; not used here |

### 4.10 Its own test suite on CPU

At `190daabe6`, with `/workspace/venvs/crucible/bin/python -m pytest tests/test_superlearner.py tests/test_sl_anchor.py`
on lane 32-35/88-91: **14 passed, 4 skipped** in 78 s. The skipped tests need the Vending-Bench engine, which is not
installed. Nothing was installed into any CAM environment.

## 5. Previously verified results and known failures

Everything below is in `docs/superlearner.md` on `feat/superlearner` b9f5e30be: the pre-registered protocol of
2026-11-18 and 19 dated amendments, each registered before its runs. Verdicts are produced by `scripts/sl_report.py`.
The four worlds there are CAM's business simulators (negotiation N, product P, bizdev B), Vending-Bench (V) and
Melting Pot.

| item (doc line) | result |
|---|---|
| Throughput (l.148) | 75-83 interactions / s per lifetime, 8-10 jobs sharing one A6000 |
| Amendments 1-3 (l.88-125) | first runs invalid: stalling, then a degenerate "end early" optimum; fixed in the reward contract before any valid result |
| Amendment 4 (l.126-144) | trial-level (RL²) returns slowed mastery; per-episode advantages became the base learner; no-skills was better at 150 k on negotiation (23.6 % vs 12.5 %) |
| H6 (l.270) | **confirmed**: the contract fix makes bizdev learnable (validation progress 0.70-0.77 at 300 k vs 0) |
| H7 (l.277-289) | mixed: the curriculum lifts product out of learned inaction; success only in one seed |
| H8, H9 (l.326, 383) | **disproved** (Vending-Bench adapter fixes did not produce learning) |
| H10 (l.492) | **disproved**: negative transfer to bizdev (fromN −0.137, fromNP −0.211 AUC); exploration collapse in experienced agents |
| H11, H12 (l.623-690) | mixed: rehearsal keeps the old world at the new world's cost; the negative transfer lives in the transferred action heads |
| H13a / H13b / H13c (l.779, 957) | mixed / **confirmed at the bar** (−0.0499 vs ≥ −0.05) / mixed on replication |
| H14a (l.922) | **confirmed**: experience speeds early learning (+0.050 over 0-50 k on new seeds); late deficit replicates (scratch overtakes by about 100 k) |
| H14b (l.913) | mixed |
| H16 (l.973) | **confirmed at the bar** (+0.021 vs ≥ +0.02): two-world source with own heads learns bizdev faster than one-world; neither beats scratch over 300 k |
| H17a / H17b (l.1093, 1116) | mixed |
| H15 (l.1194) | **disproved** (breadth hurts in Melting Pot). Nearest-world transfer beats scratch: ΔAUC +14.73 [90 % CI +8.05, +21.40], "the first measurement in the project where experience beats scratch over the whole learning budget" |
| H18 (l.1274) | **disproved** (the late deficit is not the step size) |
| ablation transfers (l.1162-1192) | bimodal outcomes; "world model, external memory, skills and the trial-level objective are not separable from seed noise in transfer" (n = 1 each) |
| diagnostics (l.822-866) | world model carries no transferable dynamics; no plasticity loss; skills near-inert |

**Where CAM has not been shown to do anything.** No result shows CAM discovering a mechanism faster than a simpler
learner. No result shows its world model or memory improving outcomes beyond seed noise. No result shows its skills
mattering. The positive results are learnability after reward-contract fixes (H6), early-window transfer (H14a, H16)
and nearest-world transfer in Melting Pot (H15). They were measured on that code. They have not been re-run here.

## 6. Compute (measured on CPU)

Two measurements, both development:

* sl's own `Runner` + `PPO` on a synthetic Crucible-shaped world
  (`/workspace/crucible6-runs/cam/measure_base.json`, before the adapter's compact image layout);
* the adapter in a real Crucible `VecEnv` (`/workspace/crucible6-runs/cam/bench_crucible_16w.json`): default v1 world,
  16 worlds x 4 agents = 64 actors, 70 steps, 2 updates.

| quantity | sl Runner, 196 image cells | adapter in Crucible, 100 image cells |
|---|---|---|
| FLOPs per decision (forward) | ≥ 0.31 GFLOP (counter then missed the CPU attention kernel) | 0.192 GFLOP |
| CPU s per decision (batched over 64 actors) | 3.8 ms | 1.58 ms act + 0.14 ms observe (env step 0.71 ms) |
| FLOPs per learned transition (2 epochs fwd+bwd + world model) | ≥ 1.86 GFLOP (same caveat) | 1.17 GFLOP |
| CPU s per learned transition | 22.6 ms | 14.0 ms (28.5 s per update of 2,048 transitions, 4 gradient steps) |
| PPO replay mismatch | 4.0e-8 | 4.0e-8, 4.2e-8 |
| peak RSS | 6.1 GB | 4.1 GB |

* **Throughput.** About 60 learned environment steps per second per 8-thread lane (16.4 ms per actor-step,
  including the environment): 1e6 steps in about 4.6 h; 1e7 in about 1.9 days.
* **Feasibility.** That is feasible for Phase 2 at 1e5-1e6 steps per seed. 1e7 per seed needs several lanes or
  accepted wall time. It is slower per step than the JAX recurrent-PPO baseline.
* **Excluded.** The FLOP counts cover matmul, attention and encoder-layer ops (`learners/cam/util.py`). Elementwise ops
  are not counted.

## 7. GPU requirement: verdict

* **Baseline (pure-CAM superlearner).** No GPU is needed. The baseline was trained on a GPU (A6000) originally, but
  nothing in it requires one. The tests and the adapter run with `CUDA_VISIBLE_DEVICES=""`.
* **CAM Live, if the lead or operator want it run in Crucible.** It genuinely requires the 9.4 B backbone. Figures
  below are from CAM Live's own documents; they were not re-measured here, and the 9B model was not loaded.
  * **Memory.** Frozen Ornith-1.5-9B has 9,409,813,744 parameters, about 18.8 GB in bf16 for weights alone
    (`MODEL_ARCHITECTURE.md:109`). Its live configuration is a two-GPU one (`configs/cam_live_lcl_2gpu.yaml`). Proposal
    prefills ran out of memory on a 24 GB GPU until they were serialised (`CAM_LIVE_LEDGER.md:764`).
  * **Time.** 16.6 s per decision in a 40-decision staging run (`CB.md:261`); 32 s per decision, "about 110 decisions
    per hour uncontended" (`CB.md:869`).
  * **Scale.** 1e5 Crucible decisions would take about 19-37 GPU-days per learner seed, before any learning compute.
  * **Track and safety.** It would be a pretrained-prior (not Track A) variant. It would need a harness-free adapter
    over `cam_live`'s `nn` / `predict` / `credit` modules, and GPUs 2-3, which need the operator's authorisation.
  * **Without the backbone, nothing CAM-Live-like remains.** Actions and goals are encoded only through the backbone
    (`learning_api.py` `encode_decisions`: `model.encode_actions`, `model.encode_goals`), and so are text items and the
    candidate proposals. A tiny stand-in backbone would turn it into a different, untested model.

## 8. Verified versus assumed

* **Verified here.**
  * The code identity: `git diff` and the sha256 / git blob manifest, tested.
  * The parameter count.
  * Its own test suite on CPU: 14 passed, 4 skipped.
  * Exact replay through the adapter (mismatch 4e-8).
  * Weight change under update.
  * CPU compute per decision and per update, development measurements.
  * The absence of planning and of any use of the disagreement or elapsed-time outputs: read in the code.
* **Taken from the records, not re-run.** Every result in section 5. CAM Live's timing and memory (section 7). The
  other versions' parameter counts and results (section 2).
* **Assumed.**
  * That a business-simulator / Melting Pot learner configuration (base.yaml) is a fair starting point for Crucible
    worlds.
  * That the adapter's observation layout (CAM_ADAPTER.md section 3) loses nothing relevant, beyond 8-bit
    quantisation; no saturation was observed in the measured run.

## 9. Open questions for the lead

1. Accepting a baseline that has no planner. The alternative is to wait for GPU authorisation and a harness-free CAM
   Live track.
2. Whether Crucible will run same-world multi-episode trials. Only then do CAM-no-cross-episode-memory and
   CAM-trial-objective differ from the baseline.
3. Whether to register `CAM-improved-v1` hypotheses from the lineage, after the baseline has numbers:
   * CAM 7.0's exact posterior + value of information;
   * CAM 6.1's one-step imagination;
   * using the ensemble disagreement for exploration.
