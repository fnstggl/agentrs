# DIRECTIVE Part 5 §30 integration symbols, verified at the pinned fork c8db8c48a (REHAB-A)

Method: `git -C /workspace/agentrs-wt-clr show c8db8c48a:<path>` (the worktree is a sparse checkout; nothing under
`/workspace/agentrs` was read). Every line below was located with `grep -n` on the blob at that commit and the
surrounding code was read. Blob SHAs of the files copied for the research model are in
`cam_rehab/common/camlive_c8db8c48a/PROVENANCE.json` (all byte-identical to the blobs: `verbatim: true`).
Paths are relative to `cam_live/src/cam_live/` unless stated. Tag for every row: [CODE file:line@c8db8c48a].

## 1. Symbols listed in §30

| § 30 item | exists | location @c8db8c48a | interface as read (abridged) |
|---|---|---|---|
| `nn/fast.py` | yes | 988 lines, blob 716f73ca9af5 | Bayesian last layer on phi: Gaussian / NIG / GLM (count, binary, time-to-event) updates, stabilised forgetting, CUSUM change detection |
| `FastBeliefState` | yes | `nn/fast.py:704` | `__init__(prior: FastPrior, *, forgetting=1.0, change_k=1.0, change_h=12.0, change_clip=9.0, change_forget=0.1, ...)` (:717); `reset(kind=None, prior=None)` (:739) re-snapshots the learned prior; `predict(phi, kind, ...) -> (mean, epistemic var, noise)` (:836); `update(phi, y, kind, ...) -> {surprise, kl, z2, change_detected, n, ...}` (:924); forgetting applied per update before absorbing a datum (:961-962); change detection flattens with `change_forget` (:965-972); `_flatten` (:902) |
| `model.new_fast_state()` | yes | `nn/model.py:312` | `new_fast_state(**kw) -> FastBeliefState(self.exp.fast_prior, forgetting=nn_cfg.fast_forgetting, change_h=nn_cfg.fast_change_h)` |
| `nn/model.py` | yes | 474 lines, blob ef1b5e7afc8d | `CamLiveModel(LatentModelAPI)` (:91); `decision_latent(b, e_a, e_g)` (:306); `features(z, e_q)` (:309) |
| `model.register_head` | yes | `nn/model.py:320` | `register_head(name, module, group=GROUP_HEADS) -> module`; group must be `heads`, `reward` or `experiential`; names unique, no '.'; idempotent for the same module |
| `learning_api.py` | yes | 151 lines, blob 2b08b5f1b674 | `DecisionBatch` (:28), `encode_decisions(model, store, records, *, ...)` (:58), `UpdatePlan` |
| `LossProvider` | yes | `learning_api.py:122` | Protocol: `name: str`, `timescale: str` (frequent / slow), `weight: float`, `eligible(record) -> bool` (:135), `loss(model, batch, store) -> (Optional[Tensor], Dict[str, float])` (:138); optional attributes used by the learner: `uses_batch`, `needs_latents`, `adapter_grad` |
| `credit/learner.py` | yes | 1927 lines, blob 49da18205bc7 | `LearnerSettings` (:69: batch 16, max_share 0.9, min_independent_outcomes 4, max_steps 8, fresh_fraction 0.25, warmup 8, ...); `ContinualLearner` (:316) |
| `ContinualLearner._frequent_update` | yes | `credit/learner.py:1408` | samples a shared replay batch (fresh share + strata) for batch-using providers, per-provider `autograd.grad` (`_collect`), max_share balancing (:1446-1453) on the experiential group only, per-group clip + warm-up lr + AdamW step (:1475-1481); no guard, no projection, no retention unless the retention provider is among `self.providers` |
| `ContinualLearner._project_update` | yes | `credit/learner.py:1202` | A-GEM-style projection of the post-AdamW displacement against each protected provider's gradient (up to 4 passes); used only by the slow (adapter) step |
| `run_providers` | yes | `credit/learner.py:380` | `run_providers(names, steps=1, budget_s=30, trigger="per-decision")`: temporarily sets `self.providers` to the named frequent providers only (:387-391) and calls `_frequent_update` per step: the retention provider is therefore excluded from per-decision steps (confirms audit claim 2). Called by `lcl_agent.py:634` with `steps_per_decision` (config `lcl.steps_per_decision: 3`, `configs/cam_live.yaml:208`; dataclass default 2 at `predict/lcl.py:85`) |
| `credit/retention.py` | yes | 288 lines, blob 551ea90145f9 | functional regularisation on stored reference outputs |
| `AnchorSet` | yes | `credit/retention.py:59` | `__init__(functions=None, *, max_per_family=256)`; default functions `latent_b`, `latent_z` (`latent_functions`, :47); `add(model, store, records, *, family=...)` (:80) stores reference outputs at add time (first come, per family cap); `penalty(model, store, exp_ids)` (:113): MSE relative to the mean square of the reference per function |
| `RetentionProvider` | yes | `credit/retention.py:152` | `LossProvider` "retention", frequent, `uses_batch=False`, `eligible` always False; `__init__(anchors, *, weight=1.0, n_anchors=8, ...)`; `draw()` evenly over families; `loss -> anchors.penalty` |
| `credit/checkpoint.py` | yes | 1885 lines, blob 658c3a77ff96 | `PromotionGates` (:783; defaults max_retention_drop 0.02, overridden by the agent to 0.1 / validation drop 0.5: `agent.py:327-328, 1363-1364`); `CheckpointManager` (:853); `promote` (:919); baseline = `self.promoted()` of the **same checkpoint root** (:948), comparisons only `if base is not None` (:972-991); `rollback` (:1001); `promote_learner` (:1147) clears optimizer state on rollback (`opt.state.clear()`, :1204) |
| `predict/lcl.py` | yes | 906 lines, blob a34449abd09e | `LCLConfig` (:78), `attach_lcl_heads` (:176), `LCLLoss` (:276; n-step targets bootstrapped from the online network under `no_grad`, :388-404, no target network), `RestartBetting` (:432), `tilt` (:519), `lcl_policies` (:536), `bet_increment` (:620), `LCLState` (:629; `alpha()` :654 = alpha_max x level(ordinary) x reliability) |

## 2. Stage A modules (used by the research copy, imported verbatim)

| module | location @c8db8c48a |
|---|---|
| `ExperientialCore` | `nn/core.py:157` |
| `DecisionTrunk` | `nn/decision.py:92` |
| `FeatureMap` | `nn/decision.py:137` |
| `GoalValueHead` | `predict/lc.py:137` |
| `CandidateAttention` | `predict/lc.py:155` (output projection zero-initialised) |
| `OutcomeHead` | `predict/lc.py:187` |
| `FastPrior` | `nn/fast.py:592`; `online_nll` (ALPaCA training signal) `nn/fast.py:649` |
| `LatentTransition`, `transition_nll` | `predict/world.py:516, 580` |

## 3. Schedule facts the research copy reproduces (also verified at c8db8c48a)

| fact | location |
|---|---|
| frequent learning is triggered when >= 4 independent matured units are queued; steps = min(8, units // 4) | `credit/learner.py:652-675` (`poll`) |
| replay batch: fresh share 0.25 of the triggering experience, then equal per-provider quotas from the store strata | `credit/learner.py:677-697` (`_sample`); strata mix `credit/replay.py:64` (recent 0.30, informative 0.20, success 0.125, failure 0.125, delayed 0.15, family 0.10) |
| one AdamW per group, weight decay only on >= 2-D tensors, warm-up per group | `credit/learner.py:414-441` |
| per-decision LCL steps after every decision's learning call | `lcl_agent.py:607-637` (`after_learn`) |
| promotion attempt every 24 matured frequent updates (LCL per-decision steps are not counted) | `agent.py:4237-4266` (`frequent_since_promotion += n_freq` of `learner.learn` only) |
| retention set = first 24 executed records of an objective; decision agreement = argmax of the policy head vs the reference frozen with the set | `agent.py:4273-4300, 4310-4338` |
| anchors added at objective close from the last 64 records | `agent.py:1520-1526` |
| fast state reset to the learned prior at warm start | `agent.py:4668` (`self.learner.reset_fast()`; `credit/learner.py:1248`) |

## 4. Discrepancies with the audit text

- The audit cites `credit/learner.py:380-400` for `run_providers`; verified at 380-403 (same function).
- The audit says LCL takes "3 steps per decision"; the dataclass default is 2 (`predict/lcl.py:85`) and the live
  config sets 3 (`configs/cam_live.yaml:208`). The research copy uses 3.
- `PromotionGates.max_retention_drop` defaults to 0.02 in `checkpoint.py:795`; the live agent passes 0.1
  (`agent.py:328`). The audit's "0.1 drop threshold" is the agent setting. The research copy uses 0.1 / 0.5.
- No other discrepancy found.
