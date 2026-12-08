#!/usr/bin/env python3
"""AUDIT-1 (Q11): instantiate CAM Live's learning modules on CPU at small width with random weights and run one
forward / backward / optimizer step with CAM's own learner recipe. Does NOT modify cam_live (imported read-only from
``cam_live/src`` on PYTHONPATH); never loads the 9B backbone or any run checkpoint.

Two instantiations:

A. ``full_api``: ``cam_live.nn.model.CamLiveModel`` from ``CamLiveConfig.debug()`` (TinyBackbone: a 2-layer random
   LM, d_model 64 debug core) + B's predict heads (``predict.heads.attach_heads``) + LCL heads
   (``predict.lcl.attach_lcl_heads``). Path: tokenize -> core_forward -> encode_actions / encode_goals /
   encode_queries -> decision_latent (+ CandidateAttention) -> GoalValueHead / OutcomeHead / FeatureMap -> loss ->
   torch.autograd.grad w.r.t. the learner's parameter groups -> per-group clip -> AdamW (CAM's grouping:
   weight decay 0.01 on >=2-D tensors only) -> FastBeliefState.update on phi. This is the existing CAM learning stack
   with text items (needs only ExperienceItem / ActionSpec / OutcomeQuery objects).

B. ``standalone``: the backbone-free CAM learner for controlled vector benchmarks: ExperientialCore + DecisionTrunk
   + FeatureMap + CandidateAttention + GoalValueHead (+ FastBeliefState / FastPrior) fed with ``TokenBatch`` built
   directly from observation vectors (``obs_proj`` / ``act_proj`` are the only non-CAM parts: they replace the
   semantic tokenizer). ``make_cam_baseline`` returns it; ``CamBaseline.step`` is one CAM-recipe update.

Usage:
  OMP_NUM_THREADS=4 PYTHONPATH=/workspace/agentrs-wt-clr/cam_live/src taskset -c 48-55,96-103 \
      /workspace/venvs/clr/bin/python audit/scripts/cam_baseline_probe.py [--out audit/cam_baseline_probe.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

torch.set_num_threads(4)

CAM_SRC = "/workspace/agentrs-wt-clr/cam_live/src"
if CAM_SRC not in sys.path:
    sys.path.insert(0, CAM_SRC)

from cam_live.nn.api import (GROUP_ADAPTERS, GROUP_EXPERIENTIAL, GROUP_HEADS, CoreState,  # noqa: E402
                             TokenBatch)
from cam_live.nn.core import ExperientialCore  # noqa: E402
from cam_live.nn.decision import DecisionTrunk, FeatureMap  # noqa: E402
from cam_live.nn.fast import FastBeliefState, FastPrior  # noqa: E402
from cam_live.predict.lc import CandidateAttention, GoalValueHead  # noqa: E402

# CAM Live's learner recipe (configs/cam_live.yaml optim + credit.learner.LearnerSettings defaults)
CAM_RECIPE = {"lr_experiential": 1e-4, "lr_heads": 3e-4, "weight_decay": 0.01, "betas": (0.9, 0.999),
              "clip_experiential": 1.0, "clip_heads": 1.0, "warmup_steps": 8, "fast_forgetting": 0.999,
              "fast_change_h": 12.0}


def adamw_cam(params: List[nn.Parameter], lr: float, wd: float, betas=(0.9, 0.999)) -> torch.optim.AdamW:
    """credit.learner.ContinualLearner._sync_optimizers: decay on >=2-D tensors, none on gains / biases."""
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": wd},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=betas)


def nparams(ps) -> int:
    return int(sum(p.numel() for p in ps))


# ================================================================================================ A: full API
def probe_full_api() -> Dict:
    from cam_live.config import CamLiveConfig
    from cam_live.contracts import ActionSpec, ExperienceItem, ItemKind, OutcomeKind, OutcomeQuery, Quantity
    from cam_live.nn.model import build_model
    from cam_live.predict.heads import attach_heads
    from cam_live.predict.lcl import LCLConfig, attach_lcl_heads

    t0 = time.time()
    torch.manual_seed(0)
    cfg = CamLiveConfig.debug()
    model = build_model(cfg)
    attach_heads(model)
    lcl = attach_lcl_heads(model, LCLConfig(enabled=True), seed=0)
    counts = model.count_parameters()
    kinds = [ItemKind.OBSERVATION, ItemKind.ACTION, ItemKind.OUTCOME, ItemKind.EVENT]
    B, T, N = 3, 6, 4
    ctx = [[ExperienceItem(kind=kinds[i % 4], text=f"episode {b} item {i} value {b * i}", ts=1000.0 + 30 * i + b,
                           quantities=[Quantity(f"m{i % 2}", float(b - i))] if i % 2 == 0 else [], ref=f"r{b}_{i}")
            for i in range(T)] for b in range(B)]
    acts = [[ActionSpec(action_id=f"a{b}_{j}", operation=f"tool.op{j}", target=f"t{j}") for j in range(N)]
            for b in range(B)]
    goals = [f"reach state {b}" for b in range(B)]
    queries = [[OutcomeQuery(query_id=f"q{b}", metric="success", kind=OutcomeKind.BINARY, horizon_s=60.0)]
               for b in range(B)]
    groups = model.param_groups()
    exp_p = [p for p in groups[GROUP_EXPERIENTIAL] if p.requires_grad]
    head_p = [p for p in groups[GROUP_HEADS] if p.requires_grad]
    params = exp_p + head_p
    before = [p.detach().clone() for p in params]
    model.train()
    tok = model.tokenize(ctx)
    out = model.core_forward(tok, None)
    e_a, a_mask = model.encode_actions(acts)
    e_g = model.encode_goals(goals)
    z = model.decision_latent(out.b, e_a, e_g) + lcl["lcl_attend"](e_a, out.h, tok.pad_mask)
    q_logit = lcl["lcl_value"](z)                                         # [B, N, M]
    ver_logit = lcl["lcl_verified"](z)[..., 0]                            # [B, N]
    e_q, q_mask, _, _ = model.encode_queries(queries)
    phi = model.features(z, e_q)                                          # [B, N, Q, F]
    y = torch.rand(B, N, 1).expand_as(q_logit)
    loss = F.binary_cross_entropy_with_logits(q_logit, y) + \
        F.binary_cross_entropy_with_logits(ver_logit, (torch.rand(B, N) > 0.5).float())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    got = {"experiential": sum(g is not None for g in grads[:len(exp_p)]), "heads": sum(g is not None for g in grads[len(exp_p):])}
    for p, g in zip(params, grads):
        p.grad = g
    gn = {}
    opts = {"experiential": adamw_cam(exp_p, CAM_RECIPE["lr_experiential"] / CAM_RECIPE["warmup_steps"], CAM_RECIPE["weight_decay"]),
            "heads": adamw_cam(head_p, CAM_RECIPE["lr_heads"] / CAM_RECIPE["warmup_steps"], CAM_RECIPE["weight_decay"])}
    for name, ps in (("experiential", exp_p), ("heads", head_p)):
        wg = [p for p in ps if p.grad is not None]
        gn[name] = float(torch.nn.utils.clip_grad_norm_(wg, CAM_RECIPE[f"clip_{name}"]))
        opts[name].step()
    names = {id(p): n for n, p in model.named_parameters()}
    delta = {"experiential": 0.0, "heads": 0.0}
    unchanged_with_none_grad = []
    for i, (p, b) in enumerate(zip(params, before)):
        d = float((p.detach() - b).pow(2).sum())
        delta["experiential" if i < len(exp_p) else "heads"] += d
        if grads[i] is None and d > 0:
            unchanged_with_none_grad.append(names.get(id(p)))
    sem = [n for n, p in model.named_parameters() if "sem_proj" in n]
    sem_changed = any(float((p.detach() - b).abs().max()) > 0 for (n, p), b in
                      zip([(names[id(q)], q) for q in params], before) if "sem_proj" in n)
    fs = model.new_fast_state()
    info = fs.update(phi[0, 0, 0].detach(), 1.0, OutcomeKind.BINARY)
    mean, epi, _ = fs.predict(phi[0, :, 0].detach(), OutcomeKind.BINARY)
    return {"ok": True, "seconds": time.time() - t0, "config": "CamLiveConfig.debug() (TinyBackbone, debug core d_model 64)",
            "param_counts": {k: counts[k] for k in ("frozen", "experiential", "adapters", "heads_total", "total_persistent_trainable")},
            "heads": counts["heads"], "shapes": {"b": list(out.b.shape), "h": list(out.h.shape), "e_a": list(e_a.shape),
                                                  "z": list(z.shape), "phi": list(phi.shape), "q_logit": list(q_logit.shape)},
            "loss": float(loss), "tensors_with_grad": got, "tensors_total": {"experiential": len(exp_p), "heads": len(head_p)},
            "grad_norm_preclip": gn, "weight_delta_l2": {k: math.sqrt(v) for k, v in delta.items()},
            "sem_proj_tensors": sem, "sem_proj_changed": sem_changed,
            "semantic_projection_frozen_flag": bool(model.exp.tokenizer.freeze_semantic_projection),
            "fast_state_update": {"surprise": float(info["surprise"]), "kl": float(info["kl"])},
            "fast_predict_mean": [float(x) for x in mean]}


# ================================================================================================ B: standalone
class CamBaseline(nn.Module):
    """Backbone-free CAM learner for vector benchmarks. obs [B, T, obs_dim] (+ time [B, T] seconds, pad [B, T]),
    candidate actions [B, N, act_dim], goal [B, goal_dim] -> value logits [B, N, M] and features phi [B, N, 1, F]."""

    def __init__(self, obs_dim: int, act_dim: int, goal_dim: int, d_model: int = 64, n_layers: int = 2, n_heads: int = 4,
                 d_ff: int = 64, n_slots: int = 4, n_features: int = 16, value_members: int = 3, hidden: int = 64,
                 seed: int = 0):
        super().__init__()
        g = torch.random.fork_rng(devices=[])
        with g:
            torch.manual_seed(seed)
            # the only non-CAM parts: they replace the semantic tokenizer / action and goal encoders
            self.obs_proj = nn.Linear(obs_dim, d_model)
            self.act_proj = nn.Linear(act_dim, d_model)
            self.goal_proj = nn.Linear(goal_dim, d_model)
            # CAM modules, as built by nn.model.ExperientialNet / predict.lcl.attach_lcl_heads
            self.core = ExperientialCore(d_model, n_layers, n_heads, d_ff, n_slots, state_every=2, gate_bias=-2.0)
            self.trunk = DecisionTrunk(d_model, d_model)
            self.feature_map = FeatureMap(d_model, max(8, d_model // 2), n_features)
            self.attend = CandidateAttention(d_model)
            self.fast_prior = FastPrior(n_features, prior_var=1.0, noise=0.5, noise_mode="nig")
            self.value = GoalValueHead(d_model, hidden, value_members, seed + 101)
            self.q_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.5)    # one outcome query ("value")

    def experiential_params(self) -> List[nn.Parameter]:
        mods = (self.obs_proj, self.act_proj, self.goal_proj, self.core, self.trunk, self.feature_map, self.attend,
                self.fast_prior)
        return [p for m in mods for p in m.parameters()] + [self.q_emb]

    def head_params(self) -> List[nn.Parameter]:
        return list(self.value.parameters())

    def forward(self, obs: Tensor, time_s: Tensor, pad: Tensor, acts: Tensor, goal: Tensor,
                state: Optional[CoreState] = None):
        B, T, _ = obs.shape
        tok = TokenBatch(x=self.obs_proj(obs) * pad.unsqueeze(-1), pad_mask=pad, time=time_s.to(torch.float64),
                         kind_ids=torch.zeros(B, T, dtype=torch.long), values=torch.zeros(B, T, 1, dtype=torch.float64),
                         value_mask=torch.zeros(B, T, 1, dtype=torch.bool))
        out = self.core(tok, state)
        e_a, e_g = self.act_proj(acts), self.goal_proj(goal)
        z = self.trunk(out.b, e_a, e_g) + self.attend(e_a, out.h, pad)
        phi = self.feature_map(z, self.q_emb.expand(B, 1, -1))
        return self.value(z), phi, out


def make_cam_baseline(obs_dim: int, act_dim: int, goal_dim: int, **kw) -> Dict:
    model = CamBaseline(obs_dim, act_dim, goal_dim, **kw)
    opts = {"experiential": adamw_cam(model.experiential_params(), CAM_RECIPE["lr_experiential"], CAM_RECIPE["weight_decay"]),
            "heads": adamw_cam(model.head_params(), CAM_RECIPE["lr_heads"], CAM_RECIPE["weight_decay"])}
    fast = FastBeliefState(model.fast_prior, forgetting=CAM_RECIPE["fast_forgetting"], change_h=CAM_RECIPE["fast_change_h"])
    return {"model": model, "optimizers": opts, "fast": fast, "step": 0}


def cam_step(bl: Dict, loss: Tensor) -> Dict[str, float]:
    """One CAM-recipe frequent update: per-group grads (autograd.grad), per-group clip, linear warm-up, AdamW."""
    m = bl["model"]
    groups = {"experiential": m.experiential_params(), "heads": m.head_params()}
    allp = groups["experiential"] + groups["heads"]
    grads = torch.autograd.grad(loss, allp, allow_unused=True)
    for p, g in zip(allp, grads):
        p.grad = g
    warm = min(1.0, (bl["step"] + 1) / CAM_RECIPE["warmup_steps"])
    out = {}
    for name, ps in groups.items():
        wg = [p for p in ps if p.grad is not None]
        out[f"grad_norm_{name}"] = float(torch.nn.utils.clip_grad_norm_(wg, CAM_RECIPE[f"clip_{name}"])) if wg else 0.0
        for pg in bl["optimizers"][name].param_groups:
            pg["lr"] = CAM_RECIPE[f"lr_{name}" if name == "experiential" else "lr_heads"] * warm
        bl["optimizers"][name].step()
        for p in ps:
            p.grad = None
    bl["step"] += 1
    return out


def probe_standalone() -> Dict:
    t0 = time.time()
    torch.manual_seed(0)
    B, T, N, obs_dim, act_dim, goal_dim = 8, 12, 5, 10, 6, 4
    bl = make_cam_baseline(obs_dim, act_dim, goal_dim)
    m = bl["model"]
    obs = torch.randn(B, T, obs_dim)
    pad = torch.ones(B, T, dtype=torch.bool)
    pad[0, 9:] = False
    time_s = torch.arange(T, dtype=torch.float64).expand(B, T) * 5.0 + 1000.0
    acts, goal = torch.randn(B, N, act_dim), torch.randn(B, goal_dim)
    before = [p.detach().clone() for p in m.parameters()]
    m.train()
    q, phi, out = m(obs, time_s, pad, acts, goal)
    y = torch.rand(B, N, 1).expand_as(q)
    loss = F.binary_cross_entropy_with_logits(q, y)
    st = cam_step(bl, loss)
    d = math.sqrt(sum(float((p.detach() - b).pow(2).sum()) for p, b in zip(m.parameters(), before)))
    info = bl["fast"].update(phi[:, 0, 0].detach(), torch.rand(B) * 2 - 1, "real")
    mean, epi, noise = bl["fast"].predict(phi[:, :, 0].detach(), "real")
    # carried state across calls (persistent slots)
    q2, _, out2 = m(obs, time_s + 100.0, pad, acts, goal, state=out.state)
    return {"ok": True, "seconds": time.time() - t0,
            "param_counts": {"experiential(incl. input adapters)": nparams(m.experiential_params()),
                             "core": nparams(m.core.parameters()), "trunk": nparams(m.trunk.parameters()),
                             "feature_map": nparams(m.feature_map.parameters()), "attend": nparams(m.attend.parameters()),
                             "value_head": nparams(m.head_params()),
                             "input_adapters(non-CAM)": nparams(list(m.obs_proj.parameters()) + list(m.act_proj.parameters())
                                                                + list(m.goal_proj.parameters()))},
            "shapes": {"b": list(out.b.shape), "h": list(out.h.shape), "q": list(q.shape), "phi": list(phi.shape),
                       "slots": list(out.state.slots.shape)},
            "loss": float(loss), **st, "weight_delta_l2": d,
            "fast_update": {"surprise": float(info["surprise"]), "kl": float(info["kl"]), "n": int(info["n"])},
            "fast_predict_mean_first": [float(x) for x in mean[0]],
            "carried_state_changes_value": float((q2 - q).abs().max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = {"torch": torch.__version__, "cam_src": CAM_SRC, "recipe": {k: (list(v) if isinstance(v, tuple) else v)
                                                                     for k, v in CAM_RECIPE.items()}}
    for name, fn in (("full_api", probe_full_api), ("standalone", probe_standalone)):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001 — report, do not hide
            import traceback
            res[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
    print(json.dumps(res, indent=1, default=str))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
