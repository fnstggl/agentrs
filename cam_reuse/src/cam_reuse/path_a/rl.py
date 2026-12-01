"""Experience-driven policy optimisation of Ornith over multi-step agent trajectories (CAM Reuse, Path A, mechanism II).

Upstream pieces, loaded by AST from verbatim copies (provenance in ``third_party/*/PROVENANCE``):

* GRPO advantage - ``compute_grpo_outcome_advantage`` (verl core_algos, via the pinned OEL fork microsoft/LMOps oel
  @ 6f53ef41): a rollout's return standardised against the other rollouts of the same task (group);
* LightningRL credit assignment - Agent Lightning @ 6d7f2728 ``rollout_level_advantage``: the advantage is computed
  once per *rollout* (one representative row each) and broadcast (``_broadcast_rollout_scalars``) to every transition
  (every LLM call) of that rollout;
* per-rollout-mean clipped PPO - Agent Lightning ``normalize_advantages_by_rollout`` +
  ``compute_policy_loss_per_rollout_mean`` (dual-clip PPO; each rollout weighs the same whatever its number of
  transitions or tokens);
* masked reductions - verl 0.7.1 ``torch_functional.masked_sum`` / ``masked_mean``;
* optional KL to the frozen base - verl ``kl_penalty`` ("low_var_kl", k3).

CAM Reuse glue (research code): transitions recorded at acting time (prompt tokens, sampled response tokens and their
behaviour log-probabilities from the same weights), one optimiser step per iteration over all transitions of the
iteration's rollouts (fully on-policy: the old log-probabilities are the sampling distribution's), PEFT LoRA on a
plain transformers stack (verl cannot load Ornith: transformers 5.x), single GPU.

Deviation: Agent Lightning divides by ``num_trained_rows = len(batch)`` (verl's actor rescales further); here the
divisor is the number of rollouts, so the loss is exactly the mean over rollouts of each rollout's token-mean PPO
loss - the stated intent of per-rollout-mean.
"""
from __future__ import annotations

import ast
import textwrap
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

import cam_reuse

_TP = cam_reuse.THIRD_PARTY


def _function(path, name: str, glb: dict) -> Callable:
    text = path.read_text()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns: dict = {}
            exec(textwrap.dedent(ast.get_source_segment(text, node)), glb, ns)   # decorators are not included
            return ns[name]
    raise KeyError(name)


_g = {"torch": torch, "np": np, "defaultdict": defaultdict, "Any": Any}
masked_sum = _function(_TP / "verl" / "torch_functional.py.orig", "masked_sum", _g)
masked_mean = _function(_TP / "verl" / "torch_functional.py.orig", "masked_mean", dict(_g, masked_sum=masked_sum))
verl_F = SimpleNamespace(masked_sum=masked_sum, masked_mean=masked_mean)
compute_grpo_outcome_advantage = _function(_TP / "oel" / "core_algos.py.orig", "compute_grpo_outcome_advantage", _g)
kl_penalty = _function(_TP / "oel" / "core_algos.py.orig", "kl_penalty", _g)
_broadcast_rollout_scalars = _function(_TP / "agent_lightning" / "rollout_level_advantage.py.orig",
                                       "_broadcast_rollout_scalars", _g)
normalize_advantages_by_rollout = _function(_TP / "agent_lightning" / "per_rollout_loss.py.orig",
                                            "normalize_advantages_by_rollout", _g)
compute_policy_loss_per_rollout_mean = _function(_TP / "agent_lightning" / "per_rollout_loss.py.orig",
                                                 "compute_policy_loss_per_rollout_mean", dict(_g, verl_F=verl_F))


class _Cfg(dict):
    """The attribute + ``.get`` access Agent Lightning's loss expects of verl's actor config."""
    __getattr__ = dict.get


@dataclass
class Transition:
    rollout_id: str
    task_id: str
    prompt_ids: List[int]
    resp_ids: List[int]
    old_logprobs: List[float]


@dataclass
class Rollout:
    rollout_id: str
    task_id: str
    reward: float
    transitions: List[Transition] = field(default_factory=list)
    info: Dict[str, Any] = field(default_factory=dict)


def rollout_advantages(rollouts: Sequence[Rollout], norm_by_std: bool = True) -> Dict[str, float]:
    """LightningRL: GRPO over rollouts (one representative row per rollout, grouped by task), one scalar each."""
    rewards = torch.tensor([[float(r.reward)] for r in rollouts])
    mask = torch.ones_like(rewards)
    index = np.array([r.task_id for r in rollouts], dtype=object)
    adv, _ = compute_grpo_outcome_advantage(rewards, mask, index, norm_adv_by_std_in_grpo=norm_by_std)
    return {r.rollout_id: float(adv[i, 0]) for i, r in enumerate(rollouts)}


def _resp_logprobs(model, prompt_ids, resp_ids, device, temperature: float = 1.0, **kw) -> torch.Tensor:
    ids = torch.tensor([list(prompt_ids) + list(resp_ids)], device=device)
    R = len(resp_ids)
    logits = model(input_ids=ids, logits_to_keep=R + 1, use_cache=False, **kw).logits[0, :-1].float()
    lp = (logits / temperature).log_softmax(-1)
    return lp.gather(-1, torch.tensor(resp_ids, device=device).unsqueeze(-1)).squeeze(-1)       # [R]


def policy_update(policy, rollouts: Sequence[Rollout], opt, *, clip_low: float = 0.2, clip_high: float = 0.28,
                  clip_c: float = 3.0, kl_coef: float = 0.0, max_grad_norm: float = 1.0, temperature: float = 1.0,
                  max_transitions: int = 0, seed: int = 0, log: Callable = print) -> Dict[str, float]:
    """One optimiser step on every transition of the given rollouts (gradient accumulation, one transition at a
    time). Rollouts whose group had no reward variance carry zero advantage and are skipped (no gradient)."""
    model, dev = policy.model, policy.device
    adv = rollout_advantages(rollouts)
    live = [r for r in rollouts if abs(adv[r.rollout_id]) > 1e-8 and r.transitions]
    n_roll = max(1, len(live))
    cfg = _Cfg(clip_ratio=clip_low, clip_ratio_low=clip_low, clip_ratio_high=clip_high, clip_ratio_c=clip_c,
               global_batch_info={"dp_size": 1})
    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    opt.zero_grad()
    stats = defaultdict(float)
    n_tok = 0
    import random as _random
    rng = _random.Random(seed)
    rows = []
    for r in live:                                  # optional subsample of each rollout's transitions (CAM Reuse):
        ts = [t for t in r.transitions if t.resp_ids]   # the per-rollout token mean is then estimated on the subset
        if max_transitions and len(ts) > max_transitions:
            ts = rng.sample(ts, max_transitions)
        rows += [(r, t) for t in ts]
    tok_count = {}
    for r, t in rows:
        tok_count[r.rollout_id] = tok_count.get(r.rollout_id, 0) + len(t.resp_ids)
    if rows:                                                   # upstream broadcast + normalisation on a padded batch
        T = max(len(t.resp_ids) for _, t in rows)
        pmask = torch.zeros(len(rows), T)
        for i, (_, t) in enumerate(rows):
            pmask[i, :len(t.resp_ids)] = 1
        rids = [r.rollout_id for r, _ in rows]
        full = _broadcast_rollout_scalars(rollout_ids=rids, rollout_to_scalar={k: torch.tensor(v) for k, v in
                                                                              adv.items()}, response_mask=pmask)
        full = normalize_advantages_by_rollout(full, pmask, rids, num_trained_rows=n_roll)
    for i, (r, t) in enumerate(rows):
        if True:
            R = len(t.resp_ids)
            mask = torch.ones(1, R, device=dev)
            a = full[i:i + 1, :R].to(dev)
            new_lp = _resp_logprobs(model, t.prompt_ids, t.resp_ids, dev, temperature).unsqueeze(0)
            old_lp = torch.tensor([t.old_logprobs[:R]], device=dev, dtype=new_lp.dtype)
            loss, m = compute_policy_loss_per_rollout_mean(old_lp, new_lp, a, mask, config=cfg)
            if kl_coef > 0:
                with torch.no_grad(), model.disable_adapter():
                    ref_lp = _resp_logprobs(model, t.prompt_ids, t.resp_ids, dev, temperature).unsqueeze(0)
                kl = kl_penalty(new_lp, ref_lp, "low_var_kl")
                loss = loss + kl_coef * (kl * mask).sum() / (tok_count[r.rollout_id] * n_roll)
                stats["kl_ref"] += float((kl * mask).sum())
            loss.backward()
            stats["loss"] += float(loss.detach())
            stats["ppo_kl"] += m["actor/ppo_kl"] * R
            stats["clipfrac"] += m["actor/pg_clipfrac"] * R
            n_tok += R
    gn = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm)) if live else 0.0
    if live:
        opt.step()
    model.eval()
    out = {"rollouts": len(rollouts), "trained_rollouts": len(live), "tokens": n_tok, "grad_norm": gn,
           "loss": stats["loss"], "ppo_kl": stats["ppo_kl"] / max(1, n_tok),
           "clipfrac": stats["clipfrac"] / max(1, n_tok), "kl_ref": stats["kl_ref"] / max(1, n_tok),
           "adv_abs_mean": float(np.mean([abs(v) for v in adv.values()])) if adv else 0.0}
    return out
