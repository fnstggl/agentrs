"""Faithful CPU-sized copy of CAM Live's update schedule (credit/learner.py, credit/retention.py, credit/checkpoint.py,
predict/lcl.py, lcl_agent.py, agent.py @c8db8c48a; line references in cam_rehab/A/SYMBOLS.md).

Single parameter-write path: ``CamLearner.apply_step`` (plus ``rollback`` / ``load_state_dict``). Providers:
  lcl          per-decision (run_providers, 3 steps, no retention) and inside matured updates; n-step targets
               bootstrapped from the online network without gradient, no target network (predict/lcl.py:343-429)
  world_model  Gaussian NLL of the realised observation change from z_chosen + latent transition to a detached,
               self-predicted b_next (predict/providers.py:154-231)
  fast_prior   ALPaCA-style prequential NLL of the fast layer over an objective's sequence (nn/fast.py:649)
  retention    MSE of b and z_chosen to stored reference outputs on 8 anchors (credit/retention.py:113-183)
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from camlive_c8db8c48a.nn.fast import online_nll
from camlive_c8db8c48a.predict.lcl import nstep_parts
from camlive_c8db8c48a.predict.world import transition_nll

from .model import FAST_KIND, CamResearchModel
from .store import ExperienceStore, Record, make_inputs

GE, GH = "experiential", "heads"


@dataclass
class ScheduleConfig:
    # optimisation (configs/cam_live.yaml optim; credit/learner.py LearnerSettings)
    lr_experiential: float = 1e-4
    lr_heads: float = 3e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    clip_experiential: float = 1.0
    clip_heads: float = 1.0
    warmup_steps: int = 8
    batch_size: int = 16
    fresh_fraction: float = 0.25
    min_independent_outcomes: int = 4
    steps_per_trigger: int = 1
    max_steps: int = 8
    max_share: float = 0.9
    # LCL (predict/lcl.py LCLConfig + configs/cam_live.yaml lcl)
    lcl_steps_per_decision: int = 3
    lcl_batch: int = 12
    gamma: float = 0.9
    n_step: int = 3
    bootstrap: bool = True
    recent_share: float = 0.6
    max_objectives: int = 48
    w_value: float = 1.0
    w_verified: float = 1.0
    # retention (credit/retention.py; agent.py)
    retention: bool = True
    n_anchors: int = 8
    anchors_max_per_family: int = 256
    anchor_last: int = 64
    retention_weight: float = 1.0
    # promotion (agent.py:326-329, 1361-1364; credit/checkpoint.py)
    promote_every: int = 24
    retention_records: int = 24
    max_validation_drop: float = 0.5
    max_retention_drop: float = 0.1
    # other providers
    world_weight: float = 1.0
    fast_prior_weight: float = 1.0
    fast_prior_seqs: int = 4
    probe_size: int = 8
    # research switches (all off = faithful)
    learn: bool = True
    frozen_groups: Tuple[str, ...] = ()        # ablation "freeze": module groups never trained
    disabled_providers: Tuple[str, ...] = ()   # ablation "remove" of auxiliary heads
    log_module_deltas: bool = True
    seed: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d


def _norm(ts: Sequence[Optional[Tensor]]) -> float:
    return math.sqrt(sum(float(t.detach().double().pow(2).sum()) for t in ts if t is not None))


# ================================================================================================ anchors
class AnchorSet:
    """credit/retention.py:59 AnchorSet with the default functions latent_b / latent_z (reference outputs at add time,
    first come, <= max_per_family per family). Records are kept with the anchors (see RESULTS.md assumptions)."""

    def __init__(self, max_per_family: int = 256):
        self.max_per_family = int(max_per_family)
        self.family_of: Dict[str, str] = {}
        self.refs: Dict[str, Dict[str, Tensor]] = {}
        self.records: Dict[str, Record] = {}
        self.scale: Dict[str, float] = {}
        self._n: Dict[str, int] = {}

    def families(self) -> List[str]:
        return sorted(set(self.family_of.values()))

    def ids(self, fam: str) -> List[str]:
        return [e for e, f in self.family_of.items() if f == fam]

    @torch.no_grad()
    def add(self, model: CamResearchModel, records: Sequence[Record], family: str) -> int:
        room = self.max_per_family - len(self.ids(family))
        keep = [r for r in records if r.exp_id not in self.refs and r.obs_next is not None][:max(0, room)]
        if not keep:
            return 0
        was = model.training
        model.eval()
        try:
            x = make_inputs(keep, only_chosen=True)
            out = model.decide_forward(x, with_phi=False)
            for j, r in enumerate(keep):
                self.family_of[r.exp_id] = family
                self.records[r.exp_id] = r
                self.refs[r.exp_id] = {"latent_b": out.b[j].detach().clone(), "latent_z": out.z[j, 0].detach().clone()}
                for n, t in self.refs[r.exp_id].items():
                    k = self._n.get(n, 0)
                    self.scale[n] = (self.scale.get(n, 0.0) * k + float(t.pow(2).mean())) / (k + 1)
                    self._n[n] = k + 1
        finally:
            model.train(was)
        return len(keep)

    def penalty(self, model: CamResearchModel, ids: Sequence[str]) -> Tuple[Optional[Tensor], Dict[str, float]]:
        recs = [self.records[i] for i in ids if i in self.records]
        if not recs:
            return None, {"n_anchors": 0.0}
        out = model.decide_forward(make_inputs(recs, only_chosen=True), with_phi=False)
        cur = {"latent_b": out.b, "latent_z": out.z[:, 0]}
        total, m = None, {"n_anchors": float(len(recs))}
        for name in ("latent_b", "latent_z"):
            ref = torch.stack([self.refs[r.exp_id][name] for r in recs])
            d = ((cur[name] - ref).pow(2).mean(-1) / max(self.scale.get(name, 1.0), 1e-8)).mean()
            m[name] = float(d.detach())
            total = d if total is None else total + d
        return total, m


# ================================================================================================ providers
class Provider:
    name = ""
    weight = 1.0
    uses_batch = False

    def loss(self, L: "CamLearner", batch: Optional[List[Record]]) -> Tuple[Optional[Tensor], Dict[str, float]]:
        raise NotImplementedError


def lcl_rows(store: ExperienceStore, c: ScheduleConfig, rng: random.Random, train: bool = True):
    """LCLLoss._sample (predict/lcl.py:308-334) over the store's objectives (episodes)."""
    trajs = [(oid, recs) for oid, recs in store.trajectories(train=train) if recs][-c.max_objectives:]
    pools = [recs for _, recs in trajs if recs]
    if not pools:
        return []
    B = int(c.lcl_batch)
    recent = pools[-2:]
    out = []
    n_recent = int(round(c.recent_share * B)) if len(pools) > 2 else B
    cur = pools[-1]
    out.append((cur, len(cur) - 1))
    while len(out) < n_recent:
        recs = recent[rng.randrange(len(recent))]
        out.append((recs, rng.randrange(len(recs))))
    while len(out) < B:
        recs = pools[rng.randrange(len(pools))]
        out.append((recs, rng.randrange(len(recs))))
    return out


def lcl_targets(model: CamResearchModel, rows, c: ScheduleConfig):
    """n-step targets with online bootstrap (no target network), predict/lcl.py:355-404; HER and intent are not used
    (the controlled environment has no intermediate-outcome repertoire)."""
    parts, boot, ver_y, ver_m = [], [], [], []
    for recs, t in rows:
        rew = [float(r.verified["r_obj"]) if r.verified is not None else 0.0 for r in recs]   # pending -> 0 (live)
        part, bi = nstep_parts(rew, t, c.n_step, c.gamma, None, c.bootstrap)
        parts.append((part, (bi - t) if bi is not None else 0))
        boot.append(recs[bi] if bi is not None else None)
        v = recs[t].verified
        ver_m.append(v is not None)
        ver_y.append(1.0 if (v is not None and v["new"] > 0) else 0.0)
    y = torch.tensor([p for p, _ in parts], dtype=torch.float32)
    bi_rows = [i for i, b in enumerate(boot) if b is not None]
    if bi_rows:
        with torch.no_grad():
            bo = model.decide_forward(make_inputs([boot[i] for i in bi_rows]), with_phi=False)
            bq = torch.sigmoid(bo.q_logit).mean(-1)
            bq = bq.masked_fill(~make_inputs([boot[i] for i in bi_rows]).cand_mask, -1.0).max(-1).values.clamp_min(0.0)
            for r_, i in enumerate(bi_rows):
                y[i] = y[i] + c.gamma ** parts[i][1] * bq[r_]
    return y.clamp(0.0, 1.0), torch.tensor(ver_y), torch.tensor(ver_m)


class LCLProvider(Provider):
    name = "lcl"

    def __init__(self, c: ScheduleConfig, seed: int = 0):
        self.c, self.rng = c, random.Random(f"lcl:{seed}")
        self.weight = 1.0

    def loss(self, L, batch):
        rows = lcl_rows(L.store, self.c, self.rng, train=True)
        if not rows:
            return None, {}
        y, vy, vm = lcl_targets(L.model, rows, self.c)
        recs = [recs[t] for recs, t in rows]
        out = L.model.decide_forward(make_inputs(recs, only_chosen=True), with_phi=False)
        q = out.q_logit[:, 0]                                                    # [B, M]
        l_val = F.binary_cross_entropy_with_logits(q, y.unsqueeze(-1).expand_as(q))
        loss = self.c.w_value * l_val
        m = {"value": float(l_val.detach()), "y_mean": float(y.mean()), "rows": float(len(rows))}
        if self.c.w_verified > 0 and bool(vm.any()):
            vl = out.ver_logit[:, 0]
            l_ver = F.binary_cross_entropy_with_logits(vl[vm], vy[vm])
            loss = loss + self.c.w_verified * l_ver
            m["verified"] = float(l_ver.detach())
            m["verified_pos"] = float(vy[vm].mean())
        else:
            m["verified_pos"] = 0.0
        return loss, m


class WorldProvider(Provider):
    name = "world_model"
    uses_batch = True

    def __init__(self, weight: float = 1.0, transition: bool = True):
        self.weight, self.transition = weight, transition

    def loss(self, L, batch):
        recs = [r for r in batch if r.obs_next is not None and r.verified is not None]
        if not recs:
            return None, {}
        model = L.model
        x = make_inputs(recs, only_chosen=True)
        out = model.decide_forward(x, with_phi=False)
        z = out.z[:, 0]
        mean, lv = model.world_pred(z)
        tgt = torch.from_numpy(np.stack([r.obs_next - r.obs_before for r in recs]).astype(np.float32))
        nll = 0.5 * ((tgt - mean) ** 2 * torch.exp(-lv) + lv + math.log(2 * math.pi)).mean()
        loss, m = nll, {"world_nll": float(nll.detach())}
        if self.transition and "transition" not in L.cfg.disabled_providers:
            with torch.no_grad():                     # self-predictive target: same network, detached
                b_next = model.encode_context(make_inputs(recs, next_ctx=True, item_dim=model.raw_dims["item"],
                                                          only_chosen=True)).b
            dt = torch.tensor([r.next_time - float(r.times[-1]) for r in recs], dtype=torch.float32)
            tout = model.heads["transition"](z, dt, out.b)
            l_t, mt = transition_nll(tout, b_next)
            loss = loss + l_t
            m["transition_nll"] = float(l_t.detach())
        return loss, m


class FastPriorProvider(Provider):
    name = "fast_prior"

    def __init__(self, c: ScheduleConfig, seed: int = 0):
        self.c, self.rng, self.weight = c, random.Random(f"fp:{seed}"), c.fast_prior_weight

    def loss(self, L, batch):
        trajs = [[r for r in recs if r.verified is not None] for _, recs in L.store.trajectories(train=True)]
        trajs = [t for t in trajs if len(t) >= 2][-16:]
        if not trajs:
            return None, {}
        pick = [trajs[self.rng.randrange(len(trajs))] for _ in range(min(self.c.fast_prior_seqs, len(trajs)))]
        T = max(len(t) for t in pick)
        flat = [r for t in pick for r in t]
        out = L.model.decide_forward(make_inputs(flat, only_chosen=True), with_phi=True)
        phi_flat = out.phi[:, 0, 0]                                               # [R, F]
        Fd = phi_flat.shape[-1]
        phi = torch.zeros(len(pick), T, Fd, dtype=torch.float64)
        y = torch.zeros(len(pick), T, dtype=torch.float64)
        mask = torch.zeros(len(pick), T, dtype=torch.bool)
        k = 0
        rows_phi = []
        for i, t in enumerate(pick):
            for j, r in enumerate(t):
                rows_phi.append((i, j, k))
                y[i, j] = float(r.verified["progress"])
                mask[i, j] = True
                k += 1
        idx_i = torch.tensor([a for a, _, _ in rows_phi])
        idx_j = torch.tensor([b for _, b, _ in rows_phi])
        phi = phi.index_put((idx_i, idx_j), phi_flat.to(torch.float64))
        nll = online_nll(L.model.fast_prior.prior(FAST_KIND), phi, y, FAST_KIND, mask=mask)
        loss = nll.sum() / mask.sum()
        return loss.float(), {"fast_online_nll": float(loss.detach())}


class RetentionProvider(Provider):
    name = "retention"

    def __init__(self, anchors: AnchorSet, n_anchors: int = 8, weight: float = 1.0, seed: int = 0):
        self.anchors, self.n_anchors, self.weight = anchors, int(n_anchors), float(weight)
        self._gen = torch.Generator().manual_seed(9_000_011 + int(seed))

    def draw(self) -> List[str]:
        fams = self.anchors.families()
        if not fams:
            return []
        per = max(1, self.n_anchors // len(fams))
        out: List[str] = []
        for f in fams:
            ids = self.anchors.ids(f)
            take = torch.randperm(len(ids), generator=self._gen)[:per].tolist()
            out += [ids[i] for i in take]
        return out[:max(self.n_anchors, len(fams))]

    def loss(self, L, batch):
        ids = self.draw()
        if not ids:
            return None, {"n_anchors": 0.0}
        return self.anchors.penalty(L.model, ids)


# ================================================================================================ promotion
class PromotionManager:
    """In-memory CheckpointManager of ONE run (credit/checkpoint.py:853-999): the baseline is the last checkpoint
    promoted by this manager; a new run (warm start) gets a new manager, hence no baseline (checkpoint.py:948)."""

    def __init__(self, max_validation_drop: float, max_retention_drop: float):
        self.max_val_drop, self.max_ret_drop = max_validation_drop, max_retention_drop
        self.log: List[dict] = []
        self.promoted_state: Optional[dict] = None
        self.promoted_metrics: Optional[Tuple[dict, dict]] = None

    def promote(self, state: dict, validation: Dict[str, float], retention: Dict[str, float],
                held_out_evidence: bool) -> dict:
        reasons, deltas = [], {}
        if not held_out_evidence:
            reasons.append("no held-out evidence")
        if not validation:
            reasons.append("no independent validation metric supplied")
        if not retention:
            reasons.append("no retention metric supplied")
        for k, v in {**validation, **retention}.items():
            if not math.isfinite(v):
                reasons.append(f"metric {k} is not finite")
        has_base = self.promoted_metrics is not None
        if has_base and not reasons:
            bval, bret = self.promoted_metrics
            for k, old in bret.items():
                if k not in retention:
                    reasons.append(f"retention metric {k} not measured")
                    continue
                deltas["retention." + k] = retention[k] - old
                if retention[k] < old - self.max_ret_drop:
                    reasons.append(f"retention {k} dropped {old - retention[k]:.4g}: forgetting")
            for k, old in bval.items():
                if k not in validation:
                    reasons.append(f"validation metric {k} not measured")
                    continue
                deltas["validation." + k] = validation[k] - old
                if validation[k] < old - self.max_val_drop:
                    reasons.append(f"validation {k} dropped {old - validation[k]:.4g}")
        ok = not reasons
        row = {"promoted": ok, "had_baseline": has_base, "reasons": reasons, "validation": dict(validation),
               "retention": dict(retention), "deltas": deltas}
        self.log.append(row)
        if ok:
            self.promoted_state = state
            self.promoted_metrics = (dict(validation), dict(retention))
        return row


# ================================================================================================ learner
class CamLearner:
    def __init__(self, model: CamResearchModel, store: ExperienceStore, cfg: Optional[ScheduleConfig] = None):
        self.model, self.store = model, store
        self.cfg = cfg or ScheduleConfig()
        c = self.cfg
        mg = {n: model.module_group_of(n) for n, _ in model.named_parameters()}
        for n, p in model.named_parameters():
            if mg[n] in c.frozen_groups:
                p.requires_grad_(False)
        self.lr = {GE: c.lr_experiential, GH: c.lr_heads}
        self.clip = {GE: c.clip_experiential, GH: c.clip_heads}
        self.optimizers = {g: self._make_opt(ps, self.lr[g]) for g, ps in self._groups().items() if ps}
        self.sched_step = {GE: 0, GH: 0}
        self.anchors = AnchorSet(c.anchors_max_per_family)
        self.providers: Dict[str, Provider] = {}
        for p in (LCLProvider(c, c.seed), WorldProvider(c.world_weight), FastPriorProvider(c, c.seed),
                  RetentionProvider(self.anchors, c.n_anchors, c.retention_weight, c.seed)):
            if p.name in c.disabled_providers or (p.name == "retention" and not c.retention):
                continue
            self.providers[p.name] = p
        self.fast_state = model.new_fast_state()
        self.counters = {"frequent": 0, "lcl_per_decision": 0, "matured": 0, "skipped": 0, "promotions": 0,
                         "promotions_refused": 0, "rollbacks": 0, "warm_starts": 0, "fast_updates": 0}
        self.update_log: List[dict] = []
        self.promotion_log: List[dict] = []
        self.ckpt = PromotionManager(c.max_validation_drop, c.max_retention_drop)
        self.retention_sets: Dict[str, dict] = {}        # key -> {"ids", "ref_choice", "family", "run"}
        self.frequent_since_promotion = 0
        self.run_id = "run0"
        self.probe_ids: List[str] = []
        self._probe_cache: Optional[Tensor] = None
        self._mnames = {id(p): n for n, p in model.named_parameters()}
        self._rng = random.Random(f"learner:{c.seed}")

    # ---------------------------------------------------------------------------------------------- optim
    def _groups(self) -> Dict[str, List[torch.nn.Parameter]]:
        return {g: [p for p in ps if p.requires_grad] for g, ps in self.model.param_groups().items()}

    def _make_opt(self, ps, lr):
        """credit/learner.py:414-441: decay on >= 2-D tensors only."""
        groups = [{"params": [p for p in ps if p.dim() >= 2], "weight_decay": self.cfg.weight_decay},
                  {"params": [p for p in ps if p.dim() < 2], "weight_decay": 0.0}]
        return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=self.cfg.betas)

    def lr_factor(self, step: int) -> float:
        w = self.cfg.warmup_steps
        return (step + 1) / w if (w > 0 and step < w) else 1.0

    # ---------------------------------------------------------------------------------------------- probe
    def _probe_b(self) -> Optional[Tensor]:
        if not self.probe_ids:
            recs = [r for r in self.store.train_records(matured=False) if r.obs_next is not None]
            if len(recs) < 2:
                return None
            pick = self._rng.sample(recs, min(self.cfg.probe_size, len(recs)))
            self.probe_ids = [r.exp_id for r in pick]
            self._probe_recs = pick
        if self._probe_cache is None:
            with torch.no_grad():
                was = self.model.training
                self.model.eval()
                self._probe_cache = self.model.decide_forward(make_inputs(self._probe_recs, only_chosen=True),
                                                              with_phi=False).b.clone()
                self.model.train(was)
        return self._probe_cache

    def invalidate_probe(self) -> None:
        self._probe_cache = None

    # ---------------------------------------------------------------------------------------------- the write path
    def collect(self, names: Sequence[str], batch: Optional[List[Record]]):
        groups = self._groups()
        params = groups[GE] + groups[GH]
        losses, metrics, grads = {}, {}, {}
        self.model.train()
        for name in names:
            p = self.providers.get(name)
            if p is None:
                continue
            loss, m = p.loss(self, batch if p.uses_batch else None)
            metrics[name] = m
            if loss is None or not loss.requires_grad:
                continue
            losses[name] = float(loss.detach())
            grads[name] = list(torch.autograd.grad(p.weight * loss, params, allow_unused=True))
        return losses, metrics, grads, groups

    def apply_step(self, grads: Dict[str, List[Optional[Tensor]]], groups: Dict[str, List[torch.nn.Parameter]],
                   trigger: str, losses: Dict[str, float], metrics: Dict[str, dict]) -> dict:
        """THE parameter-write path: max_share balancing, per-group clip, warm-up lr, AdamW (incl. weight decay)."""
        c = self.cfg
        exp_p, head_p = groups[GE], groups[GH]
        params = exp_p + head_p
        ne = len(exp_p)
        row = {"i": len(self.update_log), "trigger": trigger, "run": self.run_id, "providers": sorted(grads),
               "losses": losses, "metrics": metrics, "applied": False}
        if not grads:
            self.counters["skipped"] += 1
            row["skip"] = "no provider produced a loss"
            self.update_log.append(row)
            return row
        exp_norm = {k: _norm(g[:ne]) for k, g in grads.items()}
        head_norm = {k: _norm(g[ne:]) for k, g in grads.items()}
        tot = sum(exp_norm.values())
        scale = {k: 1.0 for k in grads}
        nz = [k for k, v in exp_norm.items() if v > 0]
        if len(nz) > 1:                                   # credit/learner.py:1446-1453
            top = max(nz, key=lambda k: exp_norm[k])
            rest = tot - exp_norm[top]
            if exp_norm[top] / tot > c.max_share:
                scale[top] = c.max_share * rest / ((1.0 - c.max_share) * exp_norm[top])
        for j, p in enumerate(params):
            g = None
            for k, gs in grads.items():
                if gs[j] is not None:
                    part = gs[j] * scale[k] if j < ne else gs[j]
                    g = part if g is None else g + part
            p.grad = None if g is None else g.contiguous()
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params):
            for p in params:
                p.grad = None
            self.counters["skipped"] += 1
            row["skip"] = "non-finite gradient"
            self.update_log.append(row)
            return row
        probe_before = self._probe_b()
        before = [p.detach().clone() for p in params]
        gn = {}
        for g, ps in ((GE, exp_p), (GH, head_p)):
            wg = [p for p in ps if p.grad is not None]
            gn[g] = float(torch.nn.utils.clip_grad_norm_(wg, self.clip[g])) if wg else 0.0
            if wg and g in self.optimizers:
                lr = self.lr[g] * self.lr_factor(self.sched_step[g])
                for pg in self.optimizers[g].param_groups:
                    pg["lr"] = lr
                self.optimizers[g].step()
                self.sched_step[g] += 1
        for p in params:
            p.grad = None
        with torch.no_grad():
            dvec = [p.detach() - b for p, b in zip(params, before)]
            row["weight_delta"] = {GE: _norm(dvec[:ne]), GH: _norm(dvec[ne:])}
            if c.log_module_deltas:
                md: Dict[str, float] = {}
                for p, d in zip(params, dvec):
                    k = self.model.module_group_of(self._mnames[id(p)])
                    md[k] = md.get(k, 0.0) + float(d.double().pow(2).sum())
                row["module_delta"] = {k: math.sqrt(v) for k, v in md.items()}
        self.invalidate_probe()
        probe_after = self._probe_b()
        if probe_before is not None and probe_after is not None and probe_before.shape == probe_after.shape:
            row["probe_db"] = float((probe_after - probe_before).norm(dim=-1).mean())
        row.update(applied=True, grad_norm_preclip=gn, exp_grad_norm_by_provider=exp_norm,
                   head_grad_norm_by_provider=head_norm, balance_scale=scale, sched_step=dict(self.sched_step))
        self.counters["frequent"] += 1
        self.update_log.append(row)
        return row

    def frequent_update(self, names: Sequence[str], trigger: str, fresh_ids: Sequence[str] = ()) -> dict:
        if not self.cfg.learn:
            return {"applied": False, "skip": "learning disabled"}
        batch = None
        if any(self.providers[n].uses_batch for n in names if n in self.providers):
            batch = self._sample(fresh_ids)
        losses, metrics, grads, groups = self.collect(names, batch)
        return self.apply_step(grads, groups, trigger, losses, metrics)

    def _sample(self, fresh_ids: Sequence[str]) -> List[Record]:
        """credit/learner.py:677-697: fresh share first, then the strata."""
        n = self.cfg.batch_size
        ids: List[str] = []
        if fresh_ids and self.cfg.fresh_fraction > 0:
            k = max(1, int(n * self.cfg.fresh_fraction))
            fresh = [r.exp_id for r in self.store.get_many(list(fresh_ids)[-4 * k:]) if not r.is_val
                     and r.verified is not None]
            ids += fresh[-k:]
        more, _ = self.store.sample_ids(n - len(ids))
        ids += [e for e in more if e not in ids]
        return self.store.get_many(ids[:n])

    # ---------------------------------------------------------------------------------------------- schedule
    def run_providers(self, names: Sequence[str], steps: int, trigger: str = "lcl per-decision") -> List[dict]:
        """credit/learner.py:380-403: per-decision steps restricted to the named providers (retention excluded)."""
        out = []
        for _ in range(max(1, int(steps))):
            r = self.frequent_update([n for n in names if n in self.providers], trigger)
            out.append(r)
            if not r.get("applied"):
                break
            self.counters["lcl_per_decision"] += 1
        return out

    def poll(self) -> Optional[dict]:
        """credit/learner.py:652-675: >= min_independent_outcomes matured units (one per decision) since the last."""
        q = [e for e in self.store.queue if e in self.store.records and not self.store.records[e].is_val]
        units = len(set(q))
        if units < self.cfg.min_independent_outcomes:
            return None
        steps = min(self.cfg.max_steps, max(1, (units // self.cfg.min_independent_outcomes) * self.cfg.steps_per_trigger))
        return {"steps": steps, "exp_ids": list(self.store.queue), "units": units}

    def learn(self, plan: dict) -> List[dict]:
        names = list(self.providers)
        out = []
        for _ in range(plan["steps"]):
            r = self.frequent_update(names, f"matured_outcomes:{plan['units']}", plan["exp_ids"])
            out.append(r)
            if not r.get("applied"):
                break
            self.counters["matured"] += 1
            self.frequent_since_promotion += 1
        self.store.pop_queue()
        return out

    def fast_update(self, phi: Tensor, y: float) -> dict:
        self.counters["fast_updates"] += 1
        return self.fast_state.update(phi.detach().to(torch.float64), float(y), FAST_KIND)

    def reset_fast(self) -> None:
        self.fast_state = self.model.new_fast_state()

    # ---------------------------------------------------------------------------------------------- CAM's own metrics
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Held-out losses of the providers on held-out objectives (live ``ContinualLearner.validate``)."""
        val = self.store.val_records()
        if not val:
            return {}
        was = self.model.training
        self.model.eval()
        try:
            out = {}
            wl, _ = WorldProvider(transition=False).loss(self, val[-64:])
            if wl is not None:
                out["heldout/neg_world_model"] = -float(wl)
            rows = []
            for _, recs in self.store.trajectories(train=False)[-16:]:
                rows += [(recs, t) for t in range(len(recs))]
            rows = rows[-48:]
            if rows:
                y, vy, vm = lcl_targets(self.model, rows, self.cfg)
                o = self.model.decide_forward(make_inputs([r[t] for r, t in rows], only_chosen=True), with_phi=False)
                q = o.q_logit[:, 0]
                lv = F.binary_cross_entropy_with_logits(q, y.unsqueeze(-1).expand_as(q))
                if bool(vm.any()):
                    lv = lv + F.binary_cross_entropy_with_logits(o.ver_logit[:, 0][vm], vy[vm])
                out["heldout/neg_lcl"] = -float(lv)
            return out
        finally:
            self.model.train(was)

    @torch.no_grad()
    def choices(self, recs: Sequence[Record]) -> List[int]:
        """The learned policy's most probable candidate (argmax U = Q + P_verified) on stored decisions."""
        out = []
        was = self.model.training
        self.model.eval()
        try:
            for i in range(0, len(recs), 16):
                o = self.model.decide_forward(make_inputs(recs[i:i + 16]), with_phi=False)
                U = torch.sigmoid(o.q_logit).mean(-1) + torch.sigmoid(o.ver_logit)
                out += [int(x) for x in U.argmax(-1)]
        finally:
            self.model.train(was)
        return out

    def freeze_retention_set(self, family: str) -> None:
        """agent.py:4273-4285: the first 24 executed records of the objective (here: family in this run)."""
        key = f"{family}@{self.run_id}"
        if key in self.retention_sets:
            return
        recs = [r for r in self.store.train_records(matured=True) if r.family == family and r.run_id == self.run_id]
        recs = recs[:self.cfg.retention_records]
        if len(recs) < max(4, self.cfg.retention_records // 3):
            return
        self.retention_sets[key] = {"ids": [r.exp_id for r in recs], "records": recs, "family": family,
                                    "run": self.run_id, "ref_choice": self.choices(recs)}

    @torch.no_grad()
    def retention_metrics(self) -> Dict[str, float]:
        out = {}
        was = self.model.training
        self.model.eval()
        try:
            for key, s in self.retention_sets.items():
                recs = s["records"]
                wl, _ = WorldProvider(transition=False).loss(self, recs)
                if wl is not None:
                    out[f"{key}/neg_world_loss"] = -float(wl)
                now = self.choices(recs)
                out[f"{key}/decision_agreement"] = float(np.mean([a == b for a, b in zip(now, s["ref_choice"])]))
        finally:
            self.model.train(was)
        return out

    # ---------------------------------------------------------------------------------------------- promotion
    def snapshot(self) -> dict:
        return {"model": copy.deepcopy(self.model.state_dict()), "sched_step": dict(self.sched_step),
                "fast": self.fast_state.clone()}

    def promote(self, reason: str, family: Optional[str] = None) -> dict:
        if family is not None:
            self.freeze_retention_set(family)
        self.frequent_since_promotion = 0
        val = self.validate()
        ret = self.retention_metrics()
        row = self.ckpt.promote(self.snapshot(), val, ret, held_out_evidence=bool(val))
        row.update(reason=reason, run=self.run_id, frequent=self.counters["frequent"],
                   n_updates=len(self.update_log))
        if row["promoted"]:
            self.counters["promotions"] += 1
        else:
            self.counters["promotions_refused"] += 1
            if self.ckpt.promoted_state is not None:
                self.rollback(self.ckpt.promoted_state)
                row["rolled_back"] = True
        self.promotion_log.append(row)
        return row

    def maybe_promote(self, family: Optional[str] = None) -> Optional[dict]:
        if self.cfg.promote_every > 0 and self.frequent_since_promotion >= self.cfg.promote_every:
            return self.promote(f"{self.frequent_since_promotion} frequent updates", family)
        return None

    def rollback(self, state: dict) -> None:
        """promote_learner (credit/checkpoint.py:1186-1206): weights, schedules and fast state of the promoted
        checkpoint; the optimizer moments are cleared (the promoted checkpoint keeps none)."""
        with torch.no_grad():
            self.model.load_state_dict(state["model"])
        self.sched_step = dict(state["sched_step"])
        self.fast_state = state["fast"].clone()
        for opt in self.optimizers.values():
            opt.state.clear()
        self.counters["rollbacks"] += 1
        self.invalidate_probe()
        self.update_log.append({"i": len(self.update_log), "trigger": "rollback", "run": self.run_id,
                                "applied": False, "rollback": True})

    # ---------------------------------------------------------------------------------------------- warm start
    def warm_start(self, run_id: str) -> None:
        """agent.py:4580-4670 (lifetime warm start, weights + optimizers carried): new checkpoint root (no promoted
        baseline), fast state reset to the learned prior, experience store fresh except retention records (and
        anchor records), optimizer moments and schedules kept, retention sets and anchors kept."""
        keep = [i for s in self.retention_sets.values() for i in s["ids"]]
        self.store.keep_only(keep)
        self.ckpt = PromotionManager(self.cfg.max_validation_drop, self.cfg.max_retention_drop)
        self.reset_fast()
        self.frequent_since_promotion = 0
        self.run_id = run_id
        self.probe_ids, self._probe_cache = [], None
        self.counters["warm_starts"] += 1

    # ---------------------------------------------------------------------------------------------- persistence
    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()},
                "sched_step": dict(self.sched_step), "counters": dict(self.counters), "run_id": self.run_id,
                "fast": self.fast_state.state_dict() if hasattr(self.fast_state, "state_dict") else None}

    def load_state_dict(self, sd: dict, optimizers: bool = True) -> None:
        with torch.no_grad():
            self.model.load_state_dict(sd["model"])
        if optimizers:
            for k, o in self.optimizers.items():
                if k in sd.get("optimizers", {}):
                    o.load_state_dict(sd["optimizers"][k])
        self.sched_step = dict(sd.get("sched_step", self.sched_step))
        if sd.get("fast") is not None and hasattr(self.fast_state, "load_state_dict"):
            self.fast_state.load_state_dict(sd["fast"])
        self.invalidate_probe()
