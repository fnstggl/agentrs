"""Research copy of CAM Live's learning stack (CPU-sized) + a controlled vector world.

Built on the audit probe's ``CamBaseline`` (audit/scripts/cam_baseline_probe.py: CAM Live's own ExperientialCore,
DecisionTrunk, FeatureMap, CandidateAttention, GoalValueHead, FastPrior / FastBeliefState, imported read-only from the
research worktree's ``cam_live/src`` which is byte-identical to the pinned fork c8db8c48a) plus CAM Live's own
``OutcomeHead`` (world / consequence / policy heads), ``KindNormaliser`` and ``EMATarget``.

Every parameter-writing pathway of CAM Live (audit §4 "four separate weight-writing paths" + buffers + loads) has a
faithful counterpart here, written as a plain function that writes the state directly, exactly as CAM does:

  pathway                 CAM Live reference (c8db8c48a)                                  here
  frequent update         credit/learner.py:1408-1493 _frequent_update (per-provider       CamLearner.frequent_update
                          autograd.grad, max_share 0.9, per-group clip, warm-up, AdamW)
  per-decision steps      credit/learner.py:380-400 run_providers (frequent update         CamLearner.run_providers
                          restricted to the named providers: no retention term)
  consequence refresh     predict/consequence.py:370-445 ConsequenceRefresher (head-only   CamLearner.consequence_refresh
                          AdamW lr 1e-3, 4 steps, own optimiser, revert on held-out rise)
  meta policy write       reward/metalearner.py:600-645 + reward/inner.py AdaptableSubset   CamLearner.meta_policy_update
                          .write (functional SGD on policy head + trunk, p.copy_)
  running statistics      predict/world.py:401-421 KindNormaliser.update inside the loss   world loss (side effect)
  EMA target              predict/lc.py:319-340 EMATarget.update                            CamLearner.ema_update
  fast state              nn/fast.py FastBeliefState.update (forgetting 0.999, CUSUM)       CamLearner.fast_update
  warm start              agent init_from: load weights + optimiser by name; fast state     CamLearner.warm_start
                          reset to the learned prior (agent.py:4668 per audit)
  promotion rollback      credit/checkpoint.py:1180-1206 promote_learner: restore weights,  CamLearner.promotion_rollback
                          ``opt.state.clear()``

The world (``RehabWorld``) keeps its ground truth (mechanism matrices, success probabilities) to itself; the learner
receives only public decision records (context, candidates, goal, executed action, verified outcomes after a delay).
"""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PROBE_PATH = os.path.join(RESEARCH_ROOT, "audit", "scripts", "cam_baseline_probe.py")
CAM_SRC = os.path.abspath(os.path.join(RESEARCH_ROOT, "..", "..", "cam_live", "src"))

_PROBE = None


def torch_threads() -> int:
    return int(os.environ.get("CLR_TORCH_THREADS", "1"))


def load_probe():
    """Import the audit probe by path (it imports CAM Live's modules from the research worktree, read-only).
    The probe sets torch to 4 threads at import; the lane rule (1 thread) is re-applied immediately."""
    global _PROBE
    if _PROBE is None:
        if CAM_SRC not in sys.path:
            sys.path.insert(0, CAM_SRC)
        spec = importlib.util.spec_from_file_location("cam_baseline_probe", PROBE_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PROBE = mod
    torch.set_num_threads(torch_threads())
    return _PROBE


def cam_modules():
    p = load_probe()
    from cam_live.predict.lc import EMATarget, OutcomeHead
    from cam_live.predict.world import N_KINDS, KindNormaliser
    from cam_live.nn.fast import FastBeliefState, online_nll
    from cam_live.contracts import OutcomeKind
    return {"probe": p, "OutcomeHead": OutcomeHead, "EMATarget": EMATarget, "KindNormaliser": KindNormaliser,
            "N_KINDS": N_KINDS, "FastBeliefState": FastBeliefState, "online_nll": online_nll,
            "OutcomeKind": OutcomeKind}


# =====================================================================================================================
# Controlled world (the evaluator owns the ground truth)
# =====================================================================================================================
@dataclass
class WorldConfig:
    obs_dim: int = 10
    act_dim: int = 6
    goal_dim: int = 4
    n_cand: int = 5
    T: int = 8
    latent: int = 4
    n_families: int = 4
    mech_scale: float = 2.0
    base_logit: float = -1.0
    q_obj: float = 0.02          # P(objective reward | success): sparse objective reward (LCL's r_obj);
                                 # live-like regime (live run 22: 0 verified positives in 717 LCL batches)
    real_noise: float = 0.3
    episode_len: int = 8
    delay: int = 3               # decisions until an outcome matures


class RehabWorld:
    """Contextual world with family-specific mechanisms.

    situation s = tanh(mean(obs[-3:]) W_ctx) in R^latent; for candidate a in family f:
        logit p(success) = s^T M_f a + c_f . a + base_logit      (verified binary outcome of the executed action)
        y_real           = u_f . a + 0.5 s^T R_f a + noise          (verified real-valued outcome)
        r_obj            = success * Bernoulli(q_obj)               (sparse objective reward, LCL's target signal)
    """

    def __init__(self, cfg: WorldConfig, seed: int):
        self.cfg = cfg
        rng = np.random.default_rng(10_000 + seed)
        c = cfg
        self.W_ctx = rng.standard_normal((c.obs_dim, c.latent)) * (1.5 / math.sqrt(c.obs_dim))
        self.M = rng.standard_normal((c.n_families, c.latent, c.act_dim)) * (c.mech_scale / math.sqrt(c.latent * c.act_dim) * 2)
        self.cvec = rng.standard_normal((c.n_families, c.act_dim)) * 0.5
        self.R = rng.standard_normal((c.n_families, c.latent, c.act_dim)) / math.sqrt(c.latent * c.act_dim) * 2
        self.goal_vec = rng.standard_normal((c.n_families, c.goal_dim))
        self.U = rng.standard_normal((c.n_families, c.act_dim)) * (1.5 / math.sqrt(c.act_dim))

    # ---- ground truth (evaluator only) -----------------------------------------------------------------------------
    def situation(self, obs: np.ndarray) -> np.ndarray:
        return np.tanh(obs[..., -3:, :].mean(-2) @ self.W_ctx)

    def true_logit(self, obs: np.ndarray, acts: np.ndarray, fam: np.ndarray) -> np.ndarray:
        """obs [B, T, o], acts [B, N, a], fam [B] -> [B, N]."""
        s = self.situation(obs)
        M, cv = self.M[fam], self.cvec[fam]
        return np.einsum("bk,bka,bna->bn", s, M, acts) + np.einsum("ba,bna->bn", cv, acts) + self.cfg.base_logit

    def true_p(self, obs, acts, fam) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.true_logit(obs, acts, fam)))

    def true_real(self, obs, acts, fam) -> np.ndarray:
        s = self.situation(obs)
        return np.einsum("ba,bna->bn", self.U[fam], acts) + 0.5 * np.einsum("bk,bka,bna->bn", s, self.R[fam], acts)

    # ---- sampling --------------------------------------------------------------------------------------------------
    def sample_inputs(self, rng: np.random.Generator, fam: np.ndarray) -> Dict[str, np.ndarray]:
        c = self.cfg
        B = len(fam)
        obs = rng.standard_normal((B, c.T, c.obs_dim)).astype(np.float32)
        acts = rng.standard_normal((B, c.n_cand, c.act_dim)).astype(np.float32)
        goal = (self.goal_vec[fam] + 0.1 * rng.standard_normal((B, c.goal_dim))).astype(np.float32)
        t0 = rng.uniform(0, 1e4, size=(B, 1))
        time_s = (t0 + 30.0 * np.arange(c.T)[None, :]).astype(np.float64)
        return {"obs": obs, "acts": acts, "goal": goal, "time": time_s, "fam": fam.astype(np.int64)}

    def episode(self, rng: np.random.Generator, fam: int, ep_id: int, behaviour: str = "uniform") -> List[Dict]:
        """One episode of ``episode_len`` decisions; behaviour policy uniform (CAM live: alpha = 0, learned weights
        never choose). Returns public decision records (outcomes attached, maturity handled by the caller)."""
        c = self.cfg
        L = c.episode_len
        inp = self.sample_inputs(rng, np.full(L, fam))
        p = self.true_p(inp["obs"], inp["acts"], inp["fam"])
        yr = self.true_real(inp["obs"], inp["acts"], inp["fam"])
        out = []
        for t in range(L):
            a = int(rng.integers(c.n_cand))
            succ = float(rng.random() < p[t, a])
            robj = float(succ > 0 and rng.random() < c.q_obj)
            out.append({"ep": ep_id, "t": t, "family": fam, "obs": inp["obs"][t], "acts": inp["acts"][t],
                        "goal": inp["goal"][t], "time": inp["time"][t], "chosen": a, "y_out": succ,
                        "y_real": float(yr[t, a] + c.real_noise * rng.standard_normal()), "r_obj": robj})
        return out          # "family" is public (CAM's objective / objective_family ids are public record fields)

    def panel(self, seed: int, n_per_family: int, families: Sequence[int]) -> Dict[str, np.ndarray]:
        """Evaluator-held panel (fresh contexts): inputs + ground truth."""
        rng = np.random.default_rng(777_000 + seed)
        fam = np.repeat(np.asarray(families, dtype=np.int64), n_per_family)
        inp = self.sample_inputs(rng, fam)
        inp["p_true"] = self.true_p(inp["obs"], inp["acts"], inp["fam"])
        inp["real_true"] = self.true_real(inp["obs"], inp["acts"], inp["fam"])
        return inp


def to_batch(recs: Sequence[Dict]) -> Dict[str, Tensor]:
    """Public decision records -> tensors (no ground truth)."""
    return {"obs": torch.from_numpy(np.stack([r["obs"] for r in recs])),
            "acts": torch.from_numpy(np.stack([r["acts"] for r in recs])),
            "goal": torch.from_numpy(np.stack([r["goal"] for r in recs])),
            "time": torch.from_numpy(np.stack([r["time"] for r in recs])),
            "chosen": torch.tensor([r["chosen"] for r in recs], dtype=torch.long),
            "y_out": torch.tensor([r["y_out"] for r in recs], dtype=torch.float32),
            "y_real": torch.tensor([r["y_real"] for r in recs], dtype=torch.float64)}


def to_batch_rows(store: Sequence[Dict], rows: Sequence[int]) -> Dict[str, Any]:
    b = to_batch([store[i] for i in rows])
    b["rows"] = list(rows)
    return b


def panel_batch(panel: Dict[str, np.ndarray], idx: Optional[np.ndarray] = None) -> Dict[str, Tensor]:
    sel = (lambda a: a) if idx is None else (lambda a: a[idx])
    return {"obs": torch.from_numpy(sel(panel["obs"])), "acts": torch.from_numpy(sel(panel["acts"])),
            "goal": torch.from_numpy(sel(panel["goal"])), "time": torch.from_numpy(sel(panel["time"]))}


# =====================================================================================================================
# Research copy of the CAM model
# =====================================================================================================================
@dataclass
class CamConfig:
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 64
    n_slots: int = 4
    n_features: int = 32         # probe default 16, live 128: 32 keeps a learnable linear readout on CPU
    value_members: int = 3
    hidden: int = 64
    lr_experiential: float = 1e-4
    lr_heads: float = 3e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    clip: float = 1.0
    warmup_steps: int = 8
    max_share: float = 0.9
    fast_forgetting: float = 0.999
    fast_change_h: float = 12.0
    # LCL (predict/lcl.py defaults used by the live config: n-step bootstrapped value, 3 per-decision steps)
    lcl_rows: int = 8
    lcl_n_step: int = 3
    lcl_gamma: float = 0.9
    lcl_steps_per_decision: int = 3
    # consequence refresh (predict/consequence.py)
    refresh_steps: int = 4
    refresh_lr: float = 1e-3
    refresh_batch: int = 8
    refresh_tol: float = 0.0
    # retention (credit/retention.py)
    n_anchors: int = 8
    # meta policy (reward/inner.py)
    meta_lr: float = 1e-2
    meta_steps: int = 2
    ema_tau: float = 0.02
    batch_size: int = 16


class CamResearchCopy(nn.Module):
    """CamBaseline (CAM modules) + CAM's OutcomeHead world / consequence / policy heads + KindNormaliser."""

    def __init__(self, world_cfg: WorldConfig, cfg: CamConfig, seed: int = 0):
        super().__init__()
        cm = cam_modules()
        P, OutcomeHead = cm["probe"], cm["OutcomeHead"]
        self.cfg = cfg
        g = torch.random.fork_rng(devices=[])
        with g:
            torch.manual_seed(seed)
            self.base = P.CamBaseline(world_cfg.obs_dim, world_cfg.act_dim, world_cfg.goal_dim, d_model=cfg.d_model,
                                      n_layers=cfg.n_layers, n_heads=cfg.n_heads, d_ff=cfg.d_ff, n_slots=cfg.n_slots,
                                      n_features=cfg.n_features, value_members=cfg.value_members, hidden=cfg.hidden,
                                      seed=seed)
            self.world = OutcomeHead(cfg.d_model, 1, cfg.hidden)            # predict_world / lcl_verified analogue
            self.consequence = OutcomeHead(cfg.d_model, 1, 32)              # predict_consequence analogue
            self.policy = OutcomeHead(cfg.d_model, 1, 32)                   # predict_policy (CandidatePolicy) analogue
        self.normaliser = cm["KindNormaliser"]()

    # parameter groups as CAM's learner sees them
    def experiential_params(self) -> List[nn.Parameter]:
        return self.base.experiential_params()

    def head_params(self) -> List[nn.Parameter]:
        return (self.base.head_params() + list(self.world.parameters()) + list(self.consequence.parameters())
                + list(self.policy.parameters()))

    def encode(self, b: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Exactly CamBaseline.forward up to z / phi: obs -> TokenBatch -> core -> trunk + CandidateAttention."""
        P = load_probe()
        obs = b["obs"]
        B, T, _ = obs.shape
        pad = torch.ones(B, T, dtype=torch.bool)
        m = self.base
        tok = P.TokenBatch(x=m.obs_proj(obs) * pad.unsqueeze(-1), pad_mask=pad, time=b["time"].to(torch.float64),
                           kind_ids=torch.zeros(B, T, dtype=torch.long), values=torch.zeros(B, T, 1, dtype=torch.float64),
                           value_mask=torch.zeros(B, T, 1, dtype=torch.bool))
        out = m.core(tok, None)
        e_a, e_g = m.act_proj(b["acts"]), m.goal_proj(b["goal"])
        z = m.trunk(out.b, e_a, e_g) + m.attend(e_a, out.h, pad)
        phi = m.feature_map(z, m.q_emb.expand(B, 1, -1))[:, :, 0]          # [B, N, F]
        return {"b": out.b, "h": out.h, "z": z, "phi": phi}

    def world_logits(self, z: Tensor) -> Tensor:
        return self.world(z)[..., 0]

    def value_logits(self, z: Tensor) -> Tensor:
        return self.base.value(z)                                         # [..., M]

    def policy_logits(self, z: Tensor) -> Tensor:
        return self.policy(z)[..., 0]


def gather_chosen(x: Tensor, chosen: Tensor) -> Tensor:
    """x [B, N, ...] -> [B, ...] at the executed candidate."""
    idx = chosen.view(-1, *([1] * (x.dim() - 1))).expand(-1, 1, *x.shape[2:])
    return x.gather(1, idx).squeeze(1)


# =====================================================================================================================
# The CAM learner (faithful pathways, writing state directly — exactly what the operator must govern)
# =====================================================================================================================
def adamw_cam(params: Sequence[nn.Parameter], lr: float, wd: float, betas) -> torch.optim.AdamW:
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": wd},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=betas)


def _norm(ts: Sequence[Optional[Tensor]]) -> float:
    return float(math.sqrt(sum(float(t.detach().double().pow(2).sum()) for t in ts if t is not None)))


@dataclass
class ProviderOut:
    loss: Optional[Tensor]
    metrics: Dict[str, float] = field(default_factory=dict)
    targets: Dict[str, Any] = field(default_factory=dict)       # per-target info for the evidence module
    loss_vec: Optional[Tensor] = None                           # per-target loss before reduction
    scale: float = 1.0                                          # loss = scale * mean(loss_vec)
    rows: List[int] = field(default_factory=list)               # store indices of the targets

    def weighted(self, w: Optional[Tensor]) -> Optional[Tensor]:
        if w is None or self.loss_vec is None:
            return self.loss
        return self.scale * (w.to(self.loss_vec.dtype) * self.loss_vec).mean()


class CamLearner:
    """Owns the model, CAM's two learner optimisers, the consequence-refresh optimiser, the fast state, the EMA
    target, the anchors and the experience store. Methods are the raw pathways; they write state directly."""

    def __init__(self, world_cfg: WorldConfig, cfg: CamConfig, seed: int = 0, ema: bool = False):
        cm = cam_modules()
        self.cm = cm
        self.cfg = cfg
        self.seed = seed
        self.model = CamResearchCopy(world_cfg, cfg, seed)
        self.optimizers = {"experiential": adamw_cam(self.model.experiential_params(), cfg.lr_experiential,
                                                     cfg.weight_decay, cfg.betas),
                           "heads": adamw_cam(self.model.head_params(), cfg.lr_heads, cfg.weight_decay, cfg.betas)}
        self.refresh_opt = torch.optim.AdamW(self.model.consequence.parameters(), lr=cfg.refresh_lr, weight_decay=0.0)
        self.sched_step = {"experiential": 0, "heads": 0}
        self.fast = cm["FastBeliefState"](self.model.base.fast_prior, forgetting=cfg.fast_forgetting,
                                          change_h=cfg.fast_change_h)
        self.ema = cm["EMATarget"]({"model": self.model}) if ema else None
        self.rng = random.Random(1_000 + seed)                       # replay / LCL row sampling (CAM: self.rng)
        self.anchor_gen = torch.Generator().manual_seed(9_000_011 + seed)   # RetentionProvider._gen
        self.store: List[Dict] = []                                  # experience store (episodic, raw records)
        self.matured: List[int] = []                                 # indices of matured records
        self.anchors: Dict[int, Dict[str, Tensor]] = {}              # store index -> reference b, z_chosen
        self.anchor_family: Dict[int, int] = {}
        self.anchor_scale: Dict[str, float] = {}
        self.counters = {"frequent": 0, "per_decision": 0, "refresh": 0, "meta": 0, "ema": 0, "fast": 0}
        self.lcl_target_mode = "online"                              # "online" (CAM LCL) | "ema" (LC's target net)

    # ------------------------------------------------------------------------------------------------ helpers
    def groups(self) -> Dict[str, List[nn.Parameter]]:
        return {"experiential": self.model.experiential_params(), "heads": self.model.head_params()}

    def lr_factor(self, step: int) -> float:
        w = self.cfg.warmup_steps
        return (step + 1) / w if (w > 0 and step < w) else 1.0

    # ------------------------------------------------------------------------------------------------ providers
    def world_loss(self, batch: Dict[str, Tensor]) -> ProviderOut:
        """Verified binary outcome of the executed candidate (matured outcomes only). KindNormaliser running scale is
        updated as a side effect (predict/world.py: the loss is divided by max(1, EMA |NLL|))."""
        enc = self.model.encode(batch)
        logit = gather_chosen(self.model.world_logits(enc["z"]), batch["chosen"])
        lv = F.binary_cross_entropy_with_logits(logit, batch["y_out"], reduction="none")
        nll = lv.mean()
        if logit.requires_grad:                                     # predict/world.py:467-470: side-effect write
            self.model.normaliser.update(2, float(nll.detach()))   # kind index 2 (binary)
        sc = 1.0 / self.model.normaliser.denominator(2)
        p = torch.sigmoid(logit.detach()).double()
        return ProviderOut(nll * sc, {"nll": float(nll.detach())},
                           {"kind": "world", "y": batch["y_out"].double(), "y_verified": batch["y_out"].double(),
                            "boot": torch.zeros_like(p), "p": p}, loss_vec=lv, scale=sc,
                           rows=list(batch.get("rows", [])))

    def lcl_rows(self, n: int) -> List[int]:
        """Rows with at least one later decision in the same episode recorded (bootstrappable) or episode end."""
        cand = [i for i in range(len(self.store)) if not self.store[i].get("validation")]
        if not cand:
            return []
        return [cand[self.rng.randrange(len(cand))] for _ in range(n)]

    def lcl_loss(self, rows: Optional[List[int]] = None) -> ProviderOut:
        """predict/lcl.py: n-step objective return + gamma^m max_a Q(next) bootstrapped from the ONLINE network under
        no_grad (no target network), BCE on every ensemble member of the executed candidate's value."""
        c = self.cfg
        rows = self.lcl_rows(c.lcl_rows) if rows is None else rows
        if not rows:
            return ProviderOut(None)
        recs = [self.store[i] for i in rows]
        parts, boot_idx, boot_k = [], [], []
        for i in rows:
            r = self.store[i]
            part, k = 0.0, 0
            j = i
            while k < c.lcl_n_step:
                rr = self.store[j]
                part += (c.lcl_gamma ** k) * (rr["r_obj"] if rr.get("matured", True) else 0.0)
                k += 1
                nj = j + 1
                if nj >= len(self.store) or self.store[nj]["ep"] != r["ep"]:
                    j = None
                    break
                j = nj
            parts.append(part)
            boot_idx.append(j)
            boot_k.append(k)
        batch = to_batch(recs)
        enc = self.model.encode(batch)
        q_logit = gather_chosen(self.model.value_logits(enc["z"]), batch["chosen"])       # [B, M]
        y = torch.tensor(parts, dtype=torch.float32)
        boot = torch.zeros(len(rows), dtype=torch.float32)
        bi = [n for n, j in enumerate(boot_idx) if j is not None]
        if bi:
            with torch.no_grad():
                net = self.ema.target["model"] if (self.ema is not None and self.lcl_target_mode == "ema") else self.model
                bb = to_batch([self.store[boot_idx[n]] for n in bi])
                benc = net.encode(bb)            # online network in train mode, as CAM (no buffer is touched here)
                bq = torch.sigmoid(net.value_logits(benc["z"])).mean(-1).max(-1).values.clamp_min(0.0)
                for r_, n in enumerate(bi):
                    boot[n] = (c.lcl_gamma ** boot_k[n]) * bq[r_]
        y_full = (y + boot).clamp(0.0, 1.0)
        lv = F.binary_cross_entropy_with_logits(q_logit, y_full.unsqueeze(-1).expand_as(q_logit),
                                                reduction="none").mean(-1)
        loss = lv.mean()
        p = torch.sigmoid(q_logit.detach()).mean(-1).double()
        final = [all(self.store[k].get("matured") for k in range(i, (boot_idx[n] if boot_idx[n] is not None else
                                                                     min(len(self.store), i + boot_k[n]))))
                 for n, i in enumerate(rows)]
        return ProviderOut(loss, {"value": float(loss.detach()), "y_mean": float(y_full.mean()),
                                  "verified_pos": float((y > 0).float().mean())},
                           {"kind": "lcl", "y": y_full.double(), "y_verified": y.double(), "boot": boot.double(),
                            "p": p, "final": final}, loss_vec=lv, rows=list(rows))

    def fast_prior_loss(self, batch: Dict[str, Tensor]) -> ProviderOut:
        """ALPaCA-style prequential NLL of the real outcomes along the batch (nn/fast.py online_nll): trains FastPrior
        and, through phi, the FeatureMap and everything under it."""
        enc = self.model.encode(batch)
        phi = gather_chosen(enc["phi"], batch["chosen"])                                     # [B, F]
        prior = self.model.base.fast_prior.prior("real")
        nll = self.cm["online_nll"](prior, phi.unsqueeze(0), batch["y_real"].unsqueeze(0), "real", noise_mode="nig")
        return ProviderOut(nll.mean().float(), {"nll": float(nll.mean().detach())})

    def add_anchors(self, idx: Sequence[int], family: int) -> int:
        """AnchorSet.add: store the CURRENT model's b and z_chosen as references (eval mode, no grad)."""
        fresh = [i for i in idx if i not in self.anchors][:256]
        if not fresh:
            return 0
        was = self.model.training
        self.model.eval()
        with torch.no_grad():
            b = to_batch([self.store[i] for i in fresh])
            enc = self.model.encode(b)
            zc = gather_chosen(enc["z"], b["chosen"])
        self.model.train(was)
        for n, i in enumerate(fresh):
            self.anchors[i] = {"latent_b": enc["b"][n].clone(), "latent_z": zc[n].clone()}
            self.anchor_family[i] = family
        for k in ("latent_b", "latent_z"):
            vals = torch.stack([a[k] for a in self.anchors.values()])
            self.anchor_scale[k] = float(vals.pow(2).mean())
        return len(fresh)

    def retention_loss(self) -> ProviderOut:
        """RetentionProvider: MSE of b and z_chosen to stored references on n_anchors anchors drawn evenly over the
        anchored families (credit/retention.py:160-183)."""
        fams = sorted(set(self.anchor_family.values()))
        if not fams:
            return ProviderOut(None)
        per = max(1, self.cfg.n_anchors // len(fams))
        ids: List[int] = []
        for f in fams:
            pool = [i for i, ff in self.anchor_family.items() if ff == f]
            take = torch.randperm(len(pool), generator=self.anchor_gen)[:per].tolist()
            ids += [pool[t] for t in take]
        ids = ids[:max(self.cfg.n_anchors, len(fams))]
        b = to_batch([self.store[i] for i in ids])
        enc = self.model.encode(b)
        zc = gather_chosen(enc["z"], b["chosen"])
        tot = 0.0
        for k, cur in (("latent_b", enc["b"]), ("latent_z", zc)):
            ref = torch.stack([self.anchors[i][k] for i in ids])
            tot = tot + (cur - ref).pow(2).mean(-1).mean() / max(self.anchor_scale.get(k, 1.0), 1e-8)
        return ProviderOut(tot, {"n_anchors": float(len(ids))})

    # ------------------------------------------------------------------------------------------------ pathways
    def collect(self, providers: Sequence[str], batch: Optional[Dict[str, Tensor]]
                ) -> Tuple[Dict[str, List[Optional[Tensor]]], Dict[str, ProviderOut]]:
        outs = self.forward_providers(providers, batch)
        return self.grads_from(outs), outs

    def grads_from(self, outs: Dict[str, ProviderOut], weights: Optional[Dict[str, Tensor]] = None
                   ) -> Dict[str, List[Optional[Tensor]]]:
        params = self.groups()["experiential"] + self.groups()["heads"]
        live = []
        for k, o in outs.items():
            loss = o.weighted((weights or {}).get(k))
            if loss is not None and loss.requires_grad:
                live.append((k, loss))
        grads = {}
        for i, (k, loss) in enumerate(live):
            grads[k] = list(torch.autograd.grad(loss, params, retain_graph=i < len(live) - 1, allow_unused=True))
        return grads

    def forward_providers(self, providers: Sequence[str], batch: Optional[Dict[str, Tensor]]) -> Dict[str, ProviderOut]:
        outs: Dict[str, ProviderOut] = {}
        for name in providers:
            if name == "world":
                outs[name] = self.world_loss(batch)
            elif name == "lcl":
                outs[name] = self.lcl_loss()
            elif name == "fast_prior":
                outs[name] = self.fast_prior_loss(batch)
            elif name == "retention":
                outs[name] = self.retention_loss()
            else:
                raise KeyError(name)
        return outs

    def apply_grads(self, grads: Dict[str, List[Optional[Tensor]]], lr_scale: Optional[Dict[str, float]] = None,
                    sample_scale: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """The tail of _frequent_update: max_share balancing of the experiential gradient, per-group clip, warm-up lr,
        AdamW step. ``lr_scale`` (evidence-aware strategies) multiplies the group learning rate for this step only;
        ``sample_scale`` multiplies a provider's gradient (relative weighting)."""
        c = self.cfg
        gp = self.groups()
        exp_p, head_p = gp["experiential"], gp["heads"]
        params = exp_p + head_p
        ne = len(exp_p)
        if sample_scale:
            grads = {k: [None if x is None else x * float(sample_scale.get(k, 1.0)) for x in g] for k, g in grads.items()}
        exp_norm = {k: _norm(g[:ne]) for k, g in grads.items()}
        tot = sum(exp_norm.values())
        scale = {k: 1.0 for k in grads}
        nonzero = [k for k, v in exp_norm.items() if v > 0]
        if len(nonzero) > 1:
            top = max(nonzero, key=lambda k: exp_norm[k])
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
        info: Dict[str, Any] = {"grad_norm": {}, "delta": {}, "exp_norm_by_loss": exp_norm}
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params):
            for p in params:
                p.grad = None
            info["skipped"] = "non-finite"
            return info
        before = [p.detach().clone() for p in params]
        for g, ps in (("experiential", exp_p), ("heads", head_p)):
            wg = [p for p in ps if p.grad is not None]
            info["grad_norm"][g] = float(torch.nn.utils.clip_grad_norm_(wg, c.clip)) if wg else 0.0
            if wg:
                base_lr = c.lr_experiential if g == "experiential" else c.lr_heads
                lr = base_lr * self.lr_factor(self.sched_step[g]) * float((lr_scale or {}).get(g, 1.0))
                for pg in self.optimizers[g].param_groups:
                    pg["lr"] = lr
                self.optimizers[g].step()
                self.sched_step[g] += 1
        for p in params:
            p.grad = None
        with torch.no_grad():
            info["delta"] = {"experiential": _norm([p - b for p, b in zip(exp_p, before[:ne])]),
                             "heads": _norm([p - b for p, b in zip(head_p, before[ne:])])}
        return info

    def frequent_update(self, providers: Sequence[str], batch: Optional[Dict[str, Tensor]], **kw) -> Dict[str, Any]:
        self.model.train()
        grads, outs = self.collect(providers, batch)
        if not grads:
            return {"skipped": "no provider produced a loss", "outs": outs}
        info = self.apply_grads(grads, **kw)
        info["outs"] = outs
        self.counters["frequent"] += 1
        return info

    def run_providers(self, names: Sequence[str], steps: int = 1, **kw) -> List[Dict[str, Any]]:
        """credit/learner.py:380-400: per-decision frequent updates restricted to the named providers (the retention
        provider is not among them: these steps carry no retention term)."""
        out = []
        for _ in range(max(1, steps)):
            out.append(self.frequent_update(list(names), None, **kw))
            self.counters["per_decision"] += 1
        return out

    def consequence_refresh(self, idx: int, val_idx: Sequence[int]) -> Dict[str, Any]:
        """ConsequenceRefresher.step: head-only AdamW on detached z; revert weights + optimiser (not RNG, not the
        normaliser) if the held-out NLL rose by more than refresh_tol."""
        c = self.cfg
        head = self.model.consequence
        same = [i for i in range(max(0, idx - 64), idx) if self.store[i]["ep"] == self.store[idx]["ep"]
                and self.store[i].get("matured")]

        def nll(ids):
            if not ids:
                return None
            with torch.no_grad():
                b = to_batch([self.store[i] for i in ids])
                z = self.model.encode(b)["z"]
                lg = gather_chosen(head(z)[..., 0], b["chosen"])
                return float(F.binary_cross_entropy_with_logits(lg, b["y_out"]))

        before = nll(list(val_idx))
        snap = ({k: v.detach().clone() for k, v in head.state_dict().items()}, copy.deepcopy(self.refresh_opt.state_dict()))
        for _ in range(c.refresh_steps):
            k = max(0, c.refresh_batch - 1)
            ids = [idx] + self.rng.sample(same, min(k, len(same)))
            b = to_batch([self.store[i] for i in ids])
            with torch.no_grad():
                z = self.model.encode(b)["z"]
            lg = gather_chosen(head(z)[..., 0], b["chosen"])
            loss = F.binary_cross_entropy_with_logits(lg, b["y_out"])
            self.refresh_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            self.refresh_opt.step()
        after = nll(list(val_idx))
        reverted = before is not None and after is not None and after > before + c.refresh_tol
        if reverted:
            head.load_state_dict(snap[0])
            self.refresh_opt.load_state_dict(snap[1])
        self.counters["refresh"] += 1
        return {"before": before, "after": after, "reverted": reverted}

    def meta_policy_update(self, ids: Sequence[int]) -> Dict[str, Any]:
        """reward/metalearner.py policy improvement: K functional SGD steps on theta = policy head + decision trunk
        (AdaptableSubset, adapt_trunk=True) of an advantage-weighted log-likelihood of the executed candidates, then
        ``AdaptableSubset.write`` (p.copy_) — outside the learner's AdamW, clipping and log."""
        if not ids:
            return {"skipped": True}
        c = self.cfg
        live = {"policy." + n: p for n, p in self.model.policy.named_parameters()}
        live.update({"trunk." + n: p for n, p in self.model.base.trunk.named_parameters()})
        theta = {n: p.detach().clone().requires_grad_(True) for n, p in live.items()}
        b = to_batch([self.store[i] for i in ids])
        adv = b["y_out"] - b["y_out"].mean()
        from torch.func import functional_call
        for _ in range(c.meta_steps):
            pol_p = {n[len("policy."):]: v for n, v in theta.items() if n.startswith("policy.")}
            tr_p = {n[len("trunk."):]: v for n, v in theta.items() if n.startswith("trunk.")}
            m = self.model.base
            with torch.no_grad():
                P = load_probe()
                B, T, _ = b["obs"].shape
                pad = torch.ones(B, T, dtype=torch.bool)
                tok = P.TokenBatch(x=m.obs_proj(b["obs"]), pad_mask=pad, time=b["time"],
                                   kind_ids=torch.zeros(B, T, dtype=torch.long),
                                   values=torch.zeros(B, T, 1, dtype=torch.float64),
                                   value_mask=torch.zeros(B, T, 1, dtype=torch.bool))
                out = m.core(tok, None)
                e_a, e_g = m.act_proj(b["acts"]), m.goal_proj(b["goal"])
                att = m.attend(e_a, out.h, pad)
            z = functional_call(m.trunk, tr_p, (out.b, e_a, e_g)) + att
            logits = functional_call(self.model.policy, pol_p, (z,))[..., 0]
            logp = logits.log_softmax(-1)
            lp = logp.gather(1, b["chosen"].view(-1, 1)).squeeze(1)
            ent = -(logp.exp() * logp).sum(-1).mean()
            loss = -(adv * lp).mean() - 0.01 * ent
            gs = torch.autograd.grad(loss, list(theta.values()), allow_unused=True)
            theta = {n: (v - c.meta_lr * g if g is not None else v).detach().requires_grad_(True)
                     for (n, v), g in zip(theta.items(), gs)}
        with torch.no_grad():                         # AdaptableSubset.write
            for n, p in live.items():
                p.copy_(theta[n])
        self.counters["meta"] += 1
        return {"n": len(ids)}

    def ema_update(self, tau: Optional[float] = None) -> None:
        if self.ema is None:
            return
        self.ema.update(self.cfg.ema_tau if tau is None else tau)
        self.counters["ema"] += 1

    def fast_update(self, idx: Sequence[int]) -> Dict[str, Any]:
        """FastBeliefState.update on the executed candidate's phi (detached) with the verified real outcome."""
        if not idx:
            return {}
        with torch.no_grad():
            b = to_batch([self.store[i] for i in idx])
            phi = gather_chosen(self.model.encode(b)["phi"], b["chosen"])
        info = self.fast.update(phi, b["y_real"], "real")
        self.counters["fast"] += 1
        return {"surprise": info["surprise"], "change": info["change_detected"]}

    # ------------------------------------------------------------------------------------------------ lifecycle
    def checkpoint(self) -> Dict[str, Any]:
        """What CAM's runtime checkpoint keeps: model weights (persistent state_dict), learner optimisers by name and
        schedules. Not kept: the consequence-refresh optimiser, non-persistent buffers, the RNGs (audit §4)."""
        return {"model": copy.deepcopy(self.model.state_dict()),
                "optimizers": {k: copy.deepcopy(o.state_dict()) for k, o in self.optimizers.items()},
                "sched_step": dict(self.sched_step), "fast": self.fast.state_dict()}

    def warm_start(self, ckpt: Dict[str, Any], reset_fast: bool = True) -> None:
        """Warm start from the previous run's last checkpoint: weights and optimiser moments by name; the fast state
        is reset to the learned prior (CAM: agent.py init / objective change), the refresh optimiser starts fresh."""
        self.model.load_state_dict(ckpt["model"], strict=False)
        for k, o in self.optimizers.items():
            if k in ckpt.get("optimizers", {}):
                o.load_state_dict(ckpt["optimizers"][k])
        self.sched_step = dict(ckpt.get("sched_step", self.sched_step))
        self.refresh_opt = torch.optim.AdamW(self.model.consequence.parameters(), lr=self.cfg.refresh_lr, weight_decay=0.0)
        if reset_fast:
            self.fast.reset(prior=self.model.base.fast_prior)
        elif "fast" in ckpt:
            self.fast.load_state_dict(ckpt["fast"])

    def promotion_rollback(self, promoted: Dict[str, Any]) -> None:
        """promote_learner refusal: restore the promoted weights; ``opt.state.clear()`` (moments discarded)."""
        self.model.load_state_dict(promoted["model"], strict=False)
        for o in self.optimizers.values():
            o.state.clear()


# =====================================================================================================================
# Evaluator-side metrics (ground truth never reaches the learner)
# =====================================================================================================================
@torch.no_grad()
def eval_panel(model: CamResearchCopy, panel: Dict[str, np.ndarray], chunk: int = 256,
               analytic: Any = None) -> Dict[str, Any]:
    """Held-out verified-prediction quality of the world head: mean KL(p_true || p_hat) (excess cross-entropy, nats),
    Brier, regret of the argmax choice; value-head within-decision rank agreement with p_true. Runs in eval mode and
    leaves every buffer untouched."""
    was = model.training
    model.eval()
    n = len(panel["fam"])
    pw, qv, phis = [], [], []
    for s in range(0, n, chunk):
        idx = np.arange(s, min(n, s + chunk))
        enc = model.encode(panel_batch(panel, idx))
        pw.append(torch.sigmoid(model.world_logits(enc["z"])).double().numpy())
        qv.append(torch.sigmoid(model.value_logits(enc["z"])).mean(-1).double().numpy())
        phis.append(enc["phi"].double().numpy())
    model.train(was)
    p_hat = np.clip(np.concatenate(pw), 1e-6, 1 - 1e-6)
    q = np.concatenate(qv)
    pt = np.clip(panel["p_true"], 1e-9, 1 - 1e-9)
    kl = pt * np.log(pt / p_hat) + (1 - pt) * np.log((1 - pt) / (1 - p_hat))
    best = pt.max(1)
    regret = best - pt[np.arange(n), p_hat.argmax(1)]
    agree = float((q.argmax(1) == pt.argmax(1)).mean())
    out = {"kl": float(kl.mean()), "kl_by_family": {int(f): float(kl[panel["fam"] == f].mean())
                                                   for f in np.unique(panel["fam"])},
           "brier": float(((p_hat - panel["p_true"]) ** 2).mean()), "regret": float(regret.mean()),
           "value_top1_agree": agree, "phi": np.concatenate(phis)}
    return out


def stable_rank(w: Tensor) -> float:
    s = torch.linalg.svdvals(w.detach().double())
    return float((s ** 2).sum() / (s[0] ** 2)) if s.numel() and float(s[0]) > 0 else 0.0


def core_stable_rank(model: CamResearchCopy) -> float:
    vals = [stable_rank(p) for n, p in model.base.core.named_parameters() if p.dim() == 2 and min(p.shape) > 1]
    return float(np.mean(vals)) if vals else float("nan")
