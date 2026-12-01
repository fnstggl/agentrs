"""cam_live.predict.sl — the superlearner's neural parts and its small numerical functions (docs/SUPERLEARNER.md, phase 1).
Section ``superlearner`` of the configuration (``SLConfig``; default off).

* ``SLActor`` (head ``sl_actor``, group heads): CAM's own actor over the whole authorized pool. A *separate*
  ``CandidatePolicy`` instance (the architecture of ``predict_policy``, never its weights: that head is trained on the
  meta-learned reward R_psi and differentiated by the meta-gradient; the actor sees neither), a zero-initialised
  intention input (b~ = sg[b] + W_u e_u) and a proto-action read-out (retrieval of grounded actions from memory).
  Its inputs are detached at z and b (Dreamer's rule): the shared representation is shaped by real-consequence losses
  only.
* ``sl_reward`` (group heads): one-step reward r(b, a, g) = P(goal g's verified reward at this decision), trained on
  executed decisions with matured verified answers only (``predict.sl_loss``).
* Numerical functions (each cited where it is a re-implementation; nothing is imported from the reference code):
  ``gumbel_top_k`` (LightZero ``ptree_sez.Node.expand``: sampling K children without replacement, here vectorised as
  Gumbel-top-k), ``set_log_softmax`` / ``kl_on_set`` (LightZero ``sampled_muzero._calculate_policy_loss_disc`` with
  ``normalize_prob_of_sampled_actions``: the actor renormalised on the sampled set), ``improved_policy``
  (Gumbel-MuZero ``qtransform_completed_by_mix_value``: softmax(logits + sigma(advantage)) with our percentile scale),
  ``PercentileNormaliser`` (DreamerV3 ``Normalize(impl='perc', rate=0.01, perclo=5, perchi=95)`` with debiasing),
  ``steve_combine`` (STEVE, Buckman et al. 2018: inverse-variance weighting of the k-step targets), ``transition_ig``
  (Plan2Explore ``compute_intrinsic_reward``, in the Gaussian mutual-information form normalised by the aleatoric
  variance) and ``bald`` (BALD: H[mean p] - mean H[p_m]).

Imagined quantities produced with these functions are hypotheses for the actor's targets only: never labels of a
critic, reward, outcome or evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lc import GoalValueHead
from .policy import CandidatePolicy, PolicyConfig

HEAD_ACTOR = "sl_actor"
HEAD_REWARD = "sl_reward"


@dataclass
class SLConfig:
    enabled: bool = False
    # ---- actor (element 1)
    actor_hidden: int = 256
    actor_grad_core: bool = False        # True: the actor's KL also reaches z (ablation only; default: stop-gradient)
    proto_hidden: int = 256
    # ---- the offer (element 2)
    actor_slots: int = 4                 # Gumbel-top-k on the actor's logits over the not yet offered pool
    explore_slots: int = 2               # Gumbel-top-k on ig_beta * IG over the pool
    memory: bool = True                  # grounded action memory (Wolpertinger route)
    memory_size: int = 2048
    memory_k: int = 8
    memory_min_cos: float = 0.5
    memory_refresh: int = 32             # decisions between recomputing the memory's action embeddings
    # ---- latent search (element 3)
    search: bool = True
    k_child: int = 6                     # K': actions re-sampled by the actor at each imagined node
    depth_max: int = 3
    depth_min: int = 1                   # the measured horizon is raised to this (as LCL's plan depth; STEVE weights
                                         # decide how much an unreliable deeper horizon counts)
    deep_actions: int = 32               # actions the root actor ranks highest, scored at depth >= 3
    goals_max: int = 4
    beta_search: float = 3.0
    kappa: float = 1.0
    ret_norm_rate: float = 0.01
    ret_norm_limit: float = 0.05
    steve_var_floor: float = 1e-4        # variance floor of a horizon's target (probability units^2)
    budget_ms: float = 1500.0
    chunk_rows: int = 512
    # ---- behaviour (element 8)
    w_max: float = 1.0
    w_fixed: float = -1.0                # >= 0: fixed weight of pi_S in the ordinary policy (matched evaluations)
    probe: bool = True                   # pi_S joins LCL's probe mixture (its evidence)
    # ---- learning (element 4, provider ``superlearner``)
    learn: bool = True
    weight: float = 1.0
    steps_per_decision: int = 2
    batch: int = 8
    recent_share: float = 0.6
    max_objectives: int = 48
    reanalyse: bool = True
    reanalyse_depth: int = 2
    reanalyse_k: int = 4
    imag_nodes: int = 8                  # imagined (depth-1) nodes per replayed row in the imagined-state loss
    prior_weight: float = 1.0
    prior_halflife: float = 200.0
    prior_floor: float = 0.05
    entropy: float = 1e-3
    w_imag: float = 0.25
    w_proto: float = 0.1
    w_reward: float = 1.0
    reward_members: int = 3
    her_ratio: float = 0.5
    actor_loss: str = "kl"
    # ---- directed exploration (element 5)
    ig_beta: float = 3.0
    ig_w_consequence: float = 1.0
    ig_directed: bool = True
    ig_signal: bool = True               # IG* as one (averaged) epistemic signal of LCL's exploratory values
    ig_rate: float = 0.05                # running RMS scales of the two information-gain terms
    # ---- logging
    pool_log_max: int = 128
    digest: bool = False

    @classmethod
    def from_cfg(cls, cfg: Any) -> "SLConfig":
        sec = dict(cfg.section("superlearner")) if hasattr(cfg, "section") else {}
        unknown = sorted(set(sec) - set(cls.__dataclass_fields__))
        if unknown:
            raise KeyError(f"unknown keys in the 'superlearner' config section: {unknown}")
        c = cls(**sec)
        if c.actor_loss != "kl":
            raise ValueError("superlearner.actor_loss: only 'kl' is implemented in phase 1")
        return c


# ================================================================================================ heads
def policy_raw_logits(pol: CandidatePolicy, z: Tensor, mask: Tensor, b: Tensor) -> Tensor:
    """``CandidatePolicy``'s action logits [B, N] (its forward without the V / Q read-outs and without the check that
    every row has a feasible candidate: imagined nodes may have none left)."""
    hz = pol.in_z(z)
    m = mask.unsqueeze(-1).to(hz.dtype)
    pooled = pol.pool((hz * m).sum(1) / m.sum(1).clamp_min(1.0))
    hb = pol.in_b(b)
    inter = pol.in_zb(z) * pol.in_bb(b).unsqueeze(1) / math.sqrt(pol.cfg.hidden)
    x = F.silu(pol.mid(F.silu(pol.norm(hz + hb.unsqueeze(1) + pooled.unsqueeze(1) + inter))))
    return pol.logit_head(x).squeeze(-1)


class SLActor(nn.Module):
    """pi_theta(a | b, O, u) over any candidate set; the proto-action e_hat(b~, e_g) in action-embedding space."""

    def __init__(self, d: int, hidden: int = 256, proto_hidden: int = 256):
        super().__init__()
        self.policy = CandidatePolicy(PolicyConfig(d_model=d, hidden=hidden))
        self.intent = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.intent.weight)                 # zero-initialised: no intention = an intention at start
        self.proto = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, proto_hidden), nn.SiLU(), nn.Linear(proto_hidden, d))

    def belief(self, b: Tensor, e_u: Optional[Tensor] = None) -> Tensor:
        """b~ = b + W_u e_u (callers pass a detached b)."""
        if e_u is None:
            return b
        return b + self.intent(e_u.to(b.dtype))

    def logits(self, z: Tensor, mask: Tensor, b: Tensor, e_u: Optional[Tensor] = None) -> Tensor:
        """Raw logits [B, N] of candidates z [B, N, D] (mask [B, N]: the set the pooled summary reads)."""
        return policy_raw_logits(self.policy, z, mask, self.belief(b, e_u))

    def proto_action(self, b: Tensor, e_g: Tensor, e_u: Optional[Tensor] = None) -> Tensor:
        return self.proto(self.belief(b, e_u) + e_g.to(b.dtype))


def attach_sl_heads(model: Any, c: SLConfig, seed: int = 0) -> Dict[str, Any]:
    """Register ``sl_actor`` and ``sl_reward`` (group heads) at build time, before any checkpoint load (older
    checkpoints load them fresh). Initialised from a private seed: the global random stream is left untouched."""
    d = int(model.d_model)
    heads: Dict[str, Any] = {}
    have = getattr(model, "heads", {})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) * 7919 + 4111)
        for name, make in ((HEAD_ACTOR, lambda: SLActor(d, c.actor_hidden, c.proto_hidden)),
                           (HEAD_REWARD, lambda: GoalValueHead(d, c.actor_hidden, c.reward_members, int(seed) + 307))):
            heads[name] = have[name] if name in have else model.register_head(name, make(), group="heads")
    return heads


# ================================================================================================ sets and sampling
def gumbel_top_k(logits: Tensor, allowed: Tensor, k: int, generator: Optional[torch.Generator] = None
                 ) -> Tuple[Tensor, Tensor, Tensor]:
    """K draws without replacement from softmax(logits) over ``allowed`` (Gumbel-top-k; LightZero's discrete
    expansion ``torch.multinomial(prob, K, replacement=False)``). logits / allowed [R, N] (or [N]). Returns
    (indices [R, k] long, keys [R, k], valid [R, k] bool); invalid entries (fewer allowed than k) point at 0."""
    one = logits.dim() == 1
    if one:
        logits, allowed = logits.unsqueeze(0), allowed.unsqueeze(0)
    R, N = logits.shape
    k = max(0, min(int(k), N))
    u = torch.rand((R, N), generator=generator, dtype=torch.float64).clamp(1e-12, 1.0 - 1e-12)
    g = (-torch.log(-torch.log(u))).to(logits.device)
    keys = (logits.double() + g).masked_fill(~allowed, float("-inf"))
    top = keys.topk(k, dim=-1) if k > 0 else (torch.zeros(R, 0, dtype=keys.dtype, device=keys.device),
                                              torch.zeros(R, 0, dtype=torch.long, device=keys.device))
    vals, idx = top
    valid = torch.isfinite(vals)
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    if one:
        return idx[0], vals[0], valid[0]
    return idx, vals, valid


def set_log_softmax(logits: Tensor, mask: Tensor) -> Tensor:
    """log pi(a | S) for a in S (mask True), -inf elsewhere; a row with an empty set gives -inf everywhere."""
    x = logits.masked_fill(~mask, float("-inf"))
    m = x.max(-1, keepdim=True).values
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    lse = torch.log(torch.exp(x - m).sum(-1, keepdim=True).clamp_min(1e-300)) + m
    return (x - lse).masked_fill(~mask, float("-inf"))


def kl_on_set(target: Tensor, logits: Tensor, mask: Tensor) -> Tensor:
    """Sampled-MuZero policy loss [B]: sum_{a in S} t(a) [log t(a) - log pi(a | S)], pi renormalised on the set S the
    target was computed on (LightZero ``_calculate_policy_loss_disc``, normalize_prob_of_sampled_actions, KL).
    Candidates outside S receive no gradient."""
    lp = set_log_softmax(logits, mask)
    t = target.to(lp.dtype) * mask.to(lp.dtype)
    pos = t > 0
    lt = torch.where(pos, torch.log(t.clamp_min(1e-30)), torch.zeros_like(t))
    return torch.where(pos, t * (lt - lp), torch.zeros_like(t)).sum(-1)


def improved_policy(pi_actor: Tensor, adv: Tensor, support: Optional[Tensor], beta: float, scale: float,
                    feas: Tensor) -> Tuple[Tensor, Tensor]:
    """pi_S(a) ~ pi_actor(a) exp(beta A~(a) / S) over the feasible candidates, A~ = s A + (1 - s) min(A, 0): an action
    without support can lose mass but never gain it from extrapolated values (Gumbel-MuZero's improved policy with the
    percentile scale S instead of visit counts). Returns (pi_S, A~)."""
    A = adv.double()
    if support is not None:
        s = support.double().clamp(0.0, 1.0)
        A = s * A + (1.0 - s) * A.clamp_max(0.0)
    lp = torch.log(pi_actor.double().clamp_min(1e-30)) + float(beta) * A / max(float(scale), 1e-9)
    lp = lp.masked_fill(~feas, float("-inf"))
    return torch.softmax(lp, -1), A


class PercentileNormaliser:
    """S = max(L, EMA(P95 - P5)) with debiasing (DreamerV3 ``embodied/jax/utils.Normalize(impl='perc')``). Our values
    are probabilities, so L = 0.05 (DreamerV3's L = 1 would erase every advantage)."""

    def __init__(self, rate: float = 0.01, limit: float = 0.05, lo: float = 5.0, hi: float = 95.0):
        self.rate, self.limit, self.plo, self.phi = float(rate), float(limit), float(lo), float(hi)
        self.lo = self.hi = self.corr = 0.0
        self.n = 0

    def update(self, x: Tensor) -> None:
        x = x.detach().double().flatten()
        x = x[torch.isfinite(x)]
        if x.numel() == 0:
            return
        lo = float(torch.quantile(x, self.plo / 100.0))
        hi = float(torch.quantile(x, self.phi / 100.0))
        r = self.rate
        self.lo = (1 - r) * self.lo + r * lo
        self.hi = (1 - r) * self.hi + r * hi
        self.corr = (1 - r) * self.corr + r
        self.n += 1

    def scale(self) -> float:
        if self.corr <= 0:
            return self.limit
        return max(self.limit, (self.hi - self.lo) / self.corr)

    def state_dict(self) -> Dict[str, float]:
        return {"lo": self.lo, "hi": self.hi, "corr": self.corr, "n": self.n}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.lo, self.hi, self.corr = float(d.get("lo", 0.0)), float(d.get("hi", 0.0)), float(d.get("corr", 0.0))
        self.n = int(d.get("n", 0))


class RunningRMS:
    """Debiased EMA of the mean square: the scale of an information-gain term (IG / scale is dimensionless)."""

    def __init__(self, rate: float = 0.05):
        self.rate, self.ms, self.corr = float(rate), 0.0, 0.0

    def update(self, x: Tensor) -> None:
        x = x.detach().double().flatten()
        x = x[torch.isfinite(x)]
        if x.numel() == 0:
            return
        self.ms = (1 - self.rate) * self.ms + self.rate * float((x * x).mean())
        self.corr = (1 - self.rate) * self.corr + self.rate

    def scale(self) -> float:
        if self.corr <= 0:
            return 1.0
        return max(math.sqrt(self.ms / self.corr), 1e-8)

    def state_dict(self) -> Dict[str, float]:
        return {"ms": self.ms, "corr": self.corr}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.ms, self.corr = float(d.get("ms", 0.0)), float(d.get("corr", 0.0))


def steve_combine(targets: Sequence[Tensor], var_floor: float = 0.0) -> Tuple[Tensor, Tensor, Tensor]:
    """STEVE: targets[h] [N, S_h] samples (transition x value members) of the h-step target of each candidate.
    Q_hat = sum_h w_h mean_h, w_h ~ 1 / Var_h, sigma^2 = 1 / sum_h Var_h^-1. Returns (q_hat [N], sigma [N],
    weights [N, H+1]). A horizon whose members disagree (an unreliable model: randomised priors) gets no weight."""
    means = torch.stack([t.double().mean(-1) for t in targets], -1)                          # [N, H+1]
    var = torch.stack([(t.double().var(-1, unbiased=False) if t.shape[-1] > 1 else torch.zeros(t.shape[0],
                       dtype=torch.float64, device=t.device)) for t in targets], -1)
    var = var.clamp_min(max(float(var_floor), 1e-12))
    inv = 1.0 / var
    w = inv / inv.sum(-1, keepdim=True)
    return (w * means).sum(-1), torch.sqrt(1.0 / inv.sum(-1)), w


# ================================================================================================ information gain
def transition_ig(member_mean: Tensor, member_log_var: Tensor) -> Tensor:
    """IG_dyn = (1 / 2D) sum_d log(1 + Var_m mu_{m,d} / mean_m sigma^2_{m,d}) [...] (Plan2Explore's ensemble
    disagreement in the Gaussian mutual-information form: disagreement about learnable structure counts, irreducible
    noise - members agreeing on a large predicted variance - does not)."""
    mm = member_mean.double()
    if mm.shape[0] < 2:
        return torch.zeros(mm.shape[1:-1], dtype=torch.float64, device=mm.device)
    ep = mm.var(0, unbiased=True)
    al = torch.exp(member_log_var.double()).mean(0).clamp_min(1e-12)
    return 0.5 * torch.log1p(ep / al).mean(-1)


def bald(p: Tensor) -> Tensor:
    """BALD [...]: H[mean_m p_m] - mean_m H[p_m] of Bernoulli members p [..., M] (disagreement of the value or
    verified-outcome members about a verifiable outcome)."""
    p = p.double().clamp(1e-6, 1 - 1e-6)

    def h(x: Tensor) -> Tensor:
        return -(x * torch.log(x) + (1 - x) * torch.log(1 - x))
    return (h(p.mean(-1)) - h(p).mean(-1)).clamp_min(0.0)


# ================================================================================================ specs
_SPEC_SKIP = ("rationale", "parent_decision_id", "experiment_id", "prerequisites")   # verify kept: a re-instantiated
# action keeps its own VerificationCondition (review 2026-12-01)


def spec_compact(a: Any) -> Dict[str, Any]:
    """An ActionSpec as a compact dict (empty / default fields dropped): enough to re-encode it exactly."""
    d = a.to_dict()
    out = {}
    for k, v in d.items():
        if k in _SPEC_SKIP or v in ("", None, [], {}):
            continue
        if k == "est_cost":
            v = {kk: vv for kk, vv in v.items() if vv}
            if not v:
                continue
        if k == "timeout_s" and float(v) == 60.0:
            continue
        out[k] = v
    return out


def spec_from(d: Dict[str, Any]) -> Any:
    from ..contracts import ActionSpec
    return ActionSpec.from_dict(dict(d))


def exact_key(a: Any) -> str:
    import json
    return (f"{a.operation}:{json.dumps(a.arguments or {}, sort_keys=True, default=str)}"
            f"{'@' + str(a.target) if getattr(a, 'target', '') else ''}")


def r4(x: Optional[Tensor], n: int = 4) -> Optional[List[float]]:
    if x is None:
        return None
    return [round(float(v), n) if math.isfinite(float(v)) else None for v in x.flatten()]
