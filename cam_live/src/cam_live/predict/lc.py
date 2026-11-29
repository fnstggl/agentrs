"""cam_live.predict.lc — LC: the complete learning cycle (amendment 2026-11-29d, Directive 1 §4-§7, §9; Directive 2
§1, §3, §5). Section ``lc`` of the configuration, **off by default** (``LCConfig.enabled``).

The smallest intervention that closes experience -> neural learning -> better action, built on the existing shared
architecture (the experiential core, its decision trunk z = F(b, e_a, e_g), ``predict.world.LatentTransition``) with
two small heads added. Three gaps of the evidence (EU, LA, the attempt-5 counterfactual) are addressed by three loss
terms on the *same* central latent; nothing bypasses z:

(a) **Long-horizon goal-conditioned value.** Q(z_t(a), g) ~ E[sum_k gamma^k r_{t+k}], r the goal's verified reward
    (the objective: the verified change of its own success metric, e.g. the share of its acceptance checks that pass;
    a relabelled goal: 1 at the decision whose action produced that verified outcome; terminal at completion),
    trained by sequence replay over the actual trajectories with the n-step target

        y_t = sum_{k<m} gamma^k r_{t+k} + gamma^m max_a' Q_target(z_{t+m}(a'), g)       m = min(n, T - t)

    (no bootstrap once g was completed inside the m steps). Q_target is an exponential moving average of the whole
    online network (core, trunk, encoders, heads; ``EMATarget``). Imagined rollouts are never labels: every target
    is built from executed steps and verified outcomes; the only model term is the stabilised bootstrap. ``n_step``
    = 1 with ``bootstrap`` false is the one-step value of LA's Q (the ablation).

(b) **Learning before the final goal (hindsight relabelling).** A share ``her_ratio`` of the sampled decisions is
    relabelled to an outcome that was *independently verified later in the same trajectory* (HER "future"); the goal
    text is the verified outcome's own description in the same template as an objective (``goal_text``), so the
    value of "what advances this goal" generalises through the goal encoder. Only verified outcomes that occurred
    become goals (``her_goal``); information actions are never counted as achievement; how the world works is
    learned separately from what advances a goal by the outcome head (every executed action's result class, from
    every experience, goal-free) and by the transition objective (c).

(c) **A central latent that keeps decision-relevant distinctions.** The action-conditioned transition
    ``LatentTransition(z_t, dt = k * decision_s, b_t)`` predicts the EMA target network's belief of the window k
    decisions later, k in ``horizons`` (1 / 4 / 16; BYOL-style cosine loss on the normalised belief, the target
    stop-gradient), with VICReg variance / covariance terms on the online beliefs of the batch (anti-collapse).
    Because z already carries the action, the predicted future changes with the action; ``action_sensitivity``
    measures it.

Selection (rule ``lc_value``, used by the LC harness; the agent's rules are unchanged): pi(a) proportional to
pi0(a) exp(beta_t (Q(a) - max Q) / sigma_t), executed with an epsilon floor. pi0 is the backbone's prior; beta_t =
``authority_max`` x the gate's level. The **authority gate** (``AuthorityGate``) is fed only matured, executed
decisions: the correlation between the *predicted advantage* Q(a_t) - sum_a pi(a) Q(a) and the realised return
G_t (the realised discounted return of the objective), controlling for the predicted state value sum_a pi(a) Q(a)
(a partial correlation; standard error at least the leave-one-objective-out jackknife's, >= 3 objectives). Its
level is a one-sided lower confidence bound scaled to [0, 1]: a value whose
preferences between actions do not predict realised returns gets no authority however large it is, and authority
grows only as they demonstrably do.

All functions that build training targets are pure and unit-tested (``tests/predict/test_lc.py``).
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .world import LatentTransition, _EnsembleMLP

#: the template shared by objectives and relabelled goals (data, not a strategy)
GOAL_TEMPLATE = "Achieve the verified outcome: {outcome}"


def goal_text(outcome: str) -> str:
    return GOAL_TEMPLATE.format(outcome=str(outcome).strip())


@dataclass
class LCConfig:
    enabled: bool = False
    gamma: float = 0.9
    n_step: int = 4
    bootstrap: bool = True
    target_tau: float = 0.02                 # EMA rate of the target network per training step
    her: bool = True
    her_ratio: float = 0.5
    horizons: Tuple[int, ...] = (1, 4, 16)
    decision_s: float = 60.0                 # nominal seconds per decision for the transition's elapsed-time input
    w_value: float = 1.0
    w_outcome: float = 0.5
    w_transition: float = 0.5
    w_var: float = 0.5                       # VICReg variance hinge on the online beliefs
    w_cov: float = 0.02
    var_floor: float = 0.5                   # per-dimension std floor of the RMS-normalised belief (unit RMS)
    train_core: bool = True                  # false: heads only (the core, trunk and encoders stay as loaded)
    steps_per_decision: int = 3
    batch: int = 24
    lr_core: float = 1.0e-4
    lr_heads: float = 1.0e-3
    lr_trunk: float = 0.0                    # > 0: the decision trunk and the action / goal encoders at this rate
    clip: float = 1.0
    n_value_members: int = 3
    n_outcome_classes: int = 8
    hidden: int = 256
    authority_max: float = 20.0
    authority_full: float = 0.5              # LCB of the advantage correlation at which authority is full
    authority_min_n: int = 8
    authority_conf: float = 1.645            # one-sided 95 %
    authority_recent: int = 4                # the gate judges the newest 4 objectives (an improving model recovers)
    authority_min_clusters: int = 3
    explore_eps: float = 0.05
    explore_ig: float = 0.0                  # weight of the value ensemble's spread in selection (exploration only)
    explore_rate: float = 0.0                # share of decisions that are experiments (LA's experimental policy)
    explore_beta: float = 10.0               # authority of the *untrusted* value sample inside an experiment
    explore_info: float = 0.0                # weight of the transition ensemble's disagreement inside an experiment
    explore_mix: float = 0.5                 # share of pi_X in an experiment (the rest pi0)
    prior_temp: float = 1.0                  # pi0 = softmax(prior / prior_temp)
    attend: bool = False                     # CandidateAttention: candidates read the core's own token states into z
    w_verified: float = 0.0                  # > 0: head "will this action yield an independently verified outcome"
    explore_verified: float = 0.0            # its logit's weight inside an experiment (exploration only)
    glm_authority: bool = False              # v6: in-run GLM head on z for the goal family + betting authority
    glm_k: int = 32                          # random-projection features of the normalised z(a)
    glm_prior_var: float = 1.0
    glm_noise: float = 0.05                  # observation noise variance of the goal reward
    glm_forget: float = 0.98                 # per-update forgetting (retention dominated by the current run)
    bet_alpha: float = 0.05                  # authority is full when the betting wealth reaches 1 / alpha
    hindsight_gate: bool = False             # the gate also sees the value's prequential predictions for a fixed,
                                             # pre-declared set of verifiable outcome goals (achieved or not)
    prio_share: float = 0.0                  # share of each batch drawn from decisions <= n_step before a verified
                                             # outcome or reward (prioritised sequence replay)

    @classmethod
    def from_cfg(cls, cfg: Any) -> "LCConfig":
        sec = dict(cfg.section("lc")) if hasattr(cfg, "section") else {}
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(sec) - known)
        if unknown:
            raise KeyError(f"unknown keys in the 'lc' config section: {unknown}")
        if "horizons" in sec:
            sec["horizons"] = tuple(int(h) for h in sec["horizons"])
        return cls(**sec)


# ================================================================================================ heads
class GoalValueHead(nn.Module):
    """Q(z) [..., M] logits of the discounted probability-like return (sigmoid), one per ensemble member."""

    def __init__(self, d: int, hidden: int = 256, n_members: int = 3, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed) * 31 + 7)
        self.n_members = n_members
        self.norm = nn.LayerNorm(d)
        self.body = _EnsembleMLP(n_members, d, hidden, 1, out_std=0.01, generator=g)
        self.bias = nn.Parameter(torch.full((n_members,), -2.0))

    def forward(self, z: Tensor) -> Tensor:
        x = self.norm(z)
        o = self.body(x.unsqueeze(0).expand((self.n_members,) + x.shape)).squeeze(-1)   # [M, ...]
        o = o + self.bias.view((-1,) + (1,) * (o.dim() - 1))
        return o.movedim(0, -1)                                                          # [..., M]


class CandidateAttention(nn.Module):
    """z_t(a) += W_o Attn(q = e_a, k = v = H_t): each candidate reads the experiential core's OWN contextualised token
    states H_t [B, T, D] (``CoreOutput.h``), not the raw items - "what happened when I did something like this", inside
    the central representation. EU's readout bypassed the core (it read the items' fixed content channel); this
    reads the core's output and writes into z, so everything downstream (value, outcome, transition) is a function of
    z. Registered in the experiential group (it is part of E, not a head). The output projection starts at zero, so
    z is unchanged at initialisation (``lc.attend``, off by default)."""

    def __init__(self, d: int, n_heads: int = 4):
        super().__init__()
        self.n_heads, self.dh = n_heads, d // n_heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.o.weight)

    def forward(self, e_a: Tensor, h: Tensor, pad: Tensor) -> Tensor:
        """e_a [B, N, D], h [B, T, D], pad [B, T] (True = real) -> [B, N, D] residual for z."""
        B, N, D = e_a.shape
        T = h.shape[1]
        q = self.q(self.nq(e_a)).view(B, N, self.n_heads, self.dh).transpose(1, 2)
        kv = self.nk(h)
        k = self.k(kv).view(B, T, self.n_heads, self.dh).transpose(1, 2)
        v = self.v(kv).view(B, T, self.n_heads, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)                       # [B, H, N, T]
        att = att.masked_fill(~pad.view(B, 1, 1, T), float("-inf")).softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(B, N, D)
        return self.o(o)


class OutcomeHead(nn.Module):
    """p(result class of the executed action | z): how the world responds, goal-free."""

    def __init__(self, d: int, n_classes: int = 8, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, n_classes))

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


def attach_lc_heads(model: Any, lc: LCConfig, seed: int = 0) -> Dict[str, nn.Module]:
    """Register the LC heads on a ``CamLiveModel`` (group heads, so they are in every checkpoint)."""
    d = int(model.d_model)
    heads = {
        "lc_value": GoalValueHead(d, lc.hidden, lc.n_value_members, seed),
        "lc_outcome": OutcomeHead(d, lc.n_outcome_classes, lc.hidden),
        "lc_transition": LatentTransition(d, hidden=lc.hidden, n_members=3, seed=seed + 11, prior_scale=1.0),
    }
    for k, m in heads.items():
        model.register_head(k, m.to(model.device))
    if lc.w_verified > 0:
        heads["lc_verified"] = OutcomeHead(d, 1, lc.hidden)
        model.register_head("lc_verified", heads["lc_verified"].to(model.device))
    if lc.attend:
        att = CandidateAttention(d)
        model.register_head("lc_attend", att.to(model.device), group="experiential")
        heads["lc_attend"] = att
    return heads


def outcome_class(status: str, failure_class: str, n: int) -> int:
    """Generic result class: a stable hash of (status, failure class) into ``n`` buckets (no environment vocabulary)."""
    import zlib
    return int(zlib.crc32(f"{status}/{failure_class}".encode()) % n)


# ================================================================================================ pure target maths
def td_target(t: int, rewards: Sequence[float], term: Optional[int], T: int, n: int, gamma: float,
              bootstrap: bool = True) -> Tuple[float, Optional[int]]:
    """n-step target of decision ``t`` in a trajectory of ``T`` executed decisions: ``rewards[k]`` is the goal's
    verified reward of decision k (k < T), ``term`` the decision whose outcome completed the goal (terminal; None:
    not completed). Returns (partial return, bootstrap index): the target is partial + gamma^(index - t) *
    V_target(window index) when the index is not None, with m = min(n, T - t):

        partial = sum_{k < m, t + k <= term} gamma^k r_{t+k};  bootstrap at t + m unless the goal terminated before.

    Truncation at T is not termination: the window after the last decision is bootstrapped."""
    if t < 0 or t >= T:
        raise ValueError(f"decision {t} outside a trajectory of {T}")
    if term is not None and term < t:
        raise ValueError("the goal was completed before this decision: not a valid sample for it")
    m = min(int(n), T - t)
    part = 0.0
    for k in range(m):
        part += gamma ** k * float(rewards[t + k])
        if term is not None and t + k == term:
            return part, None
    if not bootstrap:
        return part, None
    return part, t + m


def indicator_rewards(j: Optional[int], T: int) -> List[float]:
    """The reward sequence of a goal that is one verified outcome: 1 at the decision that achieved it."""
    return [1.0 if (j is not None and k == j) else 0.0 for k in range(T)]


def nstep_value(t: int, rewards: Sequence[float], term: Optional[int], T: int, n: int, gamma: float,
                v: Sequence[float], bootstrap: bool = True) -> float:
    """The full target with bootstrap values ``v[k]`` for window k (k = 0..T)."""
    part, idx = td_target(t, rewards, term, T, n, gamma, bootstrap)
    if idx is None:
        return part
    return part + gamma ** (idx - t) * float(v[idx])


def her_goal(achievements: Sequence[Tuple[int, str]], objective: Tuple[str, Optional[int]], t: int,
             rng: random.Random, ratio: float) -> Tuple[str, Optional[int], bool]:
    """(goal outcome, achievement decision or None, relabelled?) for a sample at decision ``t``.

    ``achievements``: (decision index, verified outcome description) of every outcome the environment verified in
    the trajectory; ``objective``: (the objective's outcome description, its achievement decision or None). With
    probability ``ratio`` the goal becomes an outcome verified at a decision >= t ("future" strategy); the original
    objective otherwise, or when nothing was verified at or after t. Nothing that was not verified ever becomes an
    achieved goal."""
    future = [(j, o) for j, o in achievements if j >= t]
    if future and rng.random() < ratio:
        j, o = future[rng.randrange(len(future))]
        # the first decision at which that outcome was verified (an outcome achieved twice counts from its first)
        j = min(jj for jj, oo in achievements if oo == o and jj >= t)
        return o, j, True
    return objective[0], objective[1], False


def realised_return(t: int, rewards: Sequence[float], term: Optional[int], gamma: float,
                    horizon: Optional[int] = None) -> float:
    """Monte-Carlo discounted return from decision t over the executed decisions (truncated after ``horizon``
    decisions and at the goal's completion)."""
    out = 0.0
    end = len(rewards) if horizon is None else min(len(rewards), t + int(horizon))
    for k in range(t, end):
        out += gamma ** (k - t) * float(rewards[k])
        if term is not None and k == term:
            break
    return out


# ================================================================================================ anti-collapse
def vicreg_terms(x: Tensor, floor: float) -> Tuple[Tensor, Tensor]:
    """(variance hinge, off-diagonal covariance) of a batch x [B, D] (Bardes et al. 2022)."""
    if x.shape[0] < 2:
        z = x.sum() * 0.0
        return z, z
    xc = x - x.mean(0, keepdim=True)
    std = torch.sqrt(xc.var(0) + 1e-4)
    var = F.relu(floor - std).mean()
    cov = (xc.T @ xc) / (x.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off ** 2).sum() / x.shape[1]


def pairwise_rel_distance(x: Tensor) -> float:
    """Mean pairwise distance / mean norm (EU's collapse measure: 0.52 at initialisation, 0.05-0.08 collapsed)."""
    if x.shape[0] < 2:
        return float("nan")
    d = torch.cdist(x.float(), x.float())
    n = x.shape[0]
    return float(d.sum() / (n * (n - 1)) / x.float().norm(dim=-1).mean().clamp_min(1e-9))


# ================================================================================================ target network
class EMATarget:
    """An exponential-moving-average copy of a set of modules (no gradient; ``update`` after each step)."""

    def __init__(self, modules: Dict[str, nn.Module]):
        self.online = modules
        self.target = {k: copy.deepcopy(m).eval() for k, m in modules.items()}
        for m in self.target.values():
            for p in m.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update(self, tau: float) -> None:
        for k, m in self.online.items():
            for pt, po in zip(self.target[k].parameters(), m.parameters()):
                pt.mul_(1.0 - tau).add_(po.detach(), alpha=tau)
            for bt, bo in zip(self.target[k].buffers(), m.buffers()):
                bt.copy_(bo)

    @torch.no_grad()
    def hard_sync(self) -> None:
        self.update(1.0)


# ================================================================================================ selection
def select_probs(logp0: Tensor, q: Tensor, beta: float, sigma: float, eps: float,
                 q_sd: Optional[Tensor] = None, ig: float = 0.0) -> Tuple[Tensor, Tensor]:
    """(executed distribution, learned distribution before the floor) over N candidates.

    pi ~ pi0 exp(beta (Q - max Q) / sigma [+ ig sd(Q)]); executed = (1 - eps) pi + eps / N."""
    v = (q - q.max()) / max(float(sigma), 1e-6)
    s = logp0 + float(beta) * v
    if q_sd is not None and ig > 0:
        s = s + float(ig) * q_sd / max(float(sigma), 1e-6)
    pi = torch.softmax(s, -1)
    n = pi.shape[-1]
    return (1.0 - eps) * pi + eps / n, pi


def experiment_probs(logp0: Tensor, q_sample: Tensor, beta_x: float, sigma: float,
                     info: Optional[Tensor] = None, kappa: float = 0.0, mix: float = 0.5,
                     verified_logit: Optional[Tensor] = None, kappa_v: float = 0.0) -> Tensor:
    """The experimental policy (LA's, docs/LA.md 2.4, plus an information term): pi_X ~ pi0 exp(beta_x (Q_sample -
    max) / sigma + kappa info) from ONE posterior sample of the *untrusted* value (an ensemble member) and ``info`` =
    the standardised epistemic disagreement of the transition ensemble about each candidate's consequence (its
    randomised prior functions disagree about actions never tried; training makes the members agree where there are
    data - uncertainty reduction, Plan2Explore-like). The action is drawn from mix pi_X + (1 - mix) pi0 (LA: mix
    0.5). Exploration only: neither term is ever counted as achievement, and the authority gate's level is fed by
    realised returns, not by these scores."""
    v = (q_sample - q_sample.max()) / max(float(sigma), 1e-6)
    s = logp0 + float(beta_x) * v
    if info is not None and kappa > 0:
        s = s + float(kappa) * info
    if verified_logit is not None and kappa_v > 0:      # "this action will yield a verified outcome" (goal-free)
        s = s + float(kappa_v) * verified_logit.clamp(-8.0, 8.0)
    px = torch.softmax(s, -1)
    return mix * px + (1.0 - mix) * logp0.exp()


def standardise(x: Tensor) -> Tensor:
    return (x - x.mean()) / (x.std() + 1e-9) if x.numel() > 1 else torch.zeros_like(x)


class AuthorityGate:
    """Authority from matured, executed decisions only. Each decision contributes (predicted advantage A = Q(a_t) -
    V_t, predicted state value V_t = sum_a pi(a) Q(a), realised return G_t, its objective as the cluster). The
    statistic is the partial correlation of G with A controlling for V: does the action CAM prefers lead to a better
    realised return than the situation alone predicts? (A raw correlation of A with G - V would share the model's
    own -V term and pass spuriously.) Decisions of one objective are not independent (one achievement raises the
    return of every earlier decision; a repeated action repeats its A), so the standard error is the larger of the
    Fisher one and a leave-one-objective-out jackknife, and at least ``min_clusters`` objectives must contribute.
    The one-sided lower confidence bound scaled to [0, 1] at ``full`` is the level. Realised returns without variance
    (nothing achieved yet) give no authority. State: the rows (reset = new calibration)."""

    def __init__(self, full: float = 0.5, min_n: int = 8, conf: float = 1.645, min_clusters: int = 3,
                 recent: int = 0):
        self.full, self.min_n, self.conf, self.min_clusters = float(full), int(min_n), float(conf), int(min_clusters)
        self.recent = int(recent)            # > 0: only the newest ``recent`` objectives (an improving model is judged
        self.rows: List[Tuple[float, float, float, str]] = []    # on what it predicts now, not on its first steps)

    def _active(self) -> List[Tuple[float, float, float, str]]:
        if self.recent <= 0:
            return self.rows
        order: List[str] = []
        for r in self.rows:
            if r[3] not in order:
                order.append(r[3])
        keep = set(order[-self.recent:])
        return [r for r in self.rows if r[3] in keep]

    @property
    def pairs(self) -> List[Tuple[float, float, float, str]]:
        return self.rows

    def add(self, pred_adv: float, v_hat: float, realised: float, cluster: str = "") -> None:
        if all(math.isfinite(x) for x in (pred_adv, v_hat, realised)):
            self.rows.append((float(pred_adv), float(v_hat), float(realised), str(cluster)))

    @staticmethod
    def _r(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
        sy = math.sqrt(sum((y - my) ** 2 for y in ys))
        if sx <= 1e-12 or sy <= 1e-12:
            return None
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)

    @classmethod
    def _partial(cls, rows: Sequence[Tuple[float, float, float, str]]) -> float:
        A = [r[0] for r in rows]
        V = [r[1] for r in rows]
        G = [r[2] for r in rows]
        r_ga = cls._r(G, A)
        if r_ga is None:
            return 0.0
        r_gv, r_av = cls._r(G, V), cls._r(A, V)
        if r_gv is None or r_av is None:
            return r_ga
        den = math.sqrt(max(1e-12, (1.0 - r_gv ** 2) * (1.0 - r_av ** 2)))
        return max(-1.0, min(1.0, (r_ga - r_gv * r_av) / den))

    def corr(self) -> Optional[float]:
        """Partial correlation r(G, A | V) (None below 5 rows; 0 when G or A has no variance)."""
        rows = self._active()
        if len(rows) < 5:
            return None
        return self._partial(rows)

    def clusters(self) -> List[str]:
        n: Dict[str, int] = {}
        for r in self._active():
            n[r[3]] = n.get(r[3], 0) + 1
        return [c for c, k in n.items() if k >= 3]

    def lcb(self) -> Optional[float]:
        r = self.corr()
        rows = self._active()
        n = len(rows)
        cl = self.clusters()
        if r is None or n < max(6, self.min_n) or len(cl) < self.min_clusters:
            return None
        clamp = lambda x: max(min(x, 0.999999), -0.999999)        # noqa: E731
        z = math.atanh(clamp(r))
        zs = [math.atanh(clamp(self._partial([x for x in rows if x[3] != c]))) for c in cl]
        K = len(zs)
        mz = sum(zs) / K
        se_j = math.sqrt((K - 1) / K * sum((x - mz) ** 2 for x in zs))
        se = max(se_j, 1.0 / math.sqrt(n - 4))
        return math.tanh(z - self.conf * se)

    def level(self) -> float:
        lo = self.lcb()
        if lo is None:
            return 0.0
        return float(min(1.0, max(0.0, lo / self.full)))

    def state_dict(self) -> Dict[str, Any]:
        return {"rows": list(self.rows), "full": self.full, "min_n": self.min_n, "conf": self.conf,
                "min_clusters": self.min_clusters, "recent": self.recent}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.rows = [tuple(p) for p in d.get("rows", [])]


class InRunGLM:
    """XA's in-run goal-family head on z (v6): Bayesian linear regression of the executed action's verified goal
    reward on fixed random-projection features of its layer-normalised decision latent z_t(a) (+ bias), updated after
    every executed decision (prequential: a prediction is made before its outcome), with exponential forgetting so
    that the current run dominates. Not reset between the objectives of a lifetime (one world); a new lifetime /
    weights-only transfer starts it from the prior. State, not parameters."""

    def __init__(self, d: int, k: int = 32, prior_var: float = 1.0, noise: float = 0.05, forget: float = 0.98,
                 seed: int = 0):
        g = torch.Generator().manual_seed(int(seed) * 131 + 17)
        self.P = torch.randn(d, k, generator=g, dtype=torch.float64) / math.sqrt(d)
        self.k, self.noise, self.forget, self.prior_var = k + 1, float(noise), float(forget), float(prior_var)
        self.A = torch.eye(self.k, dtype=torch.float64) / self.prior_var
        self.b = torch.zeros(self.k, dtype=torch.float64)
        self.n = 0

    def features(self, z: Tensor) -> Tensor:
        """z [..., D] -> [..., k + 1]"""
        z = z.detach().to("cpu", torch.float64)
        z = (z - z.mean(-1, keepdim=True)) / (z.std(-1, keepdim=True) + 1e-9)
        x = z @ self.P
        return torch.cat([x, torch.ones(x.shape[:-1] + (1,), dtype=torch.float64)], -1)

    def predict(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        S = torch.linalg.inv(self.A)
        m = S @ self.b
        mu = x @ m
        var = (x @ S * x).sum(-1) + self.noise
        return mu.float(), var.float()

    def update(self, x: Tensor, y: float) -> None:
        prior = torch.eye(self.k, dtype=torch.float64) / self.prior_var
        self.A = prior + self.forget * (self.A - prior)
        self.b = self.forget * self.b
        x = x.to(torch.float64)
        self.A = self.A + torch.outer(x, x) / self.noise
        self.b = self.b + x * float(y) / self.noise
        self.n += 1

    def state_dict(self) -> Dict[str, Any]:
        return {"A": self.A.clone(), "b": self.b.clone(), "n": self.n}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.A, self.b, self.n = d["A"].clone(), d["b"].clone(), int(d["n"])


def betting_increment(pi_l: Tensor, pi0: Tensor, p_exec: Tensor, a: int, reward: float) -> float:
    """Off-policy, propensity-weighted increment of the test "the head's policy pi_L beats pi0" (LA's construction,
    docs/LA.md 2.5): x = (pi_L(a) - pi0(a)) / p(a) * r / B with B = max_a' |pi_L - pi0| / p (predictable), r in
    [0, 1] the verified goal reward; E[x | past] = (V_L - V_0) / B <= 0 under H0, |x| <= 1."""
    ratio = (pi_l - pi0) / p_exec.clamp_min(1e-12)
    B = float(ratio.abs().max())
    if B <= 1e-12:
        return 0.0
    return float(ratio[a]) * max(0.0, min(1.0, float(reward))) / B


def action_sensitivity(pred: Tensor) -> float:
    """Mean pairwise distance between candidates' predicted next beliefs / their mean norm ([N, D]): 0 means the
    prediction ignores the action."""
    return pairwise_rel_distance(pred)
