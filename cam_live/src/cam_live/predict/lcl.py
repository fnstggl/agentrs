"""cam_live.predict.lcl — LC's learning cycle inside the live agent (directive 2026-11-30: "convert acquired neural
knowledge into better ordinary consequential decisions"). Section ``lcl`` of the configuration.

LC (``predict/lc.py``, ``scripts/lc_cycle.py``, docs/LC.md) showed on the full-size Ornith CAM that a goal-free
head "this action yields an independently verified outcome" learned from every executed action, read from the
action-conditioned decision latent z_t(a) = DecisionTrunk(b_t, e(a), e(g)) with CandidateAttention over the core's
own token states, improves verified outcomes - but only through experiments, because (i) the goal value ranked at
chance in exploit states and (ii) the authority earned by experiment-chosen actions was spent on a different
(ordinary) policy. This module puts the mechanism into the agent itself and closes both gaps:

* **One shared acquired understanding, trained by the live continual learner** (provider ``lcl``, frequent
  timescale, the learner's own optimizers and checkpoints; ``ContinualLearner.run_providers`` adds per-decision
  steps, EU's refresh recipe). Every loss recomputes z from the stored window through the experiential core, so
  the gradients reach the core, the trunk, the encoders and CandidateAttention, not only detached heads:
    - ``lcl_verified``: P(the action yields a *new* independently verified outcome | h, a) - goal-free, every
      matured executed decision is a label (verified positives and verified negatives; a pending verification is
      never a label);
    - ``lcl_value``: Q(h, a, g) ~ discounted probability that goal g is verifiably achieved, n-step targets over
      the executed trajectory, bootstrapped from the online network without gradient (no bootstrap at the end of a
      trajectory), for the objective g = O (its verified reward: ``reward_signals.verified_progress_delta``) and,
      by hindsight relabelling, for intermediate outcomes u that were verified later in the same trajectory
      (reward 1 at the decision whose action produced it) - P(outcome | history, action, outcome query, horizon);
    - ``lcl_intent``: I(h, u | O) ~ the discounted verified objective return that followed achieving u (horizon
      ``intent_horizon``): the learned usefulness of an intermediate outcome for the objective, separate from
      knowing how to achieve it. Only outcomes that were achieved get labels.
  Mechanism-relevant replay (the current and previous objective) is mixed with broader retention replay.

* **Ordinary policy from the shared values** (rule ``lcl`` on top of the configured base rule, normally
  ``calibrated_residual``): U(a) = w_obj Q(a | O) + w_rep sum_u w(u) Q(a | u) + w_ver P_verified(a), over the
  outcomes u of CAM's repertoire not yet achieved in this objective (w uniform, or concentrated on the active
  intention). pi_ord ~ pi_base exp(alpha (U - E_base U) / sigma), sigma a historical scale of realised rewards.

* **Policy-specific, distribution-aware authority.** Separate anytime-valid betting tests (LA's ``BettingTest``)
  with the exact executed propensities: (1) consequence prediction (prequential log-loss of ``lcl_verified``
  against a base-rate forecaster), (2) the experimental policy against pi_base, (3) the *ordinary learned policy*
  pi_L (full authority) against pi_base, (4) learned intention selection against no intention. alpha =
  alpha_max x level(3): evidence earned by experiments never confers ordinary authority.
  Circular starvation is removed by **bounded policy-level experimentation**: a share ``probe_rate`` of decisions
  executes pi_L itself, so the policy that will act accrues direct evidence; the logged behaviour probability is
  the exact mixture mu = e pi_X + r pi_L + (1 - e - r) pi_ord. The increment
  x = (pi_L(a) - pi_base(a)) / mu(a) r / B (B = max |pi_L - pi_base| / mu) has E[x | past] = (V_L - V_base) / B.

* **Learned intentions condition generation.** At each decision CAM's intention head scores its repertoire of
  verified-outcome goals; an intention is sampled from (1 - lam) delta_O + lam q_learned (lam = max(intent_probe,
  level(4))), held for ``intent_commit`` decisions or until achieved, given to the backbone's proposer as a data
  line of the digest, and weights U. Its evidence is the verified objective progress during the commitment.

* **Diverse exploration** (2026-12-01). The experimental policy is pi_X = (1 - lam) pi_X^LC + lam q_div: LC's
  anchored experiment (a tilt of pi_base mixed with pi_base) and q_div, uniform over the operations (approach
  clusters) of the feasible offered candidates and over the distinct approaches within them, tilted by an
  exploratory value E in [0, 1] (expected information novelty of the result, discounted by what CAM's earlier results
  of the same approach already told it, x epistemic uncertainty; external writes weighted down unless their
  consequences are learned) - independent of the prior, so an alternative the backbone all but excludes is still
  tried. need = 1 - level(consequence) x reliability sets lam and the experiment rate. Experience support: an
  approach executed and matured ``support_experience`` times gets full support for its learned advantage.

Nothing here invents outcomes: novelty, information and experiment scores are exploration terms only; rewards are
signed verifier observations; unexecuted actions get no labels.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .lc import CandidateAttention, GoalValueHead, OutcomeHead, goal_text, standardise
from ..reward.validity import BettingTest

VERIFIABLE = "verifiable"


@dataclass
class LCLConfig:
    enabled: bool = False
    hidden: int = 256
    n_members: int = 3
    attend: bool = True
    # ---- training (provider "lcl")
    weight: float = 1.0
    steps_per_decision: int = 2
    batch: int = 12
    gamma: float = 0.9
    n_step: int = 3
    bootstrap: bool = True
    her_ratio: float = 0.5
    w_value: float = 1.0
    w_verified: float = 1.0
    w_intent: float = 0.5
    recent_share: float = 0.6            # share of a batch from the current and the previous objective
    intent_horizon: int = 8
    max_objectives: int = 48
    # ---- selection (rule "lcl")
    w_obj: float = 1.0
    w_rep: float = 1.0
    w_ver: float = 1.0
    alpha_max: float = 4.0
    alpha_fixed: float = -1.0            # >= 0: fixed authority (matched evaluations), no evidence needed
    probe_rate: float = 0.2              # bounded policy-level experimentation with the learned ordinary policy
    explore_rate: float = 0.2            # designated experiments (uncertainty-driven)
    explore_beta: float = 4.0
    explore_info: float = 1.0
    explore_verified: float = 1.0
    explore_mix: float = 0.5
    eps: float = 0.02
    support_lo_nats: float = -20.0       # behaviour support: the backbone's raw prior log-score relative to its best
    support_hi_nats: float = -10.0       # candidate; no learned advantage at or below lo, all of it at or above hi
    bet_alpha: float = 0.05
    sigma0: float = 0.3
    # ---- intentions
    intent: bool = True
    intent_probe: float = 0.2
    intent_beta: float = 4.0
    intent_commit: int = 4
    intent_fixed: float = -1.0           # >= 0: fixed intention authority (matched evaluations)
    max_repertoire: int = 24
    digest: bool = True
    learn: bool = True                   # false: no lcl gradient steps (the no-update twin / frozen evaluation)
    # --- 2026-11-30 targeted integrations (each component earns ordinary influence through its own betting test,
    # fed by probes that execute the component at full strength; nothing has influence before evidence) ---
    reward_residual: bool = True         # the meta-learned reward's policy (head ``predict_policy``) as a residual
    reward_beta_max: float = 1.0         # its scale in the probe policy (and the meta-gradient's deployed policy)
    plan: bool = True                    # imagined continuations: the planner's transition ensemble + LCL's values
    plan_beta_max: float = 1.0           # scale of the planning advantage (reward units, as U) at full evidence
    plan_depth: int = 2                  # imagined steps at most (also bounded by the planner's accuracy controller)
    plan_intent: float = 1.0             # weight of an intention's imagined continuation (x the planning evidence)
    adapt: bool = True                   # surprise-driven reliability of learned influence (changed mechanics)
    adapt_k: float = 0.5                 # CUSUM allowance (standardised surprise of the consequence head)
    adapt_h: float = 4.0                 # CUSUM threshold: persistent unexpected consequences
    adapt_floor: float = 0.25            # learned influence is reduced to at least this share after a change
    adapt_recover: float = 0.1           # per matured decision without surprise, reliability regains this share
    adapt_window: int = 32               # "recent" decisions emphasised in LCL replay while reliability is low
    # --- repetition recovery (2026-12-01): after `recovery_after` consecutive results that told CAM nothing new, a
    # share of decisions (growing to `recovery_rate_max`) samples among operations not used in the last
    # `recovery_window` actions, weighted by the base policy and the learned prediction of new content; logged as mode
    # "recovery" inside the exact behaviour probability; it is exploration, never reward ---
    recovery: bool = True
    recovery_after: int = 3
    recovery_after_internal: int = 4     # ... or this many consecutive reads of CAM's own records (reassessment)
    recovery_rate_max: float = 0.5
    recovery_window: int = 6
    # --- diverse exploration (2026-12-01; live discord-100-live-20261130T233954Z: every decision offered external
    # alternatives - 8.3 distinct external approaches per decision - but p_base put 4.7 % of its mass on them and LCL's
    # utility was flat, so the experimental policy, a tilt of p_base mixed with p_base, inherited the trap). The
    # experimental policy mixes in q_div: uniform over the operations (approach clusters) of the feasible offered
    # candidates, tilted by exploratory value in [0, 1] (``LCLController._explore_values``: expected information
    # novelty of the result x epistemic uncertainty, external writes weighted down unless their consequences are
    # learned); its share and the experiment rate grow with the need to explore, 1 - consequence level x reliability.
    # Exploration only: never reward, never labels ---
    diverse: bool = True
    diverse_beta: float = 3.0            # tilt of q_div (exploratory values in [0, 1]: clusters differ <= e^beta)
    diverse_min: float = 0.25            # share of q_div in the experimental policy at full consequence evidence ...
    diverse_max: float = 0.75            # ... and without any
    explore_need: float = 1.0            # experiment rate explore_rate x (1 + explore_need x need) (adapt; earlier
                                         # explore_rate x (2 - reliability))
    explore_rate_max: float = 0.5
    explore_write: float = 0.25          # exploratory weight of an external write, raised to consequence level x
                                         # reliability x its predicted verified outcome when that is larger
    support_experience: int = 3          # executions (matured) of an approach that give its learned values full
                                         # support whatever the backbone's prior (0: prior support only)
    explore_digest: bool = True          # CAM's exploratory focus as a data block of the proposer's digest
    # --- RF (2026-12-03, docs/RF.md section 6): the learned objective relevance of verifiable intermediate outcomes
    # (feedback.lcl_relevance). Off: every verified positive counts 1 (as before). On: the weight of a positive is
    # a rho(g, u) + (1 - a), a = the relevance's authority from prospective evidence (0 until earned) ---
    relevance: bool = False
    relevance_targets: bool = True       # the soft label of lcl_verified: the largest weight among the positives
    relevance_repertoire: bool = True    # the ordinary utility's repertoire weights proportional to the weights
    relevance_fixed: float = -1.0        # >= 0: fixed relevance authority (matched evaluations), no evidence needed
    relevance_horizon: int = 6           # decisions of verified objective progress credited to an outcome
    relevance_seed: int = 0

    @classmethod
    def from_cfg(cls, cfg: Any) -> "LCLConfig":
        sec = dict(cfg.section("lcl")) if hasattr(cfg, "section") else {}
        unknown = sorted(set(sec) - set(cls.__dataclass_fields__))
        if unknown:
            raise KeyError(f"unknown keys in the 'lcl' config section: {unknown}")
        return cls(**sec)


def attach_lcl_heads(model: Any, c: LCLConfig, seed: int = 0) -> Dict[str, Any]:
    """Register the heads at build time (before any checkpoint load, so their saved tensors load)."""
    d = int(model.d_model)
    heads: Dict[str, Any] = {}
    for name, mod, group in (("lcl_value", GoalValueHead(d, c.hidden, c.n_members, seed + 101), "heads"),
                             ("lcl_intent", GoalValueHead(d, c.hidden, c.n_members, seed + 211), "heads"),
                             ("lcl_verified", OutcomeHead(d, 1, c.hidden), "heads")):
        if name in getattr(model, "heads", {}):
            heads[name] = model.heads[name]
        else:
            heads[name] = model.register_head(name, mod, group=group)
    if c.attend:
        heads["lcl_attend"] = model.heads["lcl_attend"] if "lcl_attend" in model.heads else \
            model.register_head("lcl_attend", CandidateAttention(d), group="experiential")
    return heads


# ================================================================================================ experience
@dataclass
class Step:
    """What LCL reads of one stored decision."""
    exp_id: str
    r_obj: float                     # the decision's verified objective reward (0 when it has none)
    achieved: List[str]              # verified positive intermediate outcomes produced by its action
    new: Optional[bool]              # it produced a verified positive change; None = a verification is pending
    has_verifiable: bool
    asked: List[str] = field(default_factory=list)    # descriptions of the verifiable outcomes the action attempted


def _verifiable_queries(rec: Any) -> Dict[str, Any]:
    qs: Dict[str, Any] = {}
    res = getattr(rec, "result", None)
    for q in list(getattr(rec, "pending_queries", []) or []) + list(getattr(res, "expected_outcomes", []) or []):
        if VERIFIABLE in (q.categories or []):
            qs[q.query_id] = q
    return qs


def outcome_text(q: Any) -> str:
    return str(q.description or q.metric).strip()


def read_trajectory(records: Sequence[Any]) -> List[Step]:
    """Steps of one objective's executed decisions in order (records without a decision or result are skipped).
    Verifiable queries ask about a change the action attempted (environments issue none for an action that could
    change nothing), so ``new`` is True when a verifiable query of the action was answered positively by the
    verifier, False when they were all answered otherwise (or it had none and its result is in), None while a
    verification is pending."""
    out: List[Step] = []
    for rec in records:
        if getattr(rec, "decision", None) is None or getattr(rec, "result", None) is None:
            continue
        qs = _verifiable_queries(rec)
        ans = {o.query_id: o for o in (rec.outcomes or []) if o.query_id in qs}
        ach = []
        for qid, q in qs.items():
            o = ans.get(qid)
            if o is not None and o.verified and o.value is not None and float(o.value) > 0 \
                    and o.status == "observed":
                ach.append(outcome_text(q))
        pending = any(qid not in ans for qid in qs)
        new = True if ach else (None if pending else False)
        rs = (rec.decision.diagnostics or {}).get("reward_signals") if isinstance(rec.decision.diagnostics,
                                                                                    dict) else None
        r = float(rs.get("verified_progress_delta", 0.0)) if isinstance(rs, dict) else 0.0
        out.append(Step(rec.exp_id, max(0.0, min(1.0, r)) if math.isfinite(r) else 0.0, ach, new, bool(qs),
                        sorted({outcome_text(q) for q in qs.values()})))
    return out


def first_achieved(steps: Sequence[Step], t: int) -> List[Tuple[int, str]]:
    """(index, outcome) of every outcome first verified at or after decision t (its first verification)."""
    first: Dict[str, int] = {}
    for i, s in enumerate(steps):
        for u in s.achieved:
            first.setdefault(u, i)
    return sorted([(j, u) for u, j in first.items() if j >= t])


def nstep_parts(rewards: Sequence[float], t: int, n: int, gamma: float, term: Optional[int],
                bootstrap: bool) -> Tuple[float, Optional[int]]:
    """(discounted reward over the next min(n, T - t) decisions, bootstrap index or None). No bootstrap after the
    goal's completion or at the end of the stored trajectory (the window after the last decision is not stored)."""
    T = len(rewards)
    m = min(int(n), T - t)
    part = 0.0
    for k in range(m):
        part += gamma ** k * float(rewards[t + k])
        if term is not None and t + k == term:
            return part, None
    if not bootstrap or t + m >= T:
        return part, None
    return part, t + m


def realised(rewards: Sequence[float], j: int, horizon: int, gamma: float) -> float:
    return sum(gamma ** (k - j) * float(rewards[k]) for k in range(j, min(len(rewards), j + int(horizon))))


# ================================================================================================ provider
class LCLLoss:
    """Learner provider ``lcl`` (frequent timescale; reads its own trajectories, so ``uses_batch`` is False)."""

    timescale = "frequent"
    uses_batch = False
    needs_latents = False
    adapter_grad = False
    carries_lifetime = False

    def __init__(self, heads: Dict[str, Any], c: LCLConfig, trajectories: Any, seed: int = 0):
        self.name = "lcl"
        self.heads, self.c = heads, c
        self.weight = float(c.weight)
        self.trajectories = trajectories            # callable: () -> [(objective_id, [records in order])], newest last
        self.rng = random.Random(f"lcl:{seed}")
        self.steps = 0
        self.recency = 0.0                          # share of recent-pool draws from the newest decisions (adapt)
        #: RF: record -> soft label of a decision with a verified positive (None: 1, as before)
        self.relevance_label: Any = None

    def eligible(self, record: Any) -> bool:
        return getattr(record, "result", None) is not None

    def state_dict(self) -> Dict[str, Any]:
        return {"steps": self.steps, "rng": list(self.rng.getstate()[1]), "rng_v": self.rng.getstate()[0]}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.steps = int(d.get("steps", 0))
        try:
            self.rng.setstate((d["rng_v"], tuple(d["rng"]), None))
        except Exception:  # noqa: BLE001 — a fresh stream is fine
            pass

    # ------------------------------------------------------------------------------------------------ sampling
    def _sample(self) -> List[Tuple[List[Any], List[Step], int]]:
        trajs = [(oid, recs) for oid, recs in (self.trajectories() or []) if recs][-self.c.max_objectives:]
        pools: List[Tuple[List[Any], List[Step]]] = []
        for _, recs in trajs:
            recs = [r for r in recs if getattr(r, "decision", None) is not None and r.result is not None]
            if recs:
                pools.append((recs, read_trajectory(recs)))
        if not pools:
            return []
        B = int(self.c.batch)
        recent = pools[-2:]
        out: List[Tuple[List[Any], List[Step], int]] = []
        n_recent = int(round(self.c.recent_share * B)) if len(pools) > 2 else B
        cur_recs, cur_steps = pools[-1]
        out.append((cur_recs, cur_steps, len(cur_steps) - 1))           # the newest decision, always
        while len(out) < n_recent:
            if self.recency > 0 and self.rng.random() < self.recency:   # changed mechanics: the newest experience
                w = max(1, min(len(cur_steps), int(self.c.adapt_window)))
                out.append((cur_recs, cur_steps, len(cur_steps) - 1 - self.rng.randrange(w)))
                continue
            recs, steps = recent[self.rng.randrange(len(recent))]
            out.append((recs, steps, self.rng.randrange(len(steps))))
        while len(out) < B:
            recs, steps = pools[self.rng.randrange(len(pools))]
            out.append((recs, steps, self.rng.randrange(len(steps))))
        return out

    # ------------------------------------------------------------------------------------------------ latents
    def _z(self, model: Any, b: Tensor, h: Tensor, pad: Tensor, e_a: Tensor, e_g: Tensor) -> Tensor:
        z = model.decision_latent(b, e_a, e_g)
        att = self.heads.get("lcl_attend")
        if att is not None:
            z = z + att(e_a, h, pad)
        return z

    def loss(self, model: Any, batch: Any, store: Any) -> Tuple[Optional[Tensor], Dict[str, float]]:
        if not self.c.learn:
            return None, {}
        rows = self._sample()
        if not rows:
            return None, {}
        c = self.c
        recs_t, goals, obj_goals, ver_y, ver_m = [], [], [], [], []
        parts, boot, int_rows = [], [], []
        for recs, steps, t in rows:
            rec = recs[t]
            obj = rec.goal_text
            fut = first_achieved(steps, t)
            if c.her_ratio > 0 and fut and self.rng.random() < c.her_ratio:
                j, u = fut[self.rng.randrange(len(fut))]
                rew = [1.0 if k == j else 0.0 for k in range(len(steps))]
                g, term = goal_text(u), j
            else:
                rew = [s.r_obj for s in steps]
                g = obj
                term = None
            part, bi = nstep_parts(rew, t, c.n_step, c.gamma, term, c.bootstrap)
            recs_t.append(rec)
            goals.append(g)
            obj_goals.append(obj)
            parts.append(part)
            boot.append((recs[bi], g) if bi is not None else None)
            boot_k = (bi - t) if bi is not None else 0
            parts[-1] = (part, boot_k)
            nw = steps[t].new
            y_v = 1.0 if nw else 0.0
            if nw and self.relevance_label is not None:      # RF: a positive counts what it is learned to be worth
                y_v = max(0.0, min(1.0, float(self.relevance_label(rec))))
            ver_y.append(y_v)
            ver_m.append(nw is not None)
            if fut:                                    # intention usefulness: what followed achieving u
                j, u = fut[self.rng.randrange(len(fut))]
                y_i = realised([s.r_obj for s in steps], j, c.intent_horizon, c.gamma)
                int_rows.append((len(recs_t) - 1, goal_text(u), min(1.0, y_i)))
        dev = model.device
        ctx = [store.items(r.context_item_refs) for r in recs_t]
        tok = model.tokenize(ctx)
        out = model.core_forward(tok, None)
        e_a, _ = model.encode_actions([[r.decision.chosen] for r in recs_t])               # [B, 1, D]
        e_g = model.encode_goals(goals)
        e_o = model.encode_goals(obj_goals)
        z = self._z(model, out.b, out.h, tok.pad_mask, e_a, e_g)[:, 0]                      # [B, D]
        q_logit = self.heads["lcl_value"](z)                                               # [B, M]
        # n-step targets, bootstrapped from the online network without gradient
        y = torch.tensor([p for p, _ in parts], dtype=torch.float32, device=dev)
        bi_rows = [i for i, x in enumerate(boot) if x is not None]
        if bi_rows:
            with torch.no_grad():
                brecs = [boot[i][0] for i in bi_rows]
                btok = model.tokenize([store.items(r.context_item_refs) for r in brecs])
                bout = model.core_forward(btok, None)
                cands = [[cv.action for cv in r.decision.candidates] or [r.decision.chosen] for r in brecs]
                be_a, bmask = model.encode_actions(cands)
                be_g = model.encode_goals([boot[i][1] for i in bi_rows])
                bz = self._z(model, bout.b, bout.h, btok.pad_mask, be_a, be_g)
                bq = torch.sigmoid(self.heads["lcl_value"](bz)).mean(-1)                   # [R, N]
                bq = bq.masked_fill(~bmask.bool(), -1.0).max(-1).values.clamp_min(0.0)
                for r_, i in enumerate(bi_rows):
                    y[i] = y[i] + c.gamma ** parts[i][1] * bq[r_]
        y = y.clamp(0.0, 1.0)
        l_val = F.binary_cross_entropy_with_logits(q_logit, y.unsqueeze(-1).expand_as(q_logit))
        loss = c.w_value * l_val
        metrics = {"value": float(l_val.detach()), "y_mean": float(y.mean()), "rows": float(len(rows))}
        # goal-free verified-outcome head, on the objective-conditioned latent
        vm = torch.tensor(ver_m, device=dev)
        if c.w_verified > 0 and bool(vm.any()):
            zo = self._z(model, out.b, out.h, tok.pad_mask, e_a, e_o)[:, 0]
            vl = self.heads["lcl_verified"](zo)[:, 0]
            vy = torch.tensor(ver_y, dtype=torch.float32, device=dev)
            l_ver = F.binary_cross_entropy_with_logits(vl[vm], vy[vm])
            loss = loss + c.w_verified * l_ver
            metrics["verified"] = float(l_ver.detach())
            metrics["verified_pos"] = float(vy[vm].mean())
        if c.w_intent > 0 and int_rows:
            idx = torch.tensor([i for i, _, _ in int_rows], device=dev)
            e_u = model.encode_goals([u for _, u, _ in int_rows]).unsqueeze(1)              # [R, 1, D]
            zi = self._z(model, out.b[idx], out.h[idx], tok.pad_mask[idx], e_u, e_o[idx])[:, 0]
            il = self.heads["lcl_intent"](zi)
            iy = torch.tensor([v for _, _, v in int_rows], dtype=torch.float32, device=dev)
            l_int = F.binary_cross_entropy_with_logits(il, iy.unsqueeze(-1).expand_as(il))
            loss = loss + c.w_intent * l_int
            metrics["intent"] = float(l_int.detach())
        self.steps += 1
        return loss, metrics


# ================================================================================================ evidence
class RestartBetting:
    """Anytime-valid evidence that recovers from an improving model's early losses: a mixture, with fixed weights,
    of LA's ``BettingTest`` wealth processes started at decisions 0, 8, 16, 32, 64, ... (a process not started yet
    counts as wealth 1). Each started process is a nonnegative supermartingale with initial value 1 under H0 (E[x |
    past] <= 0), and so is the weighted average: P(sup_t W_t >= 1 / alpha) <= alpha (Ville). Without restarts the
    test bets on the all-time mean, so the losses of a head before it learned keep its authority at 0 (LCL, first
    ServiceLab lifetime: the consequence test's log-wealth stuck at -1.28)."""

    STARTS = (0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)

    def __init__(self, alpha: float, cap: float = 0.75):
        self.alpha, self.cap = float(alpha), float(cap)
        self.t = 0
        self.w = [1.0 / len(self.STARTS)] * len(self.STARTS)
        self.parts: List[Optional[BettingTest]] = [None] * len(self.STARTS)
        self.max_log_w = 0.0

    def update(self, x: float) -> None:
        for i, s in enumerate(self.STARTS):
            if self.parts[i] is None and self.t >= s:
                self.parts[i] = BettingTest(alpha=self.alpha, sign=1, cap=self.cap)
            if self.parts[i] is not None:
                self.parts[i].update(x)
        self.t += 1
        self.max_log_w = max(self.max_log_w, self.log_w)

    @property
    def log_w(self) -> float:
        tot = 0.0
        for w, p in zip(self.w, self.parts):
            tot += w * (math.exp(min(p.log_w, 700.0)) if p is not None else 1.0)
        return math.log(max(tot, 1e-300))

    def state_dict(self) -> Dict[str, Any]:
        return {"alpha": self.alpha, "cap": self.cap, "t": self.t, "max_log_w": self.max_log_w,
                "parts": [None if p is None else p.state_dict() for p in self.parts]}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        if "parts" not in d:                 # a plain BettingTest's state (older checkpoints): its single process
            bt = BettingTest(alpha=float(d.get("alpha", self.alpha)), sign=1, cap=float(d.get("cap", self.cap)))
            bt.load_state_dict(d)
            self.t = int(bt.t)
            self.parts = [bt] + [None] * (len(self.STARTS) - 1)
            return
        self.t, self.max_log_w = int(d["t"]), float(d.get("max_log_w", 0.0))
        parts = []
        for st in d["parts"]:
            if st is None:
                parts.append(None)
            else:
                bt = BettingTest(alpha=self.alpha, sign=1, cap=self.cap)
                bt.load_state_dict(st)
                parts.append(bt)
        self.parts = parts + [None] * (len(self.STARTS) - len(parts))


# ================================================================================================ selection maths
def support_weights(raw_logp: Sequence[Optional[float]], lo_nats: float, hi_nats: float,
                    contradicted: Optional[Sequence[bool]] = None,
                    experience: Optional[Sequence[float]] = None) -> Tensor:
    """s(a) in [0, 1]: the share of the learned advantage applied to candidate a (behaviour-constrained policy
    improvement, BCQ-style). Support: the backbone's raw prior log-score relative to its best candidate, 0 at or below
    ``lo_nats``, 1 at or above ``hi_nats``, linear between; a candidate without a prior score keeps 1. Evidence:
    ``contradicted[a]`` - the agent's own verified record already shows the change this exact action makes (the
    identical action produced its verified outcome earlier in the objective), so a *new* verified change, which the
    learned values predict, is contradicted: 0. Learned values come from executed actions; actions the backbone all but
    excludes are rarely executed, so their values are extrapolations (ServiceLab held-out at full authority: 13 of 13
    repeated no-op installs; verified head 0.90 on them). Experience (2026-12-01): ``experience[a]`` in [0, 1], the
    share of full support that executed, matured decisions of a's approach give (``support_experience``): once
    exploration has executed an action the backbone all but excludes, its learned value is no extrapolation, so the
    larger of the two counts."""
    known = [float(x) for x in raw_logp if x is not None and math.isfinite(float(x))]
    m = max(known) if known else 0.0
    out = []
    for i, x in enumerate(raw_logp):
        if x is None or not math.isfinite(float(x)):
            s = 1.0
        else:
            s = min(1.0, max(0.0, (float(x) - m - lo_nats) / (hi_nats - lo_nats)))
        if experience is not None and i < len(experience) and experience[i] is not None:
            s = max(s, min(1.0, max(0.0, float(experience[i]))))
        if contradicted is not None and i < len(contradicted) and contradicted[i]:
            s = 0.0
        out.append(s)
    return torch.tensor(out, dtype=torch.float64)


def tilt(p_base: Tensor, U: Tensor, alpha: float, sigma: float, feas: Tensor,
         support: Optional[Tensor] = None) -> Tensor:
    """pi ~ p_base exp(alpha s(a) (U - E_base U) / sigma) over the feasible candidates (s = 1 without support)."""
    pb = p_base * feas
    pb = pb / pb.sum().clamp_min(1e-12)
    if support is None:
        A = (U - (pb * U).sum()) / max(float(sigma), 1e-6)
    else:                       # centred on the supported mass: an unsupported candidate is never boosted, not even
        sp = support.to(pb.dtype)                            # relatively (its advantage is 0 and, by Jensen, the
        w = pb * sp                                          # supported group's total mass can only grow)
        w = w / w.sum().clamp_min(1e-12)
        A = sp * (U - (w * U).sum()) / max(float(sigma), 1e-6)
    s = torch.log(pb.clamp_min(1e-30)) + float(alpha) * A
    s = s.masked_fill(~feas, -math.inf)
    return torch.softmax(s, -1)


def lcl_policies(p_base: Tensor, U: Tensor, A_plan: Optional[Tensor], L: Optional[Tensor], st: "LCLState",
                 sigma: float, feas: Tensor, support: Optional[Tensor] = None) -> Dict[str, Tensor]:
    """The policies of one LCL decision, each one tilt of the base distribution by
        alpha * U + beta_p * A_plan + beta_r * sigma * L
    (U: LCL's utility, A_plan: the planning advantage - both reward units; L: the learned-reward policy residual's
    logits - log-probability units). ``ordinary``: the evidence-scaled coefficients (x reliability); ``learned``:
    U at full authority (the ordinary test's target); ``plan`` / ``reward``: ``learned`` plus that component at full
    strength (their tests' targets, compared with ``learned``); ``probe``: the mean of the targets (bounded
    policy-level experimentation that collects every test's evidence)."""
    c = st.c
    Az = A_plan if A_plan is not None else torch.zeros_like(U)
    Lz = L if L is not None else torch.zeros_like(U)

    def comp(al: float, bp: float, br: float) -> Tensor:
        return tilt(p_base, al * U + bp * Az + br * sigma * Lz, 1.0, sigma, feas, support)
    a_full = c.alpha_max if c.alpha_fixed < 0 else c.alpha_fixed
    out = {"ordinary": comp(st.alpha(), st.beta_plan() if A_plan is not None else 0.0,
                            st.beta_reward() if L is not None else 0.0),
           "learned": comp(a_full, 0.0, 0.0)}
    if A_plan is not None and c.plan:
        out["plan"] = comp(a_full, c.plan_beta_max, 0.0)
    if L is not None and c.reward_residual:
        out["reward"] = comp(a_full, 0.0, c.reward_beta_max)
    probes = [out[k] for k in ("learned", "plan", "reward") if k in out]
    out["probe"] = sum(probes) / len(probes)
    return out


def experiment_dist(p_base: Tensor, U_sample: Tensor, ver_logit: Tensor, info: Tensor, c: LCLConfig, sigma: float,
                    feas: Tensor) -> Tensor:
    """LC's experimental policy: one posterior sample of the untrusted utility, the goal-free verified head and the
    value ensemble's disagreement (exploration only), mixed with the base policy."""
    pb = p_base * feas
    pb = pb / pb.sum().clamp_min(1e-12)
    s = torch.log(pb.clamp_min(1e-30)) + c.explore_beta * (U_sample - U_sample.max()) / max(sigma, 1e-6)
    s = s + c.explore_verified * ver_logit.clamp(-8.0, 8.0) + c.explore_info * standardise(info)
    s = s.masked_fill(~feas, -math.inf)
    return c.explore_mix * torch.softmax(s, -1) + (1.0 - c.explore_mix) * pb


def information_novelty(new_infos: Sequence[float], k: float, m: float, learned: Optional[float] = None) -> float:
    """Expected share of new information in the next result of an approach (2026-12-01): the posterior mean
    (k m + sum x_i) / (k + n) over the information novelty x_i of its n executions in this objective (each result's
    share of text CAM had not seen before; ``agent._information_novelty``), prior mean m with strength k (CAM's pooled
    novelty of repeats). An approach not executed yet: ``learned`` (a learned prediction of new content, e.g.
    hcpc_novelty) when given, else 1. Repeated unchanged observations drive it towards 0."""
    vals = [min(1.0, max(0.0, float(x))) for x in new_infos if x is not None and math.isfinite(float(x))]
    if not vals:
        if learned is None or not math.isfinite(float(learned)):
            return 1.0
        return min(1.0, max(0.0, float(learned)))
    return (float(k) * float(m) + sum(vals)) / max(float(k) + len(vals), 1e-12)


def diverse_dist(groups: Sequence[str], keys: Sequence[str], value: Tensor, feas: Tensor, beta: float) -> Tensor:
    """q_div over candidates: uniform over the groups (operations: approach clusters) of the feasible candidates
    tilted by exp(beta v_g), v_g the group's best exploratory value; within a group over its distinct approaches
    (``keys``) tilted the same way; within an approach uniform over its members (near-identical candidates share one
    approach's mass). Every feasible candidate keeps positive mass and the prior plays no part: a candidate the
    backbone all but excludes gets at least 1 / (1 + (G - 1) e^beta) of a group's share."""
    n = len(groups)
    out = torch.zeros(n, dtype=torch.float64)
    idx = [i for i in range(n) if bool(feas[i])]
    if not idx:
        return out
    v = [float(x) for x in value.double()]
    by_g: Dict[str, Dict[str, List[int]]] = {}
    for i in idx:
        by_g.setdefault(str(groups[i]), {}).setdefault(str(keys[i]), []).append(i)
    gv = {g: max(v[i] for m in d.values() for i in m) for g, d in by_g.items()}
    top = max(gv.values())
    gw = {g: math.exp(float(beta) * (x - top)) for g, x in gv.items()}
    gt = sum(gw.values())
    for g, d in by_g.items():
        kv = {k: max(v[i] for i in m) for k, m in d.items()}
        kt_top = max(kv.values())
        kw = {k: math.exp(float(beta) * (x - kt_top)) for k, x in kv.items()}
        kt = sum(kw.values())
        for k, m in d.items():
            for i in m:
                out[i] = gw[g] / gt * kw[k] / kt / len(m)
    return out / out.sum().clamp_min(1e-300)


def bet_increment(pi_l: Tensor, pi_b: Tensor, mu: Tensor, a: int, r: float) -> float:
    """x = (pi_L(a) - pi_b(a)) / mu(a) * r / B, B = max |pi_L - pi_b| / mu: |x| <= 1, E[x | past] = (V_L - V_b) / B."""
    ratio = (pi_l - pi_b) / mu.clamp_min(1e-12)
    B = float(ratio.abs().max())
    if B <= 1e-12:
        return 0.0
    return float(ratio[a]) * max(0.0, min(1.0, float(r))) / B


class LCLState:
    """Non-neural LCL state of an agent: evidence (betting tests), the reward scale, the repertoire, the active
    intention and the decisions whose consequences are pending. Reset with calibration (weights-only transfer)."""

    def __init__(self, c: LCLConfig, seed: int = 0):
        self.c = c
        self.rng = random.Random(f"lcl-select:{seed}")
        self.tests = {k: RestartBetting(alpha=c.bet_alpha) for k in ("consequence", "experiment", "ordinary",
                                                                     "intention", "plan", "reward")}
        # changed mechanics (adapt): CUSUM of the consequence head's standardised surprise; reliability multiplies
        # every learned influence and recovers as predictions become reliable again (weights are never reset)
        self.ad_m, self.ad_v, self.ad_n, self.ad_c, self.reliab = 0.0, 1.0, 0, 0.0, 1.0
        self.r_n, self.r_s, self.r_ss = 0, 0.0, 0.0
        self.base_k, self.base_n = 1.0, 2.0          # base-rate forecaster of "new verified outcome"
        self.repertoire: List[str] = []
        self.pending: Dict[str, Dict[str, Any]] = {}
        self.intention: Optional[Dict[str, Any]] = None
        self.counts: Dict[str, int] = {}
        self.log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------------------------------------ levels
    def level(self, name: str) -> float:
        t = self.tests[name]
        return float(max(0.0, min(1.0, t.log_w / math.log(1.0 / self.c.bet_alpha))))

    def alpha(self) -> float:
        if self.c.alpha_fixed >= 0:
            return float(self.c.alpha_fixed)
        return self.c.alpha_max * self.level("ordinary") * self.reliab

    def beta_plan(self) -> float:
        if not self.c.plan:
            return 0.0
        if self.c.alpha_fixed >= 0:                   # frozen evaluation: full strength only with the full evidence
            return self.c.plan_beta_max * self.level("plan")
        return self.c.plan_beta_max * self.level("plan") * self.reliab

    def beta_reward(self) -> float:
        if not self.c.reward_residual:
            return 0.0
        if self.c.alpha_fixed >= 0:
            return self.c.reward_beta_max * self.level("reward")
        return self.c.reward_beta_max * self.level("reward") * self.reliab

    def note_surprise(self, ll: float) -> Optional[bool]:
        """One matured prediction's log loss (consequence head): update the CUSUM; True when it signals a change."""
        if not self.c.adapt:
            return None
        self.ad_n += 1
        sd = math.sqrt(max(self.ad_v, 1e-4))
        z = (ll - self.ad_m) / sd if self.ad_n > 4 else 0.0   # standardised against the surprise seen so far
        w = 1.0 / min(self.ad_n + 1.0, 200.0)             # running moments (window ~200 matured predictions)
        d = ll - self.ad_m
        self.ad_m += w * d
        self.ad_v = (1 - w) * self.ad_v + w * d * (ll - self.ad_m)
        self.ad_c = max(0.0, self.ad_c + z - self.c.adapt_k)
        if self.ad_c > self.c.adapt_h:
            self.ad_c = 0.0
            self.reliab = min(self.reliab, self.c.adapt_floor)
            self.counts["changes_detected"] = self.counts.get("changes_detected", 0) + 1
            return True
        if z <= 0.0 and self.reliab < 1.0:
            self.reliab = min(1.0, self.reliab + self.c.adapt_recover * (1.0 - self.reliab) + 1e-3)
        return False

    def intent_lambda(self) -> float:
        if self.c.intent_fixed >= 0:
            return float(self.c.intent_fixed)
        return max(self.c.intent_probe, self.level("intention") * self.reliab)

    def sigma(self) -> float:
        n0, s0 = 8.0, self.c.sigma0
        if self.r_n == 0:
            return s0
        m = self.r_s / self.r_n
        var = max(0.0, self.r_ss / self.r_n - m * m) * self.r_n
        return math.sqrt((n0 * s0 ** 2 + var) / (n0 + self.r_n))

    def summary(self) -> Dict[str, Any]:
        return {"alpha": self.alpha(), "beta_plan": self.beta_plan(), "beta_reward": self.beta_reward(),
                "reliability": self.reliab, "levels": {k: self.level(k) for k in self.tests},
                "log_wealth": {k: t.log_w for k, t in self.tests.items()},
                "n": {k: t.t for k, t in self.tests.items()}, "sigma": self.sigma(),
                "repertoire": len(self.repertoire), "counts": dict(self.counts)}

    # ------------------------------------------------------------------------------------------------ repertoire
    def add_outcomes(self, outcomes: Sequence[str]) -> None:
        for u in outcomes:
            if u and u not in self.repertoire:
                self.repertoire.append(u)
        self.repertoire = self.repertoire[-self.c.max_repertoire:]

    # ------------------------------------------------------------------------------------------------ state
    def state_dict(self) -> Dict[str, Any]:
        return {"tests": {k: t.state_dict() for k, t in self.tests.items()}, "r": [self.r_n, self.r_s, self.r_ss],
                "base": [self.base_k, self.base_n], "repertoire": list(self.repertoire),
                "pending": {k: {kk: vv for kk, vv in v.items()} for k, v in self.pending.items()},
                "intention": self.intention, "counts": dict(self.counts), "log": self.log[-200:],
                "adapt": [self.ad_m, self.ad_v, self.ad_n, self.ad_c, self.reliab]}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        for k, t in (d.get("tests") or {}).items():
            if k in self.tests:
                self.tests[k].load_state_dict(t)
        self.r_n, self.r_s, self.r_ss = d.get("r", [0, 0.0, 0.0])
        self.base_k, self.base_n = d.get("base", [1.0, 2.0])
        self.repertoire = list(d.get("repertoire", []))
        self.pending = dict(d.get("pending", {}))
        self.intention = d.get("intention")
        self.counts = dict(d.get("counts", {}))
        self.log = list(d.get("log", []))
        if d.get("adapt"):
            self.ad_m, self.ad_v, self.ad_n, self.ad_c, self.reliab = d["adapt"]

    # ------------------------------------------------------------------------------------------------ evidence
    def mature(self, decision_id: str, step: Step) -> Optional[Dict[str, Any]]:
        """The decision's consequences are in: update the evidence of the policy that executed it."""
        info = self.pending.pop(decision_id, None)
        if info is None or step.new is None:
            if info is not None and step.new is None:
                self.pending[decision_id] = info
            return None
        a = int(info["a"])
        mu = torch.tensor(info["mu"], dtype=torch.float64)
        pb = torch.tensor(info["p_base"], dtype=torch.float64)
        r = 1.0 if (step.new or step.r_obj > 0) else 0.0
        # reward scale (historical, never the candidate set's spread)
        self.r_n += 1
        self.r_s += r
        self.r_ss += r * r
        row: Dict[str, Any] = {"d": decision_id, "mode": info.get("mode"), "r": r}
        if "pi_l" in info:
            x = bet_increment(torch.tensor(info["pi_l"], dtype=torch.float64), pb, mu, a, r)
            self.tests["ordinary"].update(x)
            row["x_ordinary"] = x
        if "pi_x" in info:
            x = bet_increment(torch.tensor(info["pi_x"], dtype=torch.float64), pb, mu, a, r)
            self.tests["experiment"].update(x)
            row["x_experiment"] = x
        if "pi_l" in info:                        # components: each against the LCL policy it is added to
            pl = torch.tensor(info["pi_l"], dtype=torch.float64)
            for name, key in (("plan", "pi_lp"), ("reward", "pi_lr")):
                if key in info:
                    x = bet_increment(torch.tensor(info[key], dtype=torch.float64), pl, mu, a, r)
                    self.tests[name].update(x)
                    row["x_" + name] = x
        pv = info.get("p_ver")
        if pv is not None:                        # prequential: the head vs the base-rate forecaster, log loss
            pr = self.base_k / self.base_n
            y = 1.0 if step.new else 0.0
            ll = lambda p: -(y * math.log(max(p, 1e-6)) + (1 - y) * math.log(max(1 - p, 1e-6)))   # noqa: E731
            x = max(-1.0, min(1.0, (ll(pr) - ll(float(pv))) / 4.0))
            self.tests["consequence"].update(x)
            row["x_consequence"] = x
            ch = self.note_surprise(ll(float(pv)))
            if ch:
                row["change_detected"] = True
            self.base_k += y
            self.base_n += 1.0
        self.log.append(row)
        self.log = self.log[-400:]
        return row

    def end_intention(self, progress: float) -> Optional[float]:
        it = self.intention
        self.intention = None
        if not it:
            return None
        q_full, q_exec, k = it.get("q_full"), it.get("q_exec"), it.get("k")
        if q_full is None or q_exec is None or k is None:
            return None
        base = [1.0 if i == len(q_full) - 1 else 0.0 for i in range(len(q_full))]     # the last option is "none"
        x = bet_increment(torch.tensor(q_full, dtype=torch.float64), torch.tensor(base, dtype=torch.float64),
                          torch.tensor(q_exec, dtype=torch.float64), int(k), 1.0 if progress > 0 else 0.0)
        self.tests["intention"].update(x)
        return x


def imagined_values(model: Any, heads: Dict[str, Any], transition: Any, b: Tensor, e_a: Tensor, e_g0: Tensor,
                    za: Any, firsts: Tensor, feas: Tensor, dt: Tensor, depth: int, gamma: float) -> Tensor:
    """Receding-horizon imagination with the planner's transition ensemble and LCL's own goal values.

    For every first action i in ``firsts`` and every transition member m: b_1 = F_m(z(b, a_i), dt_i, b); then up to
    ``depth - 1`` greedy imagined steps (the best feasible candidate not yet used on that path, under LCL's
    Q(b_k, . | O)); the leaf value is max Q(b_d, a' | O) over the remaining feasible candidates, discounted by the
    number of imagined steps. The current candidate set stands in for future actions (an imagined future may offer
    others; an action is not repeated on a path). [len(firsts), M] float. Imagined values are hypotheses for
    selection only: never labels, never evidence."""
    n, d = e_a.shape[1], b.shape[-1]
    m = int(transition.n_members)
    k = int(firsts.numel())
    rows = k * m
    z0 = model.decision_latent(b, e_a, e_g0)[0]                                         # [N, D] plain trunk latent
    out = transition(z0[firsts], dt[firsts], b.expand(k, d))                            # member_mean [M, k, D]
    bm = out.member_mean.permute(1, 0, 2).reshape(rows, d)                              # row = first * M + member
    member = torch.arange(m, device=b.device).repeat(k)
    used = torch.zeros(rows, n, dtype=torch.bool, device=b.device)
    used[torch.arange(rows, device=b.device), firsts.repeat_interleave(m)] = True
    za_r = za if not isinstance(za, Tensor) else za.expand(rows, -1, -1)
    steps = 1
    while True:
        zf = model.decision_latent(bm, e_a.expand(rows, -1, -1), e_g0.expand(rows, -1))    # [rows, N, D]
        q = torch.sigmoid(heads["lcl_value"](zf + za_r)).mean(-1)                       # [rows, N]
        q = q.masked_fill(~feas[None] | used, float("-inf"))
        best, j = q.max(-1)
        best = torch.where(torch.isfinite(best), best, torch.zeros_like(best))
        if steps >= depth or not bool(torch.isfinite(q).any()):
            return (best * float(gamma) ** steps).reshape(k, m)
        ar = torch.arange(rows, device=b.device)
        o2 = transition(zf[ar, j], dt[j], bm)
        bm = o2.member_mean[member, ar]                                                 # each row keeps its member
        used[ar, j] = True
        steps += 1


def plan_advantage(plan: Tensor, q_obj: Tensor, feas: Tensor, gamma: float) -> Tensor:
    """What imagination adds to LCL's own values, per candidate [N] (reward units):

        A(a) = E_m[imagined continuation value after a]  -  gamma * max_{a' != a, feasible} Q(a' | O)

    the model's predicted change in the value of what remains possible: ~0 for every candidate when the transition
    model foresees no change (doing a and then the best other action is then worth gamma x that action's value now -
    the comparison removes it, so an uninformative model cannot flatten or invert LCL's ranking), > 0 for a
    preparation that makes later options better, < 0 for an action that spoils them. Q(a | O) itself is not part of
    it (no double counting of the value LCL already bootstraps)."""
    q = q_obj.to(plan.dtype)
    n = q.shape[0]
    f = feas.to(torch.bool)
    qf = q.masked_fill(~f, float("-inf"))
    excl = torch.full((n,), float("-inf"), dtype=q.dtype)
    for i in range(n):                                 # best feasible alternative to each candidate
        if n > 1:
            excl[i] = torch.cat([qf[:i], qf[i + 1:]]).max()
    excl = torch.where(torch.isfinite(excl), excl, torch.zeros_like(excl))
    return plan.mean(-1) - float(gamma) * excl


@torch.no_grad()
def score_candidates(model: Any, heads: Dict[str, Any], items: Sequence[Any], goal: str, cands: Sequence[Any],
                     outcomes: Sequence[str], *, policy: Any = None, transition: Any = None, plan_depth: int = 0,
                     feas: Optional[Sequence[bool]] = None, gamma: float = 0.9) -> Dict[str, Tensor]:
    """Per candidate: Q(a | O) [N, M], Q(a | u) [U, N, M] for each outcome u, the verified head's logit [N]; and the
    intention values I(u | O) [U, M]. With ``policy`` (head ``predict_policy``) its raw logits [N] (the learned-reward
    residual); with ``transition`` and ``plan_depth`` > 0 the imagined continuation values ``plan`` [N, M] of every
    candidate (``imagined_values``), and per outcome u ``intent_first`` [U]: the feasible candidate that pursuing u
    would take first (its best Q(a | u))."""
    tok = model.tokenize([list(items)])
    out = model.core_forward(tok, None)
    b, h, pad = out.b, out.h, tok.pad_mask
    e_a, _ = model.encode_actions([list(cands)])                                        # [1, N, D]
    gl = [goal] + [goal_text(u) for u in outcomes]
    e_g = model.encode_goals(gl)                                                        # [1 + U, D]
    G = len(gl)
    att = heads.get("lcl_attend")
    za = att(e_a, h, pad) if att is not None else 0.0
    z = model.decision_latent(b.expand(G, -1), e_a.expand(G, -1, -1), e_g) + za          # [G, N, D]
    q = torch.sigmoid(heads["lcl_value"](z))                                            # [G, N, M]
    ver = heads["lcl_verified"](z[0])[:, 0]                                             # [N]
    res = {"q_obj": q[0], "q_rep": q[1:], "ver": ver}
    if outcomes:
        e_u = e_g[1:].unsqueeze(0)                                                      # [1, U, D] as actions
        zi = model.decision_latent(b, e_u, e_g[:1]) + (att(e_u, h, pad) if att is not None else 0.0)
        res["intent"] = torch.sigmoid(heads["lcl_intent"](zi))[0]                       # [U, M]
    n = e_a.shape[1]
    if policy is not None:
        zp = model.decision_latent(b, e_a, e_g[:1])                                     # the head's own input
        res["pol"] = policy(zp, torch.ones(1, n, dtype=torch.bool, device=b.device), b).raw_logits[0]
    if transition is not None and plan_depth > 0 and n > 0:
        fm = torch.tensor([bool(x) for x in feas], device=b.device) if feas is not None and len(feas) == n \
            else torch.ones(n, dtype=torch.bool, device=b.device)
        dt = torch.tensor([max(float(getattr(getattr(a, "est_cost", None), "seconds", 1.0) or 1.0), 1.0)
                           for a in cands], device=b.device)
        firsts = torch.arange(n, device=b.device)
        res["plan"] = imagined_values(model, heads, transition, b, e_a, e_g[:1], za, firsts, fm, dt, plan_depth,
                                      gamma)
        if outcomes:                          # the candidate each intention would take first (its best Q(a | u))
            res["intent_first"] = q[1:].mean(-1).masked_fill(~fm[None], float("-inf")).argmax(-1)   # [U]
    return res
