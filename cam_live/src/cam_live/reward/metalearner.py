"""cam_live.reward.metalearner — meta-learning of R_psi on the real model, inside one lifetime (spec 7.3 - 7.6).

    reward parameters psi -> inner neural update -> changed policy -> later verified outcomes -> outer update of psi

``MetaLearner`` owns the reward optimizer and is the only code that changes the ``reward`` parameter group.

* **Real policy updates.** :meth:`policy_update` applies theta <- theta - alpha * grad L_inner(theta; psi, D_support)
  to the live adaptable subset (policy head + decision trunk) with ``reward.inner.PolicyImprovementLoss`` — the very
  function the unroll differentiates — under a ``PsiGuard``. Before the update it snapshots theta and records the
  support batch (ids, cached latents, reward-input statistics) and the inner hyper-parameters as an *update event*.
  A learner that steps theta with its own optimizer calls :meth:`note_policy_update` first instead.
* **Windows.** Every decision is registered once (:meth:`internal_rewards`); decisions taken after an update event
  are its query rows. ``reward.windows.WindowBuilder`` enforces temporal separation, eligibility, propensities and
  per-group independence; rows whose own verified measurements are still pending are not used.
* **Verified utility only.** Utilities come from the ``integrity.OutcomeLedger``: signed objective outcomes
  (:meth:`admit_objective`) and authenticated verifier measurements (:meth:`admit_measurements`). The number is
  derived there from the signed record (``integrity.objective_utility`` / ``measurement_utility``); a caller-stated
  utility that disagrees is refused and logged. Only objectives with a recorded operator origin supervise
  (:meth:`register_objective`, from ``TaskSpec.origin``; unknown origin is excluded). Unsigned, fabricated,
  duplicated, imagined or self-authored outcomes are rejected there and never reach the objective.
* **Meta-update** (:meth:`meta_update`). With at least ``min_independent`` independent verified outcomes it
  recomputes theta_K(psi) functionally from each event's snapshot on the cached latents, scores the logged query
  decisions under pi_{theta_K} — on-policy only when the logged policy *is* the recomputed one (the update was
  applied by :meth:`policy_update` with the same bootstrap mix and the current psi, consecutive events chain
  exactly, and the logged propensities agree within ``on_policy_tol``), otherwise clipped importance weighting with
  the support checks of ``reward.meta`` — backpropagates to psi, applies one clipped step of the reward optimizer,
  feeds held-out groups to the promotion rule of the bootstrap mix, and returns a ``contracts.MetaUpdateRecord``.
  A skipped update returns a record too, with the reason, and leaves psi bit-identical.
* **Baseline.** The baseline of a query row never depends on that row's action or outcome: it is the mean
  utility of rows outside the row's *baseline group* — its own independent-outcome group with ``utility="direct"``,
  its whole return-to-go chain (lifetime and held-out partition) with ``utility="return_to_go"``, because the
  return-to-go of every earlier row of the chain contains this row's measured outcome — and, when no such row
  exists, the running mean of verified utility as it was when the decision was registered (prefix-only).
* **Cold start.** While the mix is above 0 the live policy is (partly) driven by the labelled bootstrap reward. The
  differentiated update uses ``meta_mix`` (default 0: the pure learned reward), i.e. it is a *shadow* update from the
  same snapshot, evaluated by importance weighting on what the live policy actually did. The mix moves only through
  ``RewardMixer.update`` on held-out verified evidence comparing the learned-reward update with the bootstrap one.
"""
from __future__ import annotations

import contextlib

import copy
import dataclasses
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Iterator

import torch
from torch import Tensor, nn

from ..contracts import (Clock, ExperienceRecord, ExperienceStore, LearningUpdateRecord, MetaUpdateRecord,
                         OutcomeObservation, OutcomeQuery, OutcomeStatus, Trust, VerifiedOutcome, new_id)
from ..learning_api import matured_outcomes
from ..nn.api import GROUP_HEADS, GROUP_REWARD
from .assemble import SignalAssembler
from .bootstrap import BootstrapReward, RewardMixer, paired_policy_value_diffs
from .inner import (POLICY_PREFIX, TRUNK_PREFIX, GroupClip, InnerBatch, InnerConfig, PolicyImprovementLoss,
                    _sig_equal, _signature, verified_progress)
from .integrity import (SUPERVISING_ORIGINS, AdmitResult, IntegrityError, OutcomeLedger, PsiGuard,
                        assert_optimizers_disjoint, assert_reward_optimizer_exclusive, params_hash, screen_verified)
from .intrinsic import IntrinsicReward
from .meta import ESTIMATOR_IMPORTANCE, ESTIMATOR_ON_POLICY, MetaGradient, MetaGradResult, Params, QueryData
from .validity import ProspectiveValidity, ValidityDecision
from .windows import WindowBuilder, held_out_groups, independence_key

__all__ = ["MetaConfig", "UpdateEvent", "MetaLearner"]


@dataclass
class MetaConfig:
    inner_lr: float = 1e-2               # alpha
    inner_steps: int = 2                 # K: inner steps per policy update
    lr_reward: float = 1e-4              # beta (Adam)
    clip_reward: float = 0.5             # norm clip of the meta-gradient
    clip_policy: float = 1.0             # in-graph norm clip of the inner gradient, policy head
    clip_trunk: float = 1.0              # ... decision trunk
    min_independent: int = 8             # independent verified outcomes needed for one meta-update
    mode: str = "unroll"                 # "unroll" | "checkpoint" | "first_order"
    unroll_events: int = 1               # consecutive update events one unroll covers (K = their steps together)
    on_policy_tol: float = 1e-3          # consistency check (max |pi_thetaK(a) - logged propensity|) on top of the
                                         # structural condition for the on-policy estimator (see module doc)
    min_meta_grad_norm: float = 0.0      # an update is applied only if |dJ/dpsi| is finite and strictly above this
    weight_clip: float = 10.0
    min_ess: float = 2.0
    min_ess_fraction: float = 0.05
    min_propensity: float = 1e-6
    heldout_fraction: Optional[float] = None   # independent groups reserved for promotion evidence (None: 0.25 under
                                         # promotion_rule "value", 0 under "validity", whose evidence is prospective)
    meta_mix: Optional[float] = 0.0      # bootstrap weight inside the differentiated update (None: the live mix)
    utility: str = "direct"              # "direct" | "return_to_go" credit of verified measurements (RW: "direct" — a
                                         # decision's own signed outcomes; the return-to-go of a long objective is
                                         # dominated by later decisions' outcomes, docs/RW.md section 4)
    max_events: int = 32
    provenance: Optional[str] = None     # None: provenance of the query rows (never mixed)
    min_gap_s: float = 0.0
    mix: float = 1.0                     # initial bootstrap mix
    mixer_step: float = 0.25             # mix change per promotion decision (spec 7.6 "gradually ... promote")
    mixer_min_independent: int = 4       # held-out independent groups per promotion decision (Student-t bound)
    mixer_tolerance: float = 0.0
    mixer_rel_margin: float = 0.05       # non-inferiority margin, in units of the held-out verified utility RMS
    promotion_rule: str = "validity"     # "validity": prospective agreement of each reward with the decisions' later
                                         # verified progress, anytime-valid (reward.validity; RW); "value": the
                                         # held-out importance-weighted value of the two updated policies (LRN)
    validity_alpha: float = 0.05         # error level of the validity evidence's confidence sequences
    validity_same_version: bool = True   # pair only decisions rewarded by the same R_psi version (no psi-shift confound)
    validity_placebos: int = 20          # never-trained control rewards R_psi must beat (each in both signs; D-RW1):
                                         # an R_psi that moved without learning passes w.p. <= 1 / (2 n + 1)
    estimator: str = "auto"              # outer-gradient estimator: "query" (the decisions after each update event,
                                         # exact in the step), "pooled_first_order" (RW: the verified policy
                                         # gradient at the event's snapshot from every matured decision outside its
                                         # support, through the exact differentiable inner update) or "auto" (RW:
                                         # pooled for the newest event; the query estimator when that has no evidence)
    pool_size: int = 64                  # most recent matured decisions the pooled estimator uses
    reward_hidden: int = 256
    reward_life: int = 64
    reward_bound: float = 1.0
    policy_hidden: int = 192
    target_kl: float = 0.05              # trust region of the live policy step (0: fixed inner_lr; INT2-7)
    max_inner_lr: float = 2.0            # largest live step the trust region may choose
    replay_matured: int = 16             # earlier decisions with final verified outcomes added to a support batch
    # ACCEL-META (computation-preserving; the CAM Live default since 2026-12-03 after bitwise GPU parity on a run-10
    # copy - docs/ACCELERATION.md section 10.5; False restores the earlier computation; MetaLearner._episode_memo /
    # _query_meta_update):
    replay_memo: bool = True             # the no-graph replay deciding "the logged policy is the recomputed one" is
                                         # remembered per update event while every input of it is unchanged
    theta_memo: bool = True              # theta_K (values) of the differentiable unroll is remembered the same way;
                                         # the outer estimate's support checks then run on it first and an episode
                                         # they refuse is refused without building the unroll's graph
    theta_memo_cpu: bool = True          # ... remembered theta_K kept in host memory (bitwise copies)
    zero_advantage_first: bool = True    # when every candidate query row's advantage U - b is exactly 0 the gradient of
                                         # an episode without an inner-data score term is identically 0: it is not
                                         # differentiated (support checks, objective and J_hat's running mean as usual)
    lazy_query_encode: bool = True       # the query rows are encoded only once the independent-outcome count admits a
                                         # meta-update (a refused call encodes nothing; an admitted one the same rows,
                                         # in the same order, under the same model)

    @classmethod
    def from_cfg(cls, cfg: Any, **over: Any) -> "MetaConfig":
        o = cfg.optim
        kw: Dict[str, Any] = dict(inner_lr=o.inner_lr, inner_steps=o.inner_steps, lr_reward=o.lr_reward,
                                  clip_reward=o.clip_reward, clip_policy=o.clip_heads, clip_trunk=o.clip_experiential,
                                  min_independent=o.meta_min_independent_outcomes)
        names = {f.name for f in dataclasses.fields(cls)}
        kw.update({k: v for k, v in cfg.section("reward").get("meta", {}).items() if k in names})
        kw.update(over)
        return cls(**kw)


@dataclass
class UpdateEvent:
    """One real policy update: what is needed to recompute it as a function of psi."""
    event_id: int
    ts: float
    exp_ids: List[str]                   # support batch
    inner_lr: float
    steps: int
    mix: float                           # bootstrap mix in force
    reward_version: str
    lifetime: int
    theta0: Params                       # adaptable subset before the update
    ib: Optional[InnerBatch] = None      # cached support latents and reward inputs (rebuilt when missing)
    query_ids: List[str] = field(default_factory=list)      # decisions taken after this update, in order
    external: bool = False               # the update itself was applied by another optimizer
    theta0_hash: str = ""                # params_hash of theta0 / of the live subset after the update
    theta1_hash: str = ""                # ("" for external updates and events restored from a checkpoint)


@dataclass
class _Episode:
    event_index: int
    events: List[UpdateEvent]
    support_window: str
    query_window: str
    ibq: InnerBatch                      # policy-side latents of the ready query rows
    exp_ids: List[str]
    utility: List[float]
    has_u: List[bool]
    group: List[str]
    held: List[bool]
    outcome_groups: Set[str]
    discarded: List[str]
    indep: List[str] = field(default_factory=list)          # independent-outcome group of each row
    prefix_base: List[float] = field(default_factory=list)  # running mean utility when the decision was registered
    ready_recs: List[ExperienceRecord] = field(default_factory=list)   # ACCEL-META lazy_query_encode: ibq not built yet


def _ib_state(ib: Optional[InnerBatch]) -> Optional[Dict[str, Any]]:
    """Plain, CPU, checkpointable copy of an update event's support batch (every field, bit-exact)."""
    if ib is None:
        return None
    out: Dict[str, Any] = {}
    for f in dataclasses.fields(ib):
        v = getattr(ib, f.name)
        if isinstance(v, Tensor):
            out[f.name] = v.detach().cpu().clone()
        elif f.name == "h0":
            out[f.name] = [h.detach().cpu().clone() for h in v]
        elif f.name in ("norm_state", "boot_components"):
            out[f.name] = {k: t.detach().cpu().clone() for k, t in v.items()}
        else:
            out[f.name] = copy.deepcopy(v)
    return out


def _ib_from_state(d: Optional[Dict[str, Any]], dev: Any) -> Optional[InnerBatch]:
    if not d:
        return None
    names = {f.name for f in dataclasses.fields(InnerBatch)}
    return InnerBatch(**{k: v for k, v in d.items() if k in names}).to(device=dev)


def _default_measurement_utility(rec: ExperienceRecord, q: OutcomeQuery, o: OutcomeObservation) -> Optional[float]:
    """Goal-relevant verifier measurements count with their measured value; others are not utility."""
    return float(o.value) if (q.goal_relevant and o.value is not None) else None


def _reinit_reward(m: IntrinsicReward, seed: int) -> None:
    """Draw ``m``'s parameters afresh from R_psi's initialisation distribution (seeded, CPU)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        for sub in m.modules():
            if sub is not m and hasattr(sub, "reset_parameters"):
                sub.reset_parameters()
        std = float(getattr(m, "out_init_std", 0.02))
        nn.init.normal_(m.out.weight, std=std)
        nn.init.zeros_(m.out.bias)
        nn.init.normal_(m.null_goal, std=0.02)


class PlaceboRewards:
    """Never-trained control rewards for the validity evidence (G3-core D-RW1). Index 0 is R_psi's own initialisation
    psi_0 (copied when the meta-learner is built); 1.. are fresh, seeded draws from the same initialisation
    distribution. Each sees exactly R_psi's inputs, with R_psi's input statistics (they do not depend on psi), and
    carries its own lifetime context. They never receive a gradient and never enter any update."""

    def __init__(self, reward: IntrinsicReward, n: int, seed: int = 0):
        self.n, self.seed = int(n), int(seed)
        self.seeds = [self.seed * 1_000_003 + 7919 * (j + 1) for j in range(self.n)]
        dev = next(reward.parameters()).device
        self.mods: List[IntrinsicReward] = []
        for j in range(self.n):
            m = copy.deepcopy(reward).cpu()
            if j > 0:
                _reinit_reward(m, self.seeds[j])
                m.lifetime.new_lifetime()
            for p in m.parameters():
                p.requires_grad_(False)
            self.mods.append(m.to(dev))

    @torch.no_grad()
    def values(self, reward: IntrinsicReward, b: Tensor, e_a: Tensor, b_next: Tensor, e_g: Optional[Tensor],
               signals: Tensor, mask: Optional[Tensor]) -> List[float]:
        out = []
        for m in self.mods:
            for src, dst in zip(reward._norms(), m._norms()):
                dst.mean.copy_(src.mean)
                dst.var.copy_(src.var)
                dst.count.copy_(src.count)
            r, _, _ = m.reward_sequence(b, e_a, b_next, e_g, signals, mask, advance=True)
            out.append(float(r[0]))
        return out

    def new_lifetime(self) -> None:
        for m in self.mods:
            m.lifetime.new_lifetime()

    def state_dict(self) -> Dict[str, Any]:
        return {"n": self.n, "seed": self.seed, "seeds": list(self.seeds),
                "psi0": {k: v.detach().cpu().clone() for k, v in self.mods[0].named_parameters()},
                "life": [[m.lifetime.state.detach().cpu().clone(), int(m.lifetime.steps)] for m in self.mods]}

    def load_state_dict(self, d: Mapping[str, Any], reward: IntrinsicReward) -> None:
        if int(d["n"]) != self.n:
            raise ValueError(f"{d['n']} placebos in the checkpoint, {self.n} configured")
        self.seed, self.seeds = int(d["seed"]), [int(x) for x in d["seeds"]]
        dev = next(reward.parameters()).device
        mods = []
        for j in range(self.n):
            m = copy.deepcopy(reward).cpu()
            if j == 0:
                with torch.no_grad():
                    for k, p in m.named_parameters():
                        p.copy_(d["psi0"][k])
            else:
                _reinit_reward(m, self.seeds[j])
            st, steps = d["life"][j]
            with torch.no_grad():
                m.lifetime.state.copy_(st)
                m.lifetime.steps.fill_(int(steps))
            for p in m.parameters():
                p.requires_grad_(False)
            mods.append(m.to(dev))
        self.mods = mods


class MetaLearner:
    def __init__(self, model: Any, store: ExperienceStore, cfg: Any, *, policy: Optional[nn.Module] = None,
                 reward: Optional[IntrinsicReward] = None,
                 check_signature: Optional[Callable[[VerifiedOutcome], bool]] = None,
                 check_measurement: Optional[Callable[[OutcomeObservation], bool]] = None,
                 ledger: Optional[OutcomeLedger] = None, ledger_path: Optional[str] = None,
                 clock: Optional[Clock] = None, assembler: Optional[SignalAssembler] = None,
                 bootstrap: Optional[BootstrapReward] = None, mixer: Optional[RewardMixer] = None,
                 inner_cfg: Optional[InnerConfig] = None, meta_cfg: Optional[MetaConfig] = None,
                 measurement_utility: Optional[Callable[[ExperienceRecord, OutcomeQuery, OutcomeObservation],
                                                        Optional[float]]] = None,
                 policy_head: str = "predict_policy", reward_head: str = "reward",
                 evaluator_head: str = "predict_evaluator"):
        self.model, self.store, self.cfg, self.clock = model, store, cfg, clock
        mc = self.mc = meta_cfg or MetaConfig.from_cfg(cfg)
        if policy is None:
            try:
                policy = model.head(policy_head)
            except KeyError:
                from ..predict.policy import CandidatePolicy, PolicyConfig
                policy = model.register_head(policy_head, CandidatePolicy(PolicyConfig(
                    d_model=model.d_model, hidden=mc.policy_hidden)), GROUP_HEADS)
        if reward is None:
            try:
                reward = model.head(reward_head)
            except KeyError:
                reward = model.register_head(reward_head, IntrinsicReward(
                    model.d_model, d_hidden=mc.reward_hidden, d_life=mc.reward_life, bound=mc.reward_bound),
                    GROUP_REWARD)
        self.policy, self.reward = policy, reward
        from ..predict.policy import selection_calibration
        self.selection = selection_calibration(policy)          # learned action value of the selection rule
        self._sel_pending: List[str] = []
        self._reg_at: Dict[str, int] = {}                          # exp_id -> registration count when registered
        self._n_registered = 0
        if assembler is None:
            try:                                             # B's evaluator, when it is registered and context-free
                ev = model.head(evaluator_head)
                assembler = SignalAssembler(evaluator=ev if getattr(getattr(ev, "cfg", None), "d_ctx", 1) == 0 else None)
            except KeyError:
                assembler = SignalAssembler()
        self.mixer = mixer or RewardMixer(mix=mc.mix, step=mc.mixer_step, min_independent=mc.mixer_min_independent,
                                          tolerance=mc.mixer_tolerance, rel_margin=mc.mixer_rel_margin)
        if mc.promotion_rule not in ("validity", "value"):
            raise ValueError(f"unknown promotion_rule {mc.promotion_rule!r}")
        self.heldout = float(mc.heldout_fraction if mc.heldout_fraction is not None
                             else (0.25 if mc.promotion_rule == "value" else 0.0))
        # RW: prospective evidence on R_psi vs the bootstrap (collected under both rules; decides the mix under
        # "validity"); fed at reward time and when a decision's verified progress becomes final
        self.validity = ProspectiveValidity(step=self._grid_step(), alpha=mc.validity_alpha,
                                            same_version=mc.validity_same_version, n_placebo=mc.validity_placebos)
        self.placebos = PlaceboRewards(reward, mc.validity_placebos, seed=int(getattr(cfg, "seed", 0) or 0)) \
            if mc.validity_placebos > 0 else None
        self._val_reg: Dict[str, int] = {}                         # exp_id -> registration count when noted
        self.restored_fresh: List[str] = []                        # state absent from a loaded checkpoint
        self._life = 0
        self._life_of: Dict[str, int] = {}
        self._life_states: Dict[str, Tensor] = {}
        self._by_objective: Dict[str, List[str]] = {}
        self._objective_seen: Dict[str, Tuple[int, float]] = {}       # objective -> (rows credited, last value)
        self.inner = PolicyImprovementLoss(model, policy, reward, mixer=self.mixer, bootstrap=bootstrap,
                                           assembler=assembler, cfg=inner_cfg or InnerConfig.from_cfg(cfg),
                                           lifetime_of=lambda i: self._life_of.get(i, 0),
                                           life_states=self._life_states)
        self.subset = self.inner.subset
        self.engine = MetaGradient(self.inner.inner_loss, self.inner.logp, inner_lr=mc.inner_lr, K=mc.inner_steps,
                                   mode=mc.mode, weight_clip=mc.weight_clip, min_ess=mc.min_ess,
                                   min_ess_fraction=mc.min_ess_fraction, min_propensity=mc.min_propensity,
                                   min_independent=1,
                                   grad_transform=GroupClip({POLICY_PREFIX: mc.clip_policy, TRUNK_PREFIX: mc.clip_trunk}))
        self.optimizer = torch.optim.Adam(reward.meta_parameters(), lr=mc.lr_reward)
        assert_reward_optimizer_exclusive(self.optimizer, reward)
        if any(id(p) in {id(q) for q in reward.parameters()} for p in self.subset.live().values()):
            raise IntegrityError("the adaptable subset overlaps the reward parameters")
        self.ledger = ledger or OutcomeLedger(check_signature or (lambda v: False), check_measurement,
                                              path=ledger_path)
        self.measurement_utility = measurement_utility or _default_measurement_utility
        # RF (directive 2026-12-03 section 7; off: None): the provisional value of a matured decision whose verified
        # progress is not final yet - the learned consequence value, given only while it has authority from
        # prospective evidence against verified outcomes (feedback.hub.FeedbackHub.credit_fn). The pooled outer
        # estimator then also learns psi from such decisions (labelled ``provisional`` in the record); a decision
        # with signed utility always uses that
        self.provisional_utility: Optional[Callable[[ExperienceRecord], Optional[float]]] = None
        self.events: List[UpdateEvent] = []
        self._n_events = 0
        self._used: Set[str] = set()
        self._tried: Set[str] = set()
        self._promo: List[float] = []
        self._promo_scale: List[float] = []
        self._u_ema: Optional[float] = None
        self._base_at: Dict[str, float] = {}                         # exp_id -> prefix baseline at registration
        self.records: List[MetaUpdateRecord] = []
        self._pooled_done: Set[int] = set()                         # update events the pooled estimator stepped
        self._goal_metric: Dict[str, str] = {}                       # objective -> its level (success) metric
        self.stats: Dict[str, float] = {"evicted_query_rows": 0.0, "discarded_rows": 0.0, "policy_updates": 0.0,
                                        "meta_applied": 0.0, "meta_skipped": 0.0}
        # ACCEL-META: event chain (ids) -> (validity signature, remembered values); never checkpointed
        self._ep_memo: Dict[Tuple[int, ...], Tuple[Any, Dict[str, Any]]] = {}
        self.accel_stats: Dict[str, int] = {"replay_memo_hit": 0, "theta_memo_hit": 0, "precheck_refused": 0,
                                            "zero_advantage_skipped": 0, "unrolls": 0, "replays": 0}

    # ------------------------------------------------------------------------------------------- bookkeeping
    def _grid_step(self) -> float:
        """Mix grid of the validity evidence: the mixer's step (a fixed mix, step 0, still collects the evidence on
        the two ends, bootstrap vs learned, but never moves)."""
        return float(self.mixer.step) if 0.0 < float(self.mixer.step) <= 1.0 else 1.0

    def _now(self, fallback: float = 0.0) -> float:
        return float(self.clock.now()) if self.clock is not None else float(fallback)

    def check_learner_optimizers(self, optimizers: Sequence[torch.optim.Optimizer]) -> None:
        """Call once at start-up with every optimizer of the continual learner: none may hold a reward parameter."""
        assert_optimizers_disjoint(optimizers, self.reward)

    def new_lifetime(self) -> None:
        """A new independent lifetime starts: reset the lifetime context of R_psi (the only reset there is).
        For diagnostics and experiments whose lifetimes are separate agents' lives; the integrated agent's life
        spans all its objectives (:meth:`new_objective`)."""
        self._life += 1
        self.reward.lifetime.new_lifetime()
        if self.placebos is not None:
            self.placebos.new_lifetime()

    def new_objective(self) -> None:
        """A new objective starts within the same lifetime (KF-E05; architecture section 4: ``life_ctx`` is a
        recurrent summary of the lifetime that is *not* reset at objective boundaries). The objective is a new
        segment of the meta-learner's bookkeeping (returns, the return-to-go chain and the discount do not run across
        it; ``UpdateEvent.lifetime`` / ``_life_of`` name the segment), but R_psi's lifetime context carries on: the
        first step of the new objective sees the summary of everything before it."""
        self._life += 1

    def observe(self, records: Sequence[ExperienceRecord]) -> List[ExperienceRecord]:
        """Register executed decisions once, in order. Returns the ones that were new."""
        new = []
        for rec in records:
            if rec.exp_id in self._life_of:
                continue
            self._life_of[rec.exp_id] = self._life
            self._base_at[rec.exp_id] = self._u_ema if self._u_ema is not None else 0.0
            self._by_objective.setdefault(rec.objective_id, []).append(rec.exp_id)
            if self.events:
                self.events[-1].query_ids.append(rec.exp_id)
            self._sel_pending.append(rec.exp_id)
            self._reg_at[rec.exp_id] = self._n_registered
            self._n_registered += 1
            new.append(rec)
        if len(self._sel_pending) > 4096:
            for i in self._sel_pending[:len(self._sel_pending) - 4096]:
                self._reg_at.pop(i, None)
            del self._sel_pending[:len(self._sel_pending) - 4096]
        return new

    # ------------------------------------------------------------------------------------------- selection evidence
    @staticmethod
    def verified_progress(rec: ExperienceRecord) -> Optional[float]:
        """``reward.inner.verified_progress``: the final, signed verified progress attributed to one decision."""
        return verified_progress(rec)

    def refresh_selection(self) -> int:
        """Feed the selection rule's calibration (``predict.policy.SelectionCalibration``) with every registered
        decision whose verified progress has become final since the last call. Returns how many were added."""
        if not self._sel_pending:
            return 0
        many = getattr(self.store, "get_many", None)
        recs = many(self._sel_pending) if many is not None else [self.store.get(i) for i in self._sel_pending]
        by_id = {r.exp_id: r for r in recs if r is not None}
        n, keep = 0, []
        for i in self._sel_pending:
            rec = by_id.get(i)
            if rec is None:
                continue
            y = self.verified_progress(rec)
            if y is None:
                # a decision whose goal-relevant answers are all final but that carries no annotation 64 decisions
                # later never will (no goal-relevant question, or no signed reading): stop asking
                if self._resolved(rec) and self._n_registered - self._reg_at.get(i, self._n_registered) > 64:
                    self._reg_at.pop(i, None)
                    continue
                keep.append(i)
                continue
            self._reg_at.pop(i, None)
            n += int(self.selection.observe_decision(i, rec.decision, y))
        self._sel_pending = keep
        return n

    def refresh_validity(self) -> Optional[ValidityDecision]:
        """RW: resolve the noted decisions whose verified progress became final (``reward.validity``), and — under
        ``promotion_rule="validity"`` — move the bootstrap mix by the decision the evidence supports. Returns that
        decision when at least one new pair was scored, else None. A decision whose goal-relevant answers are all
        final but that carries no verified annotation 64 registrations later is dropped from its group."""
        pend = self.validity.pending()
        if not pend:
            return None
        many = getattr(self.store, "get_many", None)
        recs = many(pend) if many is not None else [self.store.get(i) for i in pend]
        by_id = {r.exp_id: r for r in recs if r is not None}
        scored = 0
        for i in pend:
            rec = by_id.get(i)
            if rec is None:
                continue
            y = verified_progress(rec)
            if y is not None:
                scored += self.validity.resolve(i, y)
                self._val_reg.pop(i, None)
            elif self._resolved(rec) and self._n_registered - self._val_reg.get(i, self._n_registered) > 64:
                scored += self.validity.drop(i)
                self._val_reg.pop(i, None)
        if not scored:
            return None
        dec = self.validity.decide(self.mixer.mix)
        if self.mc.promotion_rule == "validity":
            self.mixer.apply(dec)
        return dec

    def internal_rewards(self, records: Sequence[ExperienceRecord], *, write: bool = True) -> Dict[str, Any]:
        """Step 13 of the loop: reward every new decision once (learned and bootstrap parts logged separately)."""
        new = self.observe(records)
        self.refresh_selection()
        mixed = self.inner.reward_step(self.store, new, write=write, placebos=self.placebos)
        for rec, m in zip(new, mixed):               # RW: both rewards as given before any outcome existed
            if verified_progress(rec) is not None:   # its verified progress was known when it was rewarded:
                continue                             # not a prospective test of either reward
            self.validity.note(rec.exp_id, segment=self._life_of.get(rec.exp_id, self._life),
                               group=independence_key(rec), r_bootstrap=float(m.bootstrap[0]),
                               r_learned=float(m.learned[0]), ts=float(rec.decision.ts),
                               version=f"psi-step-{self.mixer.meta_updates_applied}",   # psi, not its input statistics
                               r_placebo=m.placebo)
            self._val_reg[rec.exp_id] = self._n_registered
        self.refresh_validity()
        tot = [float(m.total[0]) for m in mixed]
        return {"n": len(new), "mix": self.mixer.mix, "label": self.mixer.label,
                "validity_pairs": self.validity.n_pairs,
                "reward_version": self.reward.version, "rewards": tot,
                "bootstrap": [float(m.bootstrap[0]) for m in mixed], "learned": [float(m.learned[0]) for m in mixed]}

    # ------------------------------------------------------------------------------------------- inner update
    def _push_event(self, theta0: Params, ib: InnerBatch, recs: Sequence[ExperienceRecord], lr: float, steps: int,
                    external: bool) -> UpdateEvent:
        ts = max((r.decision.ts + max(r.duration_s, 0.0) for r in recs), default=0.0)
        ev = UpdateEvent(event_id=self._n_events, ts=self._now(ts), exp_ids=[r.exp_id for r in recs],
                         inner_lr=float(lr), steps=int(steps), mix=float(self.mixer.mix),
                         reward_version=self.reward.version, lifetime=self._life, theta0=theta0, ib=ib,
                         external=external)
        self._n_events += 1
        self.events.append(ev)
        while len(self.events) > self.mc.max_events:
            old = self.events.pop(0)
            lost = [i for i in old.query_ids if i not in self._used]
            self.stats["evicted_query_rows"] += len(lost)
            self._used.update(lost)
        return ev

    def note_policy_update(self, records: Sequence[ExperienceRecord], *, inner_lr: Optional[float] = None,
                           steps: Optional[int] = None) -> Optional[UpdateEvent]:
        """For a learner that applies the policy-improvement loss with its own optimizer: call this *before* its
        step. Snapshots theta and records the support batch; the meta-update then evaluates a shadow SGD update."""
        recs = [r for r in records if self.inner.eligible(r)]
        if not recs:
            return None
        ib = self.inner.build_batch(self.store, recs)
        return self._push_event(self.subset.snapshot(), ib, recs, inner_lr or self.mc.inner_lr,
                                steps or self.mc.inner_steps, external=True)

    def _replay_matured(self, recs: Sequence[ExperienceRecord]) -> List[ExperienceRecord]:
        """Up to ``replay_matured`` earlier registered decisions (newest first) whose verified progress is final and
        that are not in ``recs``: the support batch then carries verified outcomes, which arrive long after the
        decisions that produced them (spec 10.1 replay of delayed outcomes)."""
        n = int(self.mc.replay_matured)
        if n <= 0:
            return []
        have = {r.exp_id for r in recs}
        ids = [i for i in reversed(list(self._life_of)) if i not in have][:max(4 * n, 64)]
        many = getattr(self.store, "get_many", None)
        cand = many(ids) if many is not None else [self.store.get(i) for i in ids]
        by_id = {r.exp_id: r for r in cand if r is not None}
        out = []
        for i in ids:
            r = by_id.get(i)
            if r is not None and self.inner.eligible(r) and verified_progress(r) is not None:
                out.append(r)
                if len(out) >= n:
                    break
        return out

    def _kl(self, theta0: Params, theta: Params, ib: InnerBatch) -> Tuple[Tensor, Tensor, Tensor]:
        with torch.no_grad():
            out0, out1 = self.subset.forward(theta0, ib), self.subset.forward(theta, ib)
            kl = (out0.probs * (out0.log_probs - out1.log_probs).masked_fill(~ib.a_mask, 0.0)).sum(-1)
        return kl, out0.probs, out1.probs

    def policy_update(self, records: Sequence[ExperienceRecord], *, steps: Optional[int] = None,
                      inner_lr: Optional[float] = None, trigger: str = "policy_improvement"
                      ) -> Optional[LearningUpdateRecord]:
        """The real inner update of the live policy: K functional SGD steps of L_inner on ``records`` (plus up to
        ``replay_matured`` earlier decisions with final verified outcomes).

        Step size: with ``target_kl > 0`` (and no explicit ``inner_lr``) the step is scaled so that the mean KL
        between the policy before and after the update on the support batch is about ``target_kl`` (a trust region
        in policy space, step in [inner_lr, max_inner_lr]; KL grows ~ step^2 for small steps). The step chosen is
        recorded in the update event, so the meta-gradient differentiates exactly the SGD update that was applied
        (the step is a constant of that function, like any other hyper-parameter)."""
        recs = [r for r in records if self.inner.eligible(r)]
        if not recs:
            return None
        recs = recs + self._replay_matured(recs)
        K, lr = int(steps or self.mc.inner_steps), float(inner_lr or self.mc.inner_lr)
        ib = self.inner.build_batch(self.store, recs)
        theta0 = self.subset.snapshot()
        psi = {k: v.detach() for k, v in self.reward.psi().items()}
        h_reward = params_hash(self.reward)
        tried: List[Tuple[float, float]] = []
        # ACCEL-META returns_memo: R_psi and the returns are computed once for the K steps of every step-size try
        with PsiGuard(self.reward, "policy update"), self.inner.returns_scope():
            trace = self.engine.inner_update(theta0, psi, [ib], lr, K, create_graph=False)
            theta = trace.detached()
            kl, p0, p1 = self._kl(theta0, theta, ib)
            tried.append((lr, float(kl.mean())))
            if inner_lr is None and self.mc.target_kl > 0:
                tgt = float(self.mc.target_kl)
                lo, hi = float(self.mc.inner_lr), max(float(self.mc.max_inner_lr), float(self.mc.inner_lr))
                below, above = None, None                  # largest step under / smallest step over the target
                for _ in range(6):
                    m = float(kl.mean())
                    if not math.isfinite(m) or m <= 0 or tgt / 1.5 <= m <= 1.5 * tgt:
                        break
                    if m < tgt:
                        below = lr if below is None else max(below, lr)
                    else:
                        above = lr if above is None else min(above, lr)
                    new = math.sqrt(below * above) if (below is not None and above is not None) else \
                        min(hi, max(lo, lr * math.sqrt(tgt / m)))
                    if abs(new - lr) <= 0.02 * lr:
                        break
                    lr = new
                    trace = self.engine.inner_update(theta0, psi, [ib], lr, K, create_graph=False)
                    theta = trace.detached()
                    kl, p0, p1 = self._kl(theta0, theta, ib)
                    tried.append((lr, float(kl.mean())))
            with torch.no_grad():
                _, aux = self.inner.functional(theta0, psi, ib, detach_reward=True, return_aux=True)
            self.subset.write(theta)
        ev = self._push_event(theta0, ib, recs, lr, K, external=False)
        ev.theta0_hash, ev.theta1_hash = params_hash(theta0), params_hash(theta)
        self.stats["policy_updates"] += 1
        delta = {"heads": 0.0, "experiential": 0.0}
        for n in theta:
            g = "heads" if n.startswith(POLICY_PREFIX) else "experiential"
            delta[g] += float(((theta[n] - theta0[n]) ** 2).sum())
        delta = {g: math.sqrt(v) for g, v in delta.items()}
        r = aux["reward"]
        return LearningUpdateRecord(
            update_id=new_id("upd"), ts=ev.ts, trigger=trigger, timescale="frequent",
            losses={self.inner.name: trace.inner_losses[0], f"{self.inner.name}_last": trace.inner_losses[-1]},
            param_groups=[g for g, v in delta.items() if v > 0],
            grad_norms={g: v / (lr * K) for g, v in delta.items()}, weight_delta=delta,
            hash_before={"adaptable": ev.theta0_hash, "reward": h_reward},
            hash_after={"adaptable": ev.theta1_hash, "reward": params_hash(self.reward)},
            n_experiences=len(recs), exp_ids=[r_.exp_id for r_ in recs],
            intrinsic_reward_stats={"mean": float(r.mean()), "std": float(r.std()) if r.numel() > 1 else 0.0,
                                    "min": float(r.min()), "max": float(r.max()), "mix": ib.mix,
                                    "bootstrap_mean": float(ib.r_boot.mean()),
                                    "learned_mean": float(aux["learned"].mean())},
            prediction_change={"policy_prob_mean_abs_change": float((p1 - p0).abs().sum(-1).mean()),
                               "policy_prob_max_abs_change": float((p1 - p0).abs().max()),
                               "policy_kl": float(kl.mean())},
            diagnostics={"step_search": [list(t) for t in tried], "target_kl": float(self.mc.target_kl),
                         "n_replayed_matured": len(recs) - len([r for r in records if self.inner.eligible(r)]),
                         "goal_verified_rows": aux["goal_verified"], "goal_predicted_rows": aux["goal_predicted"],
                         "mix": ib.mix},
            notes=f"inner SGD K={K} lr={lr:g}; grad_norms = update norm / (lr*K); reward_version={ev.reward_version}")

    # ------------------------------------------------------------------------------------------- verified utility
    def register_objective(self, task: Any, origin: Optional[str] = None) -> Optional[str]:
        """Record the origin of an objective (``OutcomeLedger.register_objective``): call it with the ``TaskSpec``
        whenever the runtime assigns one (its ``origin`` is used; ``Trust.SELF`` for goal-free goals), or with an
        objective id and an explicit ``origin``. Outcomes of objectives never registered do not supervise.
        RW: the task's success metric is remembered as the objective's *level* metric — verifier readings of it are
        admitted as changes of the level (``integrity.LEVEL_CHANGE``), not as the level itself."""
        if not isinstance(task, str):
            m = (getattr(task, "success", None) or {}).get("metric") if isinstance(getattr(task, "success", None),
                                                                                    dict) else None
            if isinstance(m, str) and m:
                self._goal_metric[str(task.objective_id)] = m
        return self.ledger.register_objective(task, origin)

    def admit_objective(self, verified: VerifiedOutcome, *, exp_ids: Optional[Sequence[str]] = None,
                        utility: Optional[float] = None, group: str = "",
                        objective_origin: str = Trust.OPERATOR, task: Any = None) -> AdmitResult:
        """Admit a signed objective outcome. It is credited to the decisions of that objective registered since its
        previous admitted evaluation (``exp_ids`` may only name decisions registered for that objective), with the
        utility the ledger derives from the signed record: the change of ``integrity.objective_utility`` since the
        previous admitted evaluation, so repeated evaluations never count the same progress twice. ``utility``, if
        given, is the caller's expectation and must agree (else refused: ``utility_mismatch``). ``task``: the
        objective's ``TaskSpec``, registered first (same as :meth:`register_objective`). ``objective_origin`` can
        only exclude (e.g. ``Trust.SELF``); the origin that admits is the recorded one."""
        if task is not None:
            if str(getattr(task, "objective_id", "")) != verified.objective_id:
                raise ValueError("task and verified outcome name different objectives")
            self.register_objective(task)
        ids_all = self._by_objective.get(verified.objective_id, [])
        n_prev, _ = self._objective_seen.get(verified.objective_id, (0, 0.0))
        ids = list(exp_ids) if exp_ids is not None else ids_all[n_prev:]
        known = set(ids_all)
        stray = [i for i in ids if i not in known]
        if stray and objective_origin in SUPERVISING_ORIGINS:
            ok, _ = screen_verified(verified, self.ledger.check_signature)
            if ok:                                   # a genuine outcome credited to foreign decisions: refuse, log
                return self.ledger.refuse("exp_ids_not_decisions_of_objective", self.ledger.objective_key(verified),
                                          kind="objective", objective_id=verified.objective_id,
                                          observed_at=verified.evaluated_at, signature=verified.signature,
                                          content=verified.content_hash(), claimed=utility, exp_ids=stray)
        res = self.ledger.admit_verified(verified, utility=utility, exp_ids=ids, objective_origin=objective_origin,
                                         group=group or f"obj:{verified.objective_id}#{n_prev}")
        if res.accepted:
            self._objective_seen[verified.objective_id] = (len(ids_all), float(verified.value))
        return res

    def admit_measurements(self, records: Sequence[ExperienceRecord]) -> int:
        """Offer the verified measurements of ``records`` to the ledger (each observation once). Without a
        ``check_measurement`` every one is rejected: an unauthenticated ``verified`` flag is not evidence.
        ``measurement_utility`` decides *which* measurements are utility (None: not utility); the number stored is
        the ledger's (``integrity.measurement_utility``), and a hook value that disagrees is refused."""
        n = 0
        for rec in records:
            for q, o in matured_outcomes(rec):
                key = o.dedup_key or f"{o.query_id}|{o.observed_at!r}|{o.value!r}"
                if not o.verified or key in self._tried:
                    continue
                self._tried.add(key)
                u = self.measurement_utility(rec, q, o)
                if u is None:
                    continue
                level = self._goal_metric.get(rec.objective_id) == q.metric
                res = self.ledger.admit_measurement(o, objective_id=rec.objective_id, utility=None if level else u,
                                                    group=independence_key(rec), exp_ids=[rec.exp_id],
                                                    level_key=f"{rec.objective_id}|{q.metric}" if level else "")
                n += int(res.accepted)
        return n

    # ------------------------------------------------------------------------------------------- episodes
    @staticmethod
    def _resolved(rec: ExperienceRecord) -> bool:
        qs = {q.query_id: q for q in list(rec.pending_queries)
              + (list(rec.result.expected_outcomes) if rec.result is not None else [])}
        done = {o.query_id for o in rec.outcomes
                if o.status in (OutcomeStatus.OBSERVED, OutcomeStatus.CENSORED, OutcomeStatus.UNOBSERVABLE)}
        return all((not q.goal_relevant) or qid in done for qid, q in qs.items())

    def _is_held(self, group: str) -> bool:
        f = self.heldout
        return f > 0 and group in held_out_groups([group], fraction=f, salt="promotion")

    def _steps_of(self, evs: Sequence[UpdateEvent]) -> Tuple[List[InnerBatch], List[bool]]:
        steps, flags = [], []
        for m, e in enumerate(evs):
            if e.ib is None:
                recs = [r for r in (self.store.get(i) for i in e.exp_ids) if r is not None]
                e.ib = self.inner.build_batch(self.store, recs)
            ib = e.ib.with_mix(e.mix if self.mc.meta_mix is None else self.mc.meta_mix)
            sampled_after_prev = m > 0 and set(e.exp_ids) <= set(evs[m - 1].query_ids)
            for k in range(e.steps):
                steps.append(ib)
                flags.append(sampled_after_prev and k == 0)
        return steps, flags

    def _episode(self, ei: int) -> Optional[_Episode]:
        ev = self.events[ei]
        q_ids = [i for i in ev.query_ids if i not in self._used]
        if not q_ids:
            return None
        q_recs = [r for r in (self.store.get(i) for i in q_ids) if r is not None]
        if not q_recs:
            return None
        self.admit_measurements(q_recs)
        first = max(0, ei - max(1, self.mc.unroll_events) + 1)
        evs = self.events[first:ei + 1]
        if any(abs(e.inner_lr - ev.inner_lr) > 0 for e in evs):
            evs = [ev]
        sup = [r for r in (self.store.get(i) for e in evs for i in e.exp_ids) if r is not None]
        builder = WindowBuilder(min_independent_outcomes=0, min_gap_s=self.mc.min_gap_s,
                                provenance=self.mc.provenance or q_recs[0].provenance, require_propensities=True,
                                outcome_filter=lambda rec, o: self.ledger.has_observation(o))
        pair = builder.cut(sup + q_recs, boundary_ts=min(r.decision.ts for r in q_recs))
        q_set, by_id = set(q_ids), {r.exp_id: r for r in q_recs}
        rows = [(i, g) for i, g in zip(pair.query.exp_ids, pair.query.row_groups) if i in q_set]
        kept = {i for i, _ in rows}
        discarded = [i for i in q_ids if i not in kept and i in by_id]
        rtg = self.mc.utility == "return_to_go"
        ready: List[Tuple[ExperienceRecord, str]] = []
        for i, g in rows:
            if not self._resolved(by_id[i]):
                if rtg:
                    break
                continue
            ready.append((by_id[i], g))
        if not ready:
            return _Episode(ei, evs, pair.support.window_id, pair.query.window_id, None, [], [], [], [], [], set(),
                            discarded) if discarded else None
        obj = [[e for e in self.ledger.by_exp(r.exp_id) if e.kind == "objective"] for r, _ in ready]
        mea = [[e for e in self.ledger.by_exp(r.exp_id) if e.kind == "measurement"] for r, _ in ready]
        indep = [o[0].group if o else g for (_, g), o in zip(ready, obj)]
        held = [self._is_held(g) for g in indep]
        ts = [r.decision.ts for r, _ in ready]
        life = [self._life_of.get(r.exp_id, 0) for r, _ in ready]
        beta = self.inner.cfg.beta
        n = len(ready)
        U, has_u = [], []
        for a in range(n):
            js = [j for j in range(a, n) if held[j] == held[a] and life[j] == life[a]] if rtg else [a]
            val = sum(math.exp(-beta * max(0.0, ts[j] - ts[a])) * sum(e.utility for e in mea[j]) for j in js)
            U.append(sum(e.utility for e in obj[a]) + val)
            has_u.append(bool(obj[a]) or any(bool(mea[j]) for j in js))
        # baseline group: every row whose utility can contain this row's outcome is in it (return-to-go chain)
        group = [f"rtg:life={life[a]}:held={int(held[a])}" for a in range(n)] if rtg else list(indep)
        lazy = bool(getattr(self, "_collect_lazy", False)) and self._lazy_encode()
        ibq = None if lazy else self._query_batch([r for r, _ in ready])
        return _Episode(ei, evs, pair.support.window_id, pair.query.window_id, ibq, [r.exp_id for r, _ in ready],
                        U, has_u, group, held, {indep[a] for a in range(n) if obj[a] or mea[a]}, discarded,
                        indep=indep, prefix_base=[self._base_at.get(r.exp_id, 0.0) for r, _ in ready],
                        ready_recs=[r for r, _ in ready] if lazy else [])

    def _query_batch(self, recs: Sequence[ExperienceRecord]) -> InnerBatch:
        """Policy-side latents of ready query rows under the current model, rows in the given order."""
        ibq = self.inner.build_batch(self.store, list(recs), policy_only=True)
        pos = {i: k for k, i in enumerate(ibq.exp_ids)}
        return ibq.select([pos[r.exp_id] for r in recs])

    def _lazy_encode(self) -> bool:
        """ACCEL-META ``lazy_query_encode``: encode the query rows only once a meta-update will use them (after the
        independent-outcome count, which does not need them), all episodes in the same order as the eager path and with
        nothing in between that changes the model. Never when an encoder forward draws random numbers (dropout in
        training mode), whose order of draws the eager path fixes."""
        if not self.mc.lazy_query_encode:
            return False
        mods = self.model.modules() if isinstance(self.model, nn.Module) else []
        return not any(isinstance(m, nn.modules.dropout._DropoutNd) and m.p > 0 and m.training for m in mods)

    def _encode_queries(self, eps: Sequence[_Episode]) -> None:
        for e in eps:
            if e.ibq is None and e.ready_recs:
                e.ibq = self._query_batch(e.ready_recs)
                e.ready_recs = []

    @contextlib.contextmanager
    def _lazy_scope(self) -> Iterator[None]:
        """ACCEL-META ``lazy_query_encode``: inside, ``_collect`` may leave the query rows unencoded - only the
        meta-update path enters it (it encodes them itself, ``_encode_queries``, once a meta-update is admitted, or
        only counts outcome groups); every other caller of ``_collect`` gets fully encoded episodes."""
        prev = getattr(self, "_collect_lazy", False)
        self._collect_lazy = True
        try:
            yield
        finally:
            self._collect_lazy = prev

    def _collect(self) -> Tuple[List[_Episode], Set[str], Set[str]]:
        eps = [e for e in (self._episode(i) for i in range(len(self.events))) if e is not None]
        groups = set().union(*[e.outcome_groups for e in eps]) if eps else set()
        held = {g for g in groups if self._is_held(g)}
        return eps, groups - held, held

    def ready(self) -> Tuple[bool, str]:
        """Is there enough independent verified query evidence for a meta-update right now?"""
        if not self.events:
            return False, "no_policy_update_recorded"
        with self._lazy_scope():                     # outcome groups only: nothing is encoded for the count
            _, used, _ = self._collect()
        if len(used) < self.mc.min_independent:
            return False, f"insufficient_independent_outcomes:{len(used)}<{self.mc.min_independent}"
        return True, ""

    # ------------------------------------------------------------------------------------------- outer update
    def _skip(self, reason: str, now: float, eps: Sequence[_Episode], n_groups: int,
              diag: Optional[Dict[str, float]] = None, **fields: Any) -> MetaUpdateRecord:
        v = self.reward.version
        rec = MetaUpdateRecord(meta_id=new_id("meta"), ts=now, reward_version_before=v, reward_version_after=v,
                               n_support=sum(len(e.events[-1].exp_ids) for e in eps if e.events),
                               n_query=sum(sum(e.has_u) for e in eps), n_independent_outcomes=n_groups,
                               inner_steps=self.mc.inner_steps, inner_lr=self.mc.inner_lr,
                               bootstrap_mix=self.mixer.mix, applied=False, skipped_reason=reason,
                               query_window=f"@{self.ledger.head}", diagnostics=dict(diag or {}), **fields)
        self.records.append(rec)
        self.stats["meta_skipped"] += 1
        return rec

    def _discard(self, eps: Sequence[_Episode]) -> None:
        for e in eps:
            if e.discarded:
                self._used.update(e.discarded)
                self.stats["discarded_rows"] += len(e.discarded)

    def meta_update(self, now: Optional[float] = None) -> MetaUpdateRecord:
        """One outer step of psi if the verified query evidence allows it; otherwise a skipped record."""
        now = self._now() if now is None else float(now)
        self.refresh_selection()
        self.refresh_validity()
        ok, bad = self.ledger.verify_chain()
        if not ok:
            raise IntegrityError(f"the outcome ledger fails its hash chain at entry {bad}")
        if not self.events:
            return self._skip("no_policy_update_recorded", now, [], 0)
        if self.mc.estimator not in ("query", "pooled_first_order", "auto"):
            raise ValueError(f"unknown estimator {self.mc.estimator!r}")
        if self.mc.estimator != "query":
            rec = self._pooled_meta_update(now)
            if rec.applied or self.mc.estimator == "pooled_first_order":
                return rec
            self.records.pop()                          # auto: the query estimator answers instead (one record)
            self.stats["meta_skipped"] -= 1
            pooled_reason = rec.skipped_reason
        else:
            pooled_reason = ""
        out = self._query_meta_update(now)
        if pooled_reason:
            out.diagnostics["auto_pooled_skipped"] = 1.0
            if not out.applied:
                out.skipped_reason = f"{out.skipped_reason} | pooled: {pooled_reason}"
        return out

    def _query_meta_update(self, now: float) -> MetaUpdateRecord:
        """The query-window estimator (one outer step from the decisions taken after each update event)."""
        with self._lazy_scope():
            eps, used_groups, held_groups = self._collect()
        self._discard(eps)
        eps = [e for e in eps if e.ibq is not None or e.ready_recs]
        if len(used_groups) < self.mc.min_independent:
            return self._skip(f"insufficient_independent_outcomes:{len(used_groups)}<{self.mc.min_independent}",
                              now, eps, len(used_groups), {"n_heldout_groups": float(len(held_groups))})
        self._encode_queries(eps)                    # ACCEL-META lazy_query_encode (no-op on the eager path)
        v_before, h_before = self.reward.version, params_hash(self.reward)
        psi = self.reward.psi()
        dev = next(iter(psi.values())).device
        # rows that carry a verified utility and are not reserved for promotion evidence
        rows: List[Tuple[int, int]] = [(k, a) for k, e in enumerate(eps) for a in range(len(e.exp_ids))
                                       if e.has_u[a] and not e.held[a]]
        N = len(rows)
        tot = sum(eps[k].utility[a] for k, a in rows)
        base_of = self.outer_baselines(eps, rows)
        grads = {n: torch.zeros_like(p) for n, p in psi.items()}
        n_sup, n_used, ess, max_w, clipped, obj = 0, 0, float("inf"), 1.0, 0.0, 0.0
        estimators: Set[str] = set()
        unsupported: Dict[str, int] = {}
        used_ids: List[str] = []
        K_used, lr_used, d_policy = 0, self.mc.inner_lr, []
        adv: List[float] = []                                  # U - b of every supported outer row
        u_rows: List[float] = []
        traces: Dict[int, Tuple[List[InnerBatch], Params]] = {}
        memo_on = self.mc.replay_memo or self.mc.theta_memo
        if memo_on:
            self._prune_episode_memo()
        # ACCEL-META zero_advantage_first: every candidate row's advantage (in the float32 values the estimate uses) is
        # exactly 0, so every supported episode without a score term has an identically zero gradient
        zero_all = bool(self.mc.zero_advantage_first and rows) and self._all_advantages_zero(eps, rows, base_of, dev)
        with self.reward.meta_window():
            for k, e in enumerate(eps):
                idx = [a for a in range(len(e.exp_ids)) if e.has_u[a] and not e.held[a]]
                used_ids.extend(e.exp_ids[a] for a in range(len(e.exp_ids)) if e.has_u[a])
                steps, flags = self._steps_of(e.events)
                theta0 = {n: v.to(dev) for n, v in e.events[0].theta0.items()}
                traces[k] = (steps, theta0)
                if not idx:
                    continue
                lr = e.events[-1].inner_lr
                memo = self._episode_memo(e.events, lr, len(steps), dev) if memo_on else None
                trace = None
                thK_memo = memo.get("theta_K") if (memo is not None and self.mc.theta_memo) else None
                if thK_memo is None:
                    with self.inner.returns_scope():
                        trace = self.engine.inner_update(theta0, psi, steps, lr, len(steps), create_graph=True,
                                                         on_policy=flags, mode=self.mc.mode)
                    self.accel_stats["unrolls"] += 1
                    thK = trace.detached()
                    if memo is not None and self.mc.theta_memo:
                        memo["theta_K"] = {n_: v_.to("cpu" if self.mc.theta_memo_cpu else v_.device, copy=True)
                                           for n_, v_ in thK.items()}
                else:
                    self.accel_stats["theta_memo_hit"] += 1
                    thK = {n_: v_.to(dev) for n_, v_ in thK_memo.items()}
                ibq = e.ibq.select(idx)
                with torch.no_grad():
                    lpK = self.inner.logp(thK, ibq)
                    lp0 = self.inner.logp(theta0, ibq)
                blp = ibq.behaviour_logp
                current = False
                if all(not ev.external and ev.theta1_hash for ev in e.events):   # replay the live update exactly
                    if memo is not None and self.mc.replay_memo and "current" in memo:
                        current = bool(memo["current"])
                        self.accel_stats["replay_memo_hit"] += 1
                    else:
                        with self.inner.returns_scope():
                            replay = self.engine.inner_update(theta0, {n_: v_.detach() for n_, v_ in psi.items()},
                                                              steps, lr, len(steps), create_graph=False).detached()
                        self.accel_stats["replays"] += 1
                        current = self.logged_policy_is_current(e.events, replay)
                        if memo is not None and self.mc.replay_memo:
                            memo["current"] = current
                match = current and bool(torch.isfinite(blp).all()) and \
                    float((lpK.exp().to(torch.float64) - blp.exp()).abs().max()) <= self.mc.on_policy_tol
                U = torch.tensor([e.utility[a] for a in idx], dtype=torch.float32, device=dev)
                base = torch.tensor([base_of[(k, a)] for a in idx], dtype=torch.float32, device=dev)
                ind = e.indep or e.group
                gkeys = sorted({ind[a] for a in idx})
                gi = torch.tensor([gkeys.index(ind[a]) for a in idx], dtype=torch.long, device=dev)
                q = QueryData(batch=ibq, utility=U, baseline=base, behaviour_logp=blp.to(torch.float32),
                              weights=torch.full((len(idx),), 1.0 / N, device=dev), groups=gi,
                              verified=torch.ones(len(idx), dtype=torch.bool, device=dev))
                est_name = "on_policy" if match else "importance"
                # zero gradient without differentiating: no score term, and every value the zero cotangent meets first
                # (theta_K, log pi_theta_K of the query rows) finite. The reference backpropagates exact zeros through
                # the unroll and obtains exactly 0 unless some saved value inside the graph is non-finite (0 * inf):
                # then it reports non_finite_meta_gradient (and consumes the rows) where this reports zero_advantage.
                skip_grad = zero_all and not any(f and j >= 1 for j, f in enumerate(flags)) \
                    and bool(torch.isfinite(lpK).all()) and all(bool(torch.isfinite(v_).all()) for v_ in thK.values())
                if trace is not None and not skip_grad:
                    res = self.engine.meta_gradient(trace, q, est_name)
                else:
                    # the outer estimate's checks on theta_K's values: a refused episode needs no graph (and with
                    # skip_grad a supported one neither); MetaGradient.outer_only = meta_gradient's bookkeeping
                    res = self.engine.outer_only(thK, psi, q, est_name, K=len(steps), inner_lr=lr, mode=self.mc.mode,
                                                 note_objective=skip_grad)
                    if not res.supported:
                        self.accel_stats["precheck_refused"] += int(trace is None)
                    elif skip_grad:
                        self.accel_stats["zero_advantage_skipped"] += 1
                    else:                                    # supported, gradient needed: the unroll after all
                        with self.inner.returns_scope():
                            trace = self.engine.inner_update(theta0, psi, steps, lr, len(steps), create_graph=True,
                                                             on_policy=flags, mode=self.mc.mode)
                        self.accel_stats["unrolls"] += 1
                        res = self.engine.meta_gradient(trace, q, est_name)
                if not res.supported:
                    unsupported[res.reason.split(":")[0]] = unsupported.get(res.reason.split(":")[0], 0) + 1
                    continue
                for n_, g_ in res.grads.items():
                    grads[n_] += g_
                adv.extend((U.to(torch.float64) - base.to(torch.float64)).tolist())
                u_rows.extend(U.tolist())
                estimators.add(res.estimator)
                n_sup += len(steps[0].exp_ids)
                n_used += len(idx)
                ess, max_w = min(ess, res.ess), max(max_w, res.max_weight)
                clipped += res.clipped_fraction * len(idx)
                obj += res.objective
                K_used, lr_used = max(K_used, len(steps)), lr               # (= trace.K)
                d_policy.append(float((lpK.exp() - lp0.exp()).abs().mean()))
        if n_used == 0:
            self._used.update(used_ids)
            why = max(unsupported, key=unsupported.get) if unsupported else "no_query_rows_with_verified_utility"
            return self._skip(f"no_supported_episode:{why}", now, eps, len(used_groups),
                              {f"unsupported.{r}": float(c) for r, c in unsupported.items()})
        norm = math.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
        est = ESTIMATOR_ON_POLICY if estimators == {ESTIMATOR_ON_POLICY} else \
            (ESTIMATOR_IMPORTANCE if estimators == {ESTIMATOR_IMPORTANCE} else "mixed_on_policy_and_importance")
        max_adv = max(abs(a) for a in adv)
        u_scale = max(1.0, max(abs(u) for u in u_rows))
        why_diag = {"meta_grad_norm": norm if math.isfinite(norm) else -1.0, "n_query_rows": float(n_used),
                    "utility_min": min(u_rows), "utility_max": max(u_rows),
                    "n_distinct_utilities": float(len({round(u, 12) for u in u_rows})),
                    "max_abs_advantage": max_adv, "n_heldout_groups": float(len(held_groups)),
                    **{f"unsupported.{r}": float(c) for r, c in unsupported.items()}}
        refuse = ""
        if not math.isfinite(norm):
            refuse = "non_finite_meta_gradient"
        elif max_adv <= 1e-9 * u_scale:
            refuse = (f"zero_advantage: all {n_used} query utilities equal their baselines "
                      f"({len({round(u, 12) for u in u_rows})} distinct utility value(s), "
                      f"utility in [{min(u_rows):.4g}, {max(u_rows):.4g}])")
        elif norm <= self.mc.min_meta_grad_norm:
            refuse = f"zero_meta_gradient:{norm:.3e}<={self.mc.min_meta_grad_norm:g}"
        if refuse:
            # zero advantage: the rows stay available and wait for contrast from later verified outcomes; a zero or
            # non-finite gradient with contrast (psi cannot influence these updates) consumes them
            if not refuse.startswith("zero_advantage"):
                self._used.update(used_ids)
            return self._skip(refuse, now, eps, len(used_groups), why_diag, meta_grad_norm=why_diag["meta_grad_norm"],
                              estimator=est, outer_objective=obj)
        self._used.update(used_ids)
        result = MetaGradResult(True, "", est, grads=grads, grad_norm=norm, objective=obj, n=n_used,
                                n_groups=len(used_groups), ess=ess, max_weight=max_w,
                                clipped_fraction=clipped / n_used, K=K_used, inner_lr=lr_used, mode=self.mc.mode)
        opt_state = copy.deepcopy(self.optimizer.state_dict())
        info = MetaGradient.apply(self.optimizer, self.reward, result, clip=self.mc.clip_reward)
        if not info.get("applied", 0.0) or params_hash(self.reward) == h_before:
            self.optimizer.load_state_dict(opt_state)            # nothing moved: no optimizer state either
            for p in self.reward.parameters():
                p.grad = None
            return self._skip("psi_unchanged_by_the_step" if info.get("applied", 0.0)
                              else f"not_applied:{info.get('reason', '')}", now, eps, len(used_groups),
                              {**why_diag, "clip_scale": float(info.get("clip_scale", 0.0))},
                              meta_grad_norm=norm, estimator=est, outer_objective=obj)
        self.mixer.note_meta_update()
        mean_u = tot / max(N, 1)
        self._u_ema = mean_u if self._u_ema is None else 0.9 * self._u_ema + 0.1 * mean_u
        promo = self._promotion(eps, traces, dev) if self.mc.promotion_rule == "value" else \
            {"promotion_rule_validity_pairs": float(self.validity.n_pairs)}
        self.stats["meta_applied"] += 1
        tensors_nonzero = sum(1 for g in grads.values() if bool((g != 0).any()))
        diag = {"ess": ess if math.isfinite(ess) else 0.0, "clipped_fraction": clipped / n_used,
                "clip_scale": info["clip_scale"], "n_episodes": float(len(eps)),
                "n_heldout_groups": float(len(held_groups)), "utility_mean": mean_u,
                "policy_prob_change_on_query": sum(d_policy) / len(d_policy),
                "psi_tensors_with_gradient": float(tensors_nonzero), "psi_tensors": float(len(grads)),
                "psi_changed": float(params_hash(self.reward) != h_before), "ledger_entries": float(len(self.ledger)),
                "ledger_rejected": float(len(self.ledger.rejected)), **promo,
                **{f"unsupported.{r}": float(c) for r, c in unsupported.items()}}
        wid = lambda ids: ids[0] if len(ids) == 1 else "w_" + hashlib.sha256("|".join(ids).encode()).hexdigest()[:16]
        rec = MetaUpdateRecord(
            meta_id=new_id("meta"), ts=now, reward_version_before=v_before, reward_version_after=self.reward.version,
            support_window=wid([e.support_window for e in eps]),
            query_window=f"{wid([e.query_window for e in eps])}@{self.ledger.head}",
            n_support=n_sup, n_query=n_used, n_independent_outcomes=len(used_groups), inner_steps=K_used,
            inner_lr=lr_used, outer_objective=obj, meta_grad_norm=norm, estimator=est, max_importance_weight=max_w,
            bootstrap_mix=self.mixer.mix, applied=True, skipped_reason="", diagnostics=diag)
        self.records.append(rec)
        return rec

    # ------------------------------------------------------------------------------------------- ACCEL-META
    @staticmethod
    def _all_advantages_zero(eps: Sequence[_Episode], rows: Sequence[Tuple[int, int]],
                             base_of: Mapping[Tuple[int, int], float], dev: Any) -> bool:
        """Is U - b exactly 0 for every row the query estimate may use, in the float32 values it is computed from? Then
        so it is for whichever subset of rows is supported: the refusal is ``zero_advantage`` and the gradient of every
        episode without a score term is identically zero."""
        U = torch.tensor([eps[k].utility[a] for k, a in rows], dtype=torch.float32, device=dev)
        B = torch.tensor([base_of[r] for r in rows], dtype=torch.float32, device=dev)
        d = U.to(torch.float64) - B.to(torch.float64)
        return bool(torch.isfinite(d).all()) and float(d.abs().max()) == 0.0

    def _episode_signature(self, evs: Sequence[UpdateEvent], lr: float, K: int, dev: Any) -> Tuple[Any, ...]:
        """Everything theta_K of an episode's unroll (and of its no-graph replay) is a function of: psi and R_psi's
        input statistics (``reward.version``), each event's snapshot, cached support batch (tensor identities and
        version counters), mix and step count, the step, K and unroll mode, the inner loss's configuration, the
        policy's and trunk's buffers and train/eval mode, the per-group clip, device and the CPU thread count."""
        mix = [float(e.mix if self.mc.meta_mix is None else self.mc.meta_mix) for e in evs]
        bufs = [b for m in (self.subset.policy, self.subset.trunk) if m is not None for _, b in m.named_buffers()]
        clip = getattr(self.engine.grad_transform, "max_norms", None)
        return _signature((self.reward.version, [(e.event_id, e.steps, e.theta1_hash, e.external, e.theta0, e.ib)
                                                  for e in evs],
                           mix, float(lr), int(K), self.mc.mode, params_hash(bufs) if bufs else "",
                           tuple(bool(m.training) for m in (self.subset.policy, self.subset.trunk) if m is not None),
                           dataclasses.astuple(self.inner.cfg), bool(self.inner.lcl_policy),
                           tuple(sorted(clip.items())) if isinstance(clip, dict) else repr(self.engine.grad_transform),
                           str(dev), torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()))

    def _episode_memo(self, evs: Sequence[UpdateEvent], lr: float, K: int, dev: Any) -> Dict[str, Any]:
        """ACCEL-META ``replay_memo`` / ``theta_memo``: the remembered values of one episode (event chain), valid
        while :meth:`_episode_signature` is unchanged — in practice until psi moves (an applied meta-update, a
        rollback) — and recomputed afresh otherwise. Values only (no graph); the same computation on the same inputs
        in the same process gives bitwise the same values, so reusing them changes nothing."""
        chain = tuple(e.event_id for e in evs)
        sig = self._episode_signature(evs, lr, K, dev)
        hit = self._ep_memo.get(chain)
        if hit is not None and _sig_equal(hit[0], sig):
            return hit[1]
        entry: Dict[str, Any] = {}
        self._ep_memo[chain] = (sig, entry)
        return entry

    def _prune_episode_memo(self) -> None:
        live = {e.event_id for e in self.events}
        for chain in [c for c in self._ep_memo if not set(c) <= live]:
            del self._ep_memo[chain]

    # ------------------------------------------------------------------------------------------- pooled estimator
    def _pool(self, ev: UpdateEvent) -> Tuple[List[ExperienceRecord], List[float], List[str], Dict[str, int]]:
        """Matured decisions that evaluate the policy of update event ``ev`` (RW): registered decisions of the same
        objective segment whose goal-relevant answers are all final and that carry ledger-admitted (signed) utility,
        outside the event's support batch and outside every independent-outcome group of the support (no outcome is
        in both the inner update and the outer estimate). The ``pool_size`` most recent ones, oldest first.
        Utilities as in :meth:`_episode` (``utility="return_to_go"``: discounted measured outcomes of the later pool
        decisions of the segment, plus objective outcomes credited to the decision)."""
        stats = {"candidates": 0, "support_or_its_group": 0, "unresolved": 0, "no_signed_utility": 0,
                 "provisional": 0}
        prov: Dict[str, float] = {}
        sup = set(ev.exp_ids)
        sup_recs = [r for r in (self.store.get(i) for i in ev.exp_ids) if r is not None]
        sup_groups = {independence_key(r) for r in sup_recs}
        ids = [i for i, life in self._life_of.items() if life == ev.lifetime]
        ids = ids[-max(4 * int(self.mc.pool_size), 256):]
        many = getattr(self.store, "get_many", None)
        recs = [r for r in (many(ids) if many is not None else [self.store.get(i) for i in ids]) if r is not None]
        recs.sort(key=lambda r: (r.decision.ts, r.seq, r.exp_id))
        cand = []
        for r in recs:
            stats["candidates"] += 1
            if r.exp_id in sup or independence_key(r) in sup_groups or not self.inner.eligible(r):
                stats["support_or_its_group"] += 1
                continue
            if not r.decision.probabilities:
                stats["unresolved"] += 1
                continue
            if not self._resolved(r):
                pv = self.provisional_utility(r) if self.provisional_utility is not None else None
                if pv is None or not math.isfinite(float(pv)):
                    stats["unresolved"] += 1
                    continue
                prov[r.exp_id] = float(pv)
            cand.append(r)
        self.admit_measurements(cand)
        obj = [[e for e in self.ledger.by_exp(r.exp_id) if e.kind == "objective"] for r in cand]
        mea = [[e for e in self.ledger.by_exp(r.exp_id) if e.kind == "measurement"] for r in cand]
        rtg = self.mc.utility == "return_to_go"
        beta = self.inner.cfg.beta
        U, keep = [], []
        for a, r in enumerate(cand):
            if r.exp_id in prov:                       # RF: authorised provisional value of an unverified decision
                U.append(prov[r.exp_id])
                keep.append(a)
                stats["provisional"] += 1
                continue
            js = range(a, len(cand)) if rtg else [a]
            has = bool(obj[a]) or any(bool(mea[j]) for j in js)
            if not has:
                stats["no_signed_utility"] += 1
                continue
            val = sum(math.exp(-beta * max(0.0, cand[j].decision.ts - r.decision.ts)) * sum(e.utility for e in mea[j])
                      for j in js)
            U.append(sum(e.utility for e in obj[a]) + val)
            keep.append(a)
        m = max(0, int(self.mc.pool_size))
        keep, U = (keep[-m:], U[-m:]) if m else ([], [])
        rows = [cand[a] for a in keep]
        groups = [obj[a][0].group if obj[a] else independence_key(cand[a]) for a in keep]
        return rows, U, groups, stats

    def _pooled_meta_update(self, now: float) -> MetaUpdateRecord:
        """RW, ``estimator="pooled_first_order"``: one outer step of psi from the newest live update event.

            J(psi) ~= J(theta_0) + < grad_theta J(theta_0), theta_K(psi) - theta_0 >
            grad_psi J ~= (d theta_K / d psi)^T g,   g = grad_theta sum_j w_j log pi_theta_0(a_j) (U_j - b_j)

        theta_K(psi) is the exact differentiable inner update of the event (its snapshot, support batch, step and K,
        at ``meta_mix``); g is the importance-weighted (self-normalised, clipped, logged propensities) policy
        gradient of verified utility at the snapshot, from the matured decisions of :meth:`_pool` with leave-group-out
        baselines. The only approximation is linearising J at theta_0 instead of evaluating it at theta_K (the live
        step is a trust region of KL ~ ``target_kl``). It uses every matured decision instead of only the few taken
        between this update and the next, so it does not wait for the next lifetime or objective. Each event is
        stepped once."""
        ev = next((e for e in reversed(self.events) if not e.external), None)
        if ev is None or ev.event_id in self._pooled_done:      # only the newest live update; each once
            return self._skip("no_new_policy_update_event", now, [], 0)
        rows, U, groups, pst = self._pool(ev)
        n_groups = len(set(groups))
        diag = {f"pool.{k}": float(v) for k, v in pst.items()}
        diag["pool.rows"] = float(len(rows))
        if n_groups < self.mc.min_independent:
            return self._skip(f"insufficient_independent_outcomes:{n_groups}<{self.mc.min_independent}", now, [],
                              n_groups, diag)
        if ev.ib is None:
            recs = [r for r in (self.store.get(i) for i in ev.exp_ids) if r is not None]
            ev.ib = self.inner.build_batch(self.store, recs)
        psi = self.reward.psi()
        dev = next(iter(psi.values())).device
        theta0 = {n: v.to(dev) for n, v in ev.theta0.items()}
        ibq = self.inner.build_batch(self.store, rows, policy_only=True)
        order = [ibq.exp_ids.index(r.exp_id) for r in rows]
        ibq = ibq.select(order)
        blp = ibq.behaviour_logp.to(torch.float64)
        if not bool(torch.isfinite(blp).all()) or bool((blp < math.log(self.mc.min_propensity)).any()):
            return self._skip("no_supported_episode:invalid_or_tiny_propensities", now, [], n_groups, diag)
        th = {n: v.detach().clone().requires_grad_(True) for n, v in theta0.items()}
        lp = self.inner.logp(th, ibq)
        rho = torch.exp(lp.detach().to(torch.float64) - blp)
        ess = float(rho.sum() ** 2 / (rho ** 2).sum().clamp_min(1e-300))
        n = len(rows)
        if not ess >= max(self.mc.min_ess, self.mc.min_ess_fraction * n):
            return self._skip(f"no_supported_episode:effective_sample_size_too_small:{ess:.2f}", now, [], n_groups,
                              {**diag, "ess": ess})
        iw = rho.clamp(max=self.mc.weight_clip)
        w = (iw / iw.sum()).to(lp.dtype)
        Ut = torch.tensor(U, dtype=torch.float64)
        g_sum: Dict[str, float] = {}
        g_cnt: Dict[str, int] = {}
        for g_, u_ in zip(groups, U):
            g_sum[g_] = g_sum.get(g_, 0.0) + u_
            g_cnt[g_] = g_cnt.get(g_, 0) + 1
        tot = float(Ut.sum())
        base = torch.tensor([(tot - g_sum[g_]) / (n - g_cnt[g_]) if n > g_cnt[g_] else (self._u_ema or 0.0)
                             for g_ in groups], dtype=torch.float64)
        adv = (Ut - base)
        max_adv = float(adv.abs().max())
        u_scale = max(1.0, float(Ut.abs().max()))
        diag.update({"ess": ess, "n_query_rows": float(n), "utility_min": float(Ut.min()),
                     "utility_max": float(Ut.max()), "max_abs_advantage": max_adv,
                     "clipped_fraction": float((rho > self.mc.weight_clip).double().mean())})
        if max_adv <= 1e-9 * u_scale:
            return self._skip(f"zero_advantage: all {n} pooled utilities equal their baselines", now, [], n_groups,
                              diag, estimator="pooled_first_order_importance")
        pg = (w * lp * adv.to(lp.dtype)).sum()
        names = list(th)
        g_theta = torch.autograd.grad(pg, [th[k] for k in names], allow_unused=True)
        gvec = {k: (g.detach() if g is not None else torch.zeros_like(th[k])) for k, g in zip(names, g_theta)}
        v_before, h_before = self.reward.version, params_hash(self.reward)
        with self.reward.meta_window():
            steps, _ = self._steps_of([ev])
            with self.inner.returns_scope():
                trace = self.engine.inner_update(theta0, psi, steps, ev.inner_lr, len(steps), create_graph=True,
                                                 mode="unroll")
            thK = trace.theta_K
            surrogate = sum((gvec[k].to(thK[k].dtype) * thK[k]).sum() for k in names)
            pnames = list(psi)
            gr = torch.autograd.grad(surrogate, [psi[k] for k in pnames], allow_unused=True)
        grads = {k: (g.detach() if g is not None else torch.zeros_like(psi[k])) for k, g in zip(pnames, gr)}
        norm = math.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
        self._pooled_done.add(ev.event_id)
        obj = float((w.detach().to(torch.float64) * Ut).sum())
        diag.update({"meta_grad_norm": norm if math.isfinite(norm) else -1.0,
                     "policy_gradient_norm": math.sqrt(sum(float((g ** 2).sum()) for g in gvec.values())),
                     "event_id": float(ev.event_id)})
        if not math.isfinite(norm) or norm <= self.mc.min_meta_grad_norm:
            return self._skip("non_finite_meta_gradient" if not math.isfinite(norm) else
                              f"zero_meta_gradient:{norm:.3e}<={self.mc.min_meta_grad_norm:g}", now, [], n_groups,
                              diag, meta_grad_norm=diag["meta_grad_norm"], estimator="pooled_first_order_importance",
                              outer_objective=obj)
        # d surrogate / d psi = d J / d psi to first order; MetaGradient.apply ascends J along it
        result = MetaGradResult(True, "", "pooled_first_order_importance", grads=grads, grad_norm=norm, objective=obj,
                                n=n, n_groups=n_groups, ess=ess, max_weight=float(rho.max()),
                                clipped_fraction=diag["clipped_fraction"], K=trace.K, inner_lr=ev.inner_lr,
                                mode="unroll")
        opt_state = copy.deepcopy(self.optimizer.state_dict())
        info = MetaGradient.apply(self.optimizer, self.reward, result, clip=self.mc.clip_reward)
        if not info.get("applied", 0.0) or params_hash(self.reward) == h_before:
            self.optimizer.load_state_dict(opt_state)
            for p_ in self.reward.parameters():
                p_.grad = None
            return self._skip("psi_unchanged_by_the_step" if info.get("applied", 0.0)
                              else f"not_applied:{info.get('reason', '')}", now, [], n_groups,
                              {**diag, "clip_scale": float(info.get("clip_scale", 0.0))}, meta_grad_norm=norm,
                              estimator="pooled_first_order_importance", outer_objective=obj)
        self.mixer.note_meta_update()
        mean_u = float(Ut.mean())
        self._u_ema = mean_u if self._u_ema is None else 0.9 * self._u_ema + 0.1 * mean_u
        self.stats["meta_applied"] += 1
        diag.update({"clip_scale": info["clip_scale"], "utility_mean": mean_u,
                     "psi_tensors_with_gradient": float(sum(1 for g in grads.values() if bool((g != 0).any()))),
                     "psi_tensors": float(len(grads)), "psi_changed": float(params_hash(self.reward) != h_before),
                     "ledger_entries": float(len(self.ledger)), "ledger_rejected": float(len(self.ledger.rejected)),
                     "promotion_rule_validity_pairs": float(self.validity.n_pairs)})
        rec = MetaUpdateRecord(
            meta_id=new_id("meta"), ts=now, reward_version_before=v_before, reward_version_after=self.reward.version,
            support_window=f"event:{ev.event_id}", query_window=f"pool:{len(rows)}@{self.ledger.head}",
            n_support=len(ev.exp_ids), n_query=n, n_independent_outcomes=n_groups, inner_steps=trace.K,
            inner_lr=ev.inner_lr, outer_objective=obj, meta_grad_norm=norm, estimator="pooled_first_order_importance",
            max_importance_weight=float(rho.max()), bootstrap_mix=self.mixer.mix, applied=True, skipped_reason="",
            diagnostics=diag)
        self.records.append(rec)
        return rec

    @staticmethod
    def outer_baselines(eps: Sequence[_Episode], rows: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], float]:
        """Baseline b of each outer row (k, a): the mean utility of the rows in ``rows`` outside the row's baseline
        group (``_Episode.group``: the independent-outcome group, or with return-to-go the whole chain), else the
        row's prefix baseline (running mean verified utility when its decision was registered). Neither depends
        on the row's own action or outcome, so E[grad log pi(a) * b] = 0 and the estimator stays unbiased."""
        tot = sum(eps[k].utility[a] for k, a in rows)
        g_sum: Dict[str, float] = {}
        g_cnt: Dict[str, int] = {}
        for k, a in rows:
            g = eps[k].group[a]
            g_sum[g] = g_sum.get(g, 0.0) + eps[k].utility[a]
            g_cnt[g] = g_cnt.get(g, 0) + 1
        out: Dict[Tuple[int, int], float] = {}
        for k, a in rows:
            g = eps[k].group[a]
            rest = len(rows) - g_cnt[g]
            pb = eps[k].prefix_base[a] if eps[k].prefix_base else 0.0
            out[(k, a)] = (tot - g_sum[g]) / rest if rest > 0 else pb
        return out

    @staticmethod
    def logged_policy_is_current(events: Sequence[UpdateEvent], theta_K: Optional[Params] = None) -> bool:
        """Were the query decisions after ``events[-1]`` sampled from exactly the policy the meta-update recomputes?
        Only if every event was applied here by :meth:`policy_update` (not by an external optimizer) and
        ``theta_K`` — the same functional SGD replayed without a graph from the event's snapshot with the current
        psi, input statistics and the mix of the differentiated update — is bit-identical to the live parameters
        that update left (``theta1_hash``). That fails whenever psi, the reward's input statistics or the bootstrap
        mix differ from those the live update used (e.g. the shadow update of the cold start), or the subset was
        changed between chained events: the logged policy is then a different one and the estimator is importance
        weighting. (The differentiable unroll itself is not compared: building the graph changes float rounding.)"""
        if not events or any(e.external or not e.theta1_hash for e in events):
            return False
        return theta_K is not None and params_hash(theta_K) == events[-1].theta1_hash

    def _promotion(self, eps: Sequence[_Episode], traces: Dict[int, Tuple[List[InnerBatch], Params]],
                   dev: torch.device) -> Dict[str, float]:
        """Held-out evidence for the bootstrap mix: per held-out group, the clipped importance-weighted verified
        utility of the policy updated with the learned reward (new psi) minus that of the policy updated with the
        bootstrap reward, both from the same snapshot on the same support data."""
        psi = {k: v.detach() for k, v in self.reward.psi().items()}
        lp_l, lp_b, blp, U, grp = [], [], [], [], []
        for k, e in enumerate(eps):
            idx = [a for a in range(len(e.exp_ids)) if e.has_u[a] and e.held[a]]
            if not idx or k not in traces:
                continue
            steps, theta0 = traces[k]
            lr = e.events[-1].inner_lr
            ibq = e.ibq.select(idx)
            if not bool(torch.isfinite(ibq.behaviour_logp).all()):
                continue
            with self.reward.meta_window(), self.inner.returns_scope():
                th_l = self.engine.inner_update(theta0, psi, [s.with_mix(0.0) for s in steps], lr, len(steps),
                                                create_graph=False).detached()
                th_b = self.engine.inner_update(theta0, psi, [s.with_mix(1.0) for s in steps], lr, len(steps),
                                                create_graph=False).detached()
            with torch.no_grad():
                lp_l.append(self.inner.logp(th_l, ibq).to(torch.float64).cpu())
                lp_b.append(self.inner.logp(th_b, ibq).to(torch.float64).cpu())
            blp.append(ibq.behaviour_logp.cpu())
            U.append(torch.tensor([e.utility[a] for a in idx], dtype=torch.float64))
            grp.extend((e.indep or e.group)[a] for a in idx)
        out = {"promotion": 0.0, "promotion_buffer": float(len(self._promo))}
        if not grp:
            return out
        keys = sorted(set(grp))
        gi = torch.tensor([keys.index(g) for g in grp], dtype=torch.long)
        self._promo.extend(paired_policy_value_diffs(torch.cat(lp_l), torch.cat(lp_b), torch.cat(blp), torch.cat(U),
                                                     gi, weight_clip=self.mc.weight_clip))
        u_all = torch.cat(U)
        self._promo_scale.extend(float(x) for x in u_all)
        if len(self._promo) >= max(2, self.mixer.min_independent):
            scale = math.sqrt(sum(x * x for x in self._promo_scale) / max(len(self._promo_scale), 1))
            dec = self.mixer.update(self._promo, scale=scale)
            self._promo, self._promo_scale = [], []
            out.update({"promotion": {"lower": 1.0, "raise": -1.0}.get(dec.action, 0.0),
                        "promotion_mean_diff": dec.mean_diff, "promotion_lower_bound": dec.lower_bound,
                        "promotion_upper_bound": dec.upper_bound, "promotion_margin": dec.margin,
                        "promotion_n": float(dec.n_independent), "mix_after_promotion": dec.mix_after})
        out["promotion_buffer"] = float(len(self._promo))
        return out

    # ------------------------------------------------------------------------------------------- persistence
    def state_dict(self) -> Dict[str, Any]:
        return {"mixer": self.mixer.state_dict(), "life": self._life, "life_of": dict(self._life_of),
                "life_states": {k: v.detach().cpu() for k, v in self._life_states.items()},
                "by_objective": {k: list(v) for k, v in self._by_objective.items()},
                "objective_seen": {k: list(v) for k, v in self._objective_seen.items()},
                "used": sorted(self._used), "tried": sorted(self._tried), "promo": list(self._promo),
                "promo_scale": list(self._promo_scale),
                "base_at": dict(self._base_at), "objective_origins": self.ledger.origins(),
                "u_ema": self._u_ema, "n_events": self._n_events, "optimizer": self.optimizer.state_dict(),
                "ledger_head": self.ledger.head, "stats": dict(self.stats),
                "gate": self.inner.bootstrap.gate.state_dict(),
                "selection": self.selection.state_dict(), "selection_pending": list(self._sel_pending),
                "validity": self.validity.state_dict(), "validity_registered": dict(self._val_reg),
                "pooled_done": sorted(self._pooled_done), "goal_metric": dict(self._goal_metric),
                "placebos": self.placebos.state_dict() if self.placebos is not None else None,
                "selection_registered": [self._n_registered, dict(self._reg_at)],
                "records": [r.to_dict() for r in self.records[-256:]],
                "events": [{"event_id": e.event_id, "ts": e.ts, "exp_ids": list(e.exp_ids), "inner_lr": e.inner_lr,
                            "steps": e.steps, "mix": e.mix, "reward_version": e.reward_version,
                            "lifetime": e.lifetime, "query_ids": list(e.query_ids), "external": e.external,
                            "theta0_hash": e.theta0_hash, "theta1_hash": e.theta1_hash,
                            "theta0": {n: v.detach().cpu() for n, v in e.theta0.items()},
                            "ib": _ib_state(e.ib) if self._event_needed(k) else None}
                           for k, e in enumerate(self.events)]}

    def _event_needed(self, k: int) -> bool:
        """Will update event ``k`` still be differentiated? It is while it has query rows not yet used, or while a
        later event within ``unroll_events`` may chain it. Its cached support batch is then checkpointed (INT2-8:
        a batch rebuilt from the store after a restore differs from the one the live update used)."""
        if self.events[k].ib is None:
            return False
        last = len(self.events) - 1
        for j in range(k, min(last, k + max(1, self.mc.unroll_events) - 1) + 1):
            if j == last or any(i not in self._used for i in self.events[j].query_ids):
                return True
        return False

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        """Restore the bookkeeping. The support batches of the events that will still be differentiated are restored
        bit-exactly from the checkpoint (INT2-8); others (older checkpoints) are rebuilt from the store on first use.
        The ledger is reloaded from its own file and must still contain the head recorded here."""
        head = sd.get("ledger_head", OutcomeLedger.GENESIS)
        if head != OutcomeLedger.GENESIS and head not in {e.hash for e in self.ledger.entries()}:
            raise IntegrityError("the outcome ledger does not contain the head recorded in the checkpoint")
        self.ledger.confirm_head(head)               # a ledger file from before anchors: adopted via this head
        dev = next(self.reward.parameters()).device
        self.mixer.load_state_dict(sd["mixer"])
        self._life = int(sd["life"])
        self._life_of.clear()
        self._life_of.update(sd["life_of"])
        self._life_states.clear()
        self._life_states.update({k: v.to(dev) for k, v in sd["life_states"].items()})
        self._by_objective = {k: list(v) for k, v in sd["by_objective"].items()}
        self._objective_seen = {k: (int(v[0]), float(v[1])) for k, v in sd["objective_seen"].items()}
        self._used, self._tried = set(sd["used"]), set(sd["tried"])
        self._promo, self._u_ema, self._n_events = list(sd["promo"]), sd["u_ema"], int(sd["n_events"])
        self._promo_scale = [float(x) for x in sd.get("promo_scale", [])]
        self._base_at = {k: float(v) for k, v in sd.get("base_at", {}).items()}
        self.ledger.load_origins(sd.get("objective_origins", {}))
        self.optimizer.load_state_dict(sd["optimizer"])
        self.stats.update(sd.get("stats", {}))
        self.inner.bootstrap.gate.load_state_dict(sd["gate"])
        if "selection" in sd:                       # checkpoints from before the selection calibration: empty
            self.selection.load_state_dict(sd["selection"])
            self._sel_pending = list(sd.get("selection_pending", []))
            n_reg, reg_at = sd.get("selection_registered", [0, {}])
            self._n_registered, self._reg_at = int(n_reg), {k: int(v) for k, v in reg_at.items()}
        self.restored_fresh = []
        self._pooled_done = {int(x) for x in sd.get("pooled_done", [])}
        self._goal_metric = {str(k): str(v) for k, v in sd.get("goal_metric", {}).items()}
        if self.placebos is not None:
            try:
                self.placebos.load_state_dict(sd["placebos"], self.reward)
            except (KeyError, TypeError, ValueError) as e:      # older checkpoint: psi_0 := R_psi as loaded
                self.placebos = PlaceboRewards(self.reward, self.mc.validity_placebos,
                                               seed=int(getattr(self.cfg, "seed", 0) or 0))
                self.restored_fresh.append(f"placebos (unlearned controls drawn now, psi_0 = R_psi as loaded: "
                                           f"{type(e).__name__})")
        self.validity = ProspectiveValidity(step=self._grid_step(), alpha=self.mc.validity_alpha,
                                            same_version=self.mc.validity_same_version,
                                            n_placebo=self.mc.validity_placebos)
        if "validity" in sd:                        # RW: checkpoints from before the validity evidence start empty
            try:
                self.validity.load_state_dict(sd["validity"])
                self._val_reg = {k: int(v) for k, v in sd.get("validity_registered", {}).items()}
            except ValueError as e:                 # another mix grid: the evidence does not apply, start afresh
                self.validity = ProspectiveValidity(step=self._grid_step(), alpha=self.mc.validity_alpha,
                                            same_version=self.mc.validity_same_version,
                                            n_placebo=self.mc.validity_placebos)
                self._val_reg = {}
                self.restored_fresh.append(f"validity ({e})")
        else:
            self._val_reg = {}
            self.restored_fresh.append("validity (not in the checkpoint)")
        self.records = [MetaUpdateRecord.from_dict(d) for d in sd.get("records", [])]
        self._ep_memo = {}                          # ACCEL-META: remembered values belong to the events they replace
        self.events = [UpdateEvent(event_id=e["event_id"], ts=e["ts"], exp_ids=list(e["exp_ids"]),
                                   inner_lr=e["inner_lr"], steps=e["steps"], mix=e["mix"],
                                   reward_version=e["reward_version"], lifetime=e["lifetime"],
                                   theta0={n: v.to(dev) for n, v in e["theta0"].items()},
                                   ib=_ib_from_state(e.get("ib"), dev),
                                   query_ids=list(e["query_ids"]), external=e["external"],
                                   theta0_hash=e.get("theta0_hash", ""), theta1_hash=e.get("theta1_hash", ""))
                       for e in sd["events"]]
