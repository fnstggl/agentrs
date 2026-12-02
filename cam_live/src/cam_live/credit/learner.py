"""cam_live.credit.learner — the continual learner: three timescales, event-driven (spec Part 2, 10.2; NA-08, CL-02,
CL-03, CL-08).

:class:`ContinualLearner` owns the optimizers (one per parameter group: ``experiential``, ``heads``,
``semantic_adapters`` — never ``reward``), per-group clipping, learning-rate schedules, replay sampling, the held-out
validation split, loss balancing and the learning records. It contains no loss mathematics: it iterates over the
``learning_api.LossProvider`` objects registered with it.

Timescales
    fast       :meth:`fast_update` — the Bayesian belief update of ``nn.fast.FastBeliefState``; no gradient, no
               persistent parameter changes.
    frequent   experiential + heads. Triggered by *matured informative outcomes*: :meth:`poll` counts the independent
               outcome units waiting in the store's re-training queue (one unit per top-level decision, however many
               correlated rows it produced) and returns an ``UpdatePlan`` only when enough have accumulated. Nothing
               here looks at a wall clock.
    slow       semantic adapters, every ``adapter_every`` applied frequent updates, on batches encoded with a graph
               into the adapters (newest ``grad_last`` context items, under the backbone's gradient checkpointing).
               The held-out guard judges every provider separately (fix of G2L-5): a slow step is kept only if, for
               *each* provider with held-out records, its loss on a fixed validation sample, measured before and
               after the step, did not rise by more than a small absolute tolerance derived from the noise of that
               paired difference (capped by ``slow_guard_abs_tol``), and that provider's summed change over the
               accepted slow steps since the last promoted checkpoint stays below ``slow_guard_max_drift``. The guard
               fails closed (fix of G2L-4): without any held-out evidence the step is deferred (not taken), a loss
               without held-out records of its own does not move the adapters, and a held-out loss that cannot be
               computed after the step rejects it. A rejected step is undone exactly: adapter weights, their AdamW
               moments and step counts, the schedule and the counters.

Design decisions that answer failures of earlier projects
    * Gradients are taken with ``torch.autograd.grad`` with respect to the learner's own parameter lists, one
      provider at a time. The ``reward`` group therefore cannot receive a gradient from a learner step, and each
      provider's share of the experiential gradient norm is *measured*, logged, and capped (``max_share``).
    * Clipping is per parameter group (a single global clip scaled core updates by 1e-4 before).
    * A learning record states which groups actually changed (hashes), by how much (delta norms), and whether
      behaviour on a fixed probe batch changed. An update that changed weights but not behaviour is flagged.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import inspect
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from ..config import CamLiveConfig
from ..contracts import Clock, ExperienceRecord, LearningUpdateRecord, WallClock, new_id
from ..learning_api import (TIMESCALE_FREQUENT, TIMESCALE_SLOW, DecisionBatch, LossProvider, UpdatePlan,
                            encode_decisions)
from ..nn.api import GROUP_ADAPTERS, GROUP_BACKBONE_FROZEN, GROUP_EXPERIENTIAL, GROUP_HEADS, GROUP_REWARD, LatentModelAPI
from .replay import ANY_LOSS

LEARNER_GROUPS = (GROUP_EXPERIENTIAL, GROUP_HEADS, GROUP_ADAPTERS)
TIMESCALE_FAST = "fast"
VAL_PREFIX = "val:"
#: test seam: called with ("frequent" | "slow", phase) inside an update (a subprocess test kills the process there)
FAULT_HOOK: Optional[Callable[[str, str], None]] = None

ProbeFn = Callable[[LatentModelAPI, DecisionBatch, Any], Dict[str, Tensor]]


@dataclass
class LearnerSettings:
    """Learner section of the configuration (``cfg.section("credit")["learner"]``); optimisation defaults come from
    ``cfg.optim``."""
    batch_size: int = 16
    slow_batch_size: int = 4
    grad_last: int = 8                   # newest context items that get an adapter graph in a slow batch
    adapter_every: int = 8
    max_share: float = 0.9               # cap on one provider's share of the experiential gradient norm
    min_independent_outcomes: int = 4    # matured independent outcome units needed to trigger frequent learning
    min_surprise: float = 0.0            # an outcome with a registered prediction counts only above this NLL
    steps_per_trigger: int = 1
    max_steps: int = 8
    fresh_fraction: float = 0.25         # share of a batch reserved for the experience that triggered the update
    val_fraction: float = 0.15
    val_split: str = "objective"         # "objective": whole objectives are held out; "record": single records,
                                         # stratified within each objective (every 1/val_fraction-th record, INT3A-5);
                                         # "segment": every 1/val_fraction-th block of the credit assigner's
                                         # segment_decisions top-level decisions of each objective (CR: blocked
                                         # split, so randomised decisions of a held-out block validate the credit
                                         # estimators inside one long objective); records stored before the learner
                                         # first used "segment" keep the record split (live-run compatibility)
    holdout_experiments: bool = True     # lifetimes with a decision of a registered randomised experiment are always
                                         # held out: they validate the credit estimators (RC-08), so nothing trains on them
    val_batch: int = 32
    probe_size: int = 8
    probe_tol: float = 1e-7
    strata: Optional[Dict[str, float]] = None      # replay strata weights (None = the store's default mix)
    provenance: Optional[str] = None
    warmup_steps: int = 8                # linear warm-up per group (the first Adam step moves every weight by lr:
                                         # measured on the 50m core, one step at 3e-4 moved the belief by 0.78)
    decay_steps: int = 0                 # 0 = constant after warm-up; else cosine decay over this many steps
    min_lr_factor: float = 0.1
    with_next: bool = False              # also encode H_{t+1} (providers that need b_next)
    slow_guard: bool = True
    slow_guard_tol: float = 0.05         # cap on the tolerated increase relative to the pre-step held-out loss (the
                                         # binding tolerance is normally the absolute, noise-measured one below)
    slow_guard_abs_tol: float = 0.01     # largest increase of the mean held-out loss one slow step may cause
    slow_guard_z: float = 2.0            # tolerance = z * standard error of the paired before/after difference
    slow_guard_chunks: int = 8           # the fixed validation sample is split into this many chunks (noise estimate)
    slow_guard_min_rel_tol: float = 1e-4  # smallest tolerance, relative to the provider's held-out loss (G2L-9: never
                                          # the float floor; measured: vetoes at the float floor were rises of 1e-7 to
                                          # 5.4e-5 relative, real degradations 4.4e-4 to 0.2; docs/DX.md round 2)
    slow_guard_max_drift_rel: float = 0.02   # per-provider drift bound relative to its held-out loss (the bound is
                                             # max(slow_guard_max_drift, this * |loss|))
    slow_backoff: float = 0.5            # a rejected slow step halves the next adapter step (lr factor) ...
    slow_backoff_min: float = 1.0 / 16   # ... down to this factor; an accepted one grows it again by slow_recover
    slow_recover: float = 1.5            # (ReduceLROnPlateau-like trust region driven by the held-out verdicts)
    slow_micro_batch: int = 0            # > 0: the slow step's records are encoded and differentiated this many at a
                                         # time and the providers' gradients accumulated with row weights (exact for
                                         # row-mean losses, the same direction for the others; the slow guard still
                                         # validates every step) at a fraction of the activation memory; 0 = one pass
    slow_protect_readers: bool = True    # also keep the update from raising the loss of judged providers that read the
                                         # representation without training the adapters (COCOA's hindsight model)
    slow_balance: bool = True            # conflict-aware combination of the providers' adapter gradients (PCGrad
                                         # projection) and the max_share cap, as for the experiential group
    slow_guard_max_drift: float = 0.02   # bound on the summed held-out change of accepted slow steps since the last
                                         # reference (promoted checkpoint, or the learner's first slow step)
    # EU (guard calibration, docs/EU.md section 10): "legacy" = the tolerance above; "calibrated" = a provider vetoes
    # a slow step only for a degradation that is significant (> slow_guard_z paired SE over its validation chunks)
    # AND material (> slow_guard_material_rel of its held-out loss), or that exceeds slow_guard_max_rel of its loss
    # however noisy; with a single validation chunk (no noise estimate) materiality alone decides. No absolute cap
    # (0.01 nats undercut 2 SE for providers whose loss is ~10). The drift bound is unchanged. Off by default.
    slow_guard_rule: str = "legacy"
    slow_guard_material_rel: float = 1e-3
    slow_guard_max_rel: float = 0.01
    # ACCEL (docs/ACCELERATION.md). The exact switches (slow_reader_dedup, slow_cache_restore, slow_validation_reuse,
    # eligibility_return_memo; with backbone.embed_cache_dedup / embed_grad_only_in_grad_mode) are the CAM Live default
    # since 2026-12-02 (run-10 transition): they change no value a loss, gradient, verdict or eligibility flag is
    # computed from, only remove redundant work; False restores the earlier computation path. The others stay off
    # (not established: section 7). slow_deferred_vjp (experimental, off): the adapter gradient of every embedding with gradient is taken at the representation boundary
    #   (backward through the experiential network only, per loss and micro-batch) and pushed through the backbone in
    #   one VJP per loss over the deduplicated texts of the whole step (nn.backbone.embedding_vjp)
    slow_deferred_vjp: bool = False
    # slow_reader_dedup: the readers' sensitivity in a micro-batched step reads records only (no re-encoding of each
    #   chunk with an adapter graph that nothing uses), and chunks whose sensitivity is the same function (the same
    #   credit units, HindsightProvider.sensitivity_key) are computed once with their summed weight
    slow_reader_dedup: bool = True
    # slow_cache_restore: a reverted step gives back the embedding cache of the restored (bitwise equal) adapters
    #   instead of re-embedding every text with them
    slow_cache_restore: bool = True
    # ACCEL, algorithmic (not exact; experimental, off): a reader whose sensitivity found no matured unit among the step's records (live
    #   run 9, 23:31: COCOA unprotected, then the step's sole veto) is protected on the newest matured units it may be
    #   trained on instead (training data only: the guard's held-out records are never used)
    slow_reader_fallback: bool = False
    # ACCEL (exact): one held-out validation pass encodes a set of records once, whichever providers sampled it
    #   (no-gradient, eval-mode encoding is a deterministic function of the records and the weights)
    slow_validation_reuse: bool = True
    # ACCEL (exact): one eligibility refresh computes each credit unit's trajectory return once per estimator
    #   (``_ReturnCache.pass_memo``); live run 8 decoded the closed lifetime once per record: 1029-1287 s per learn call
    eligibility_return_memo: bool = True
    # ACCEL research switches (off; not established - docs/ACCELERATION.md): optimizer-state consistency through a
    # refused promotion. keep_promoted_optim: the rollback target keeps its optimizer state on disk (~0.6 GB);
    # rollback_keep_unchanged_moments: a group untouched since the promotion keeps its (identical) moments
    keep_promoted_optim: bool = False
    rollback_keep_unchanged_moments: bool = False
    # ACCEL research switch (off): the guard's validation chunks of a provider whose loss is a function of its records'
    # credit units (``loss_unit_of``: COCOA, RUDDER) hold whole units, at most one chunk per distinct unit - two records
    # of one held-out segment were two "independent" chunks with identical losses (paired SE 0, live runs 8-9)
    slow_guard_unit_chunks: bool = False
    # ACCEL-COCOA research switches (off; docs/ACCELERATION.md section 8). slow_guard_paired_draws: each held-out cell
    # is evaluated under a seed of its own (provider and the cell's records), the same before and after the step, and
    # the global RNG is left as it was. COCOA subsamples max_pairs (512) of its pairs with the global generator: once
    # live run 9's objective closed (12-02 20:32) its held-out unit was the whole lifetime with 2014 pairs, and a
    # "paired" before / after comparison would compare two different random subsets (no slow step was judged there)
    slow_guard_paired_draws: bool = False
    # slow_guard_evidence: every provider's verdict also records how independent its held-out evidence is (distinct
    # credit units of a unit-level provider, whether chunks share units, held-out units the provider itself trained on,
    # the t-test over the chunks) and what a veto rests on: "demonstrated_degradation" (a significant rise over >= 2
    # independent chunks), "rise_not_significant" (above a cap, the floor or z SE, not significant by the t-test) or
    # "insufficient_independent_evidence" (one chunk / one unit, or chunks that share credit units). Record only: no
    # tolerance and no verdict changes
    slow_guard_evidence: bool = False
    # ACCEL research switch: the slow adapter update. "adamw" (default, the established optimizer). "gradient_trust"
    # (experimental, not established): the clipped, balanced gradient direction scaled to the norm AdamW's step has from
    # empty state at the current trust scale (lr * sqrt(n), n = coordinates with a gradient), plus AdamW's decoupled
    # weight decay; the update projection and the guard as for AdamW; the AdamW moments are left as they are
    slow_update_rule: str = "adamw"
    betas: Tuple[float, float] = (0.9, 0.999)
    seed: int = 0

    @classmethod
    def from_cfg(cls, cfg: CamLiveConfig, **over: Any) -> "LearnerSettings":
        d = dict(batch_size=cfg.optim.batch_size, adapter_every=cfg.optim.adapter_every, seed=cfg.seed)
        d.update(cfg.section("credit").get("learner", {}))
        d.update(over)
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise KeyError(f"unknown learner settings {sorted(unknown)}")
        if "betas" in d:
            d["betas"] = tuple(d["betas"])
        return cls(**d)


def take(batch: DecisionBatch, rows: Sequence[int]) -> DecisionBatch:
    """Rows of an encoded batch (shares the graph of the full batch)."""
    idx = torch.tensor(list(rows), dtype=torch.long, device=batch.b.device)

    def sel(t: Optional[Tensor]) -> Optional[Tensor]:
        return None if t is None else t.index_select(0, idx)

    return DecisionBatch(records=[batch.records[i] for i in rows], b=sel(batch.b), h=sel(batch.h),
                         pad_mask=sel(batch.pad_mask), e_a=sel(batch.e_a), a_mask=sel(batch.a_mask), e_g=sel(batch.e_g),
                         z=sel(batch.z), chosen=sel(batch.chosen), propensity=sel(batch.propensity),
                         behaviour_probs=sel(batch.behaviour_probs), b_next=sel(batch.b_next),
                         has_next=sel(batch.has_next), duration_s=sel(batch.duration_s), ts=sel(batch.ts))


def encode_with_adapter_grad(model: LatentModelAPI, store: Any, records: Sequence[ExperienceRecord], *,
                             grad_last: Optional[int] = None, with_next: bool = False) -> DecisionBatch:
    """``learning_api.encode_decisions(..., with_grad_semantic=True)`` with the adapter graph restricted to the
    newest ``grad_last`` context items when the model supports it (``CamLiveModel.tokenize(grad_last=)``; change
    request A-3 / D-8). Candidate and goal texts always carry the adapter graph."""
    if grad_last is None or "grad_last" not in inspect.signature(model.tokenize).parameters:
        return encode_decisions(model, store, records, with_next=with_next, with_grad_semantic=True)
    records = list(records)
    with torch.enable_grad():
        tokens = model.tokenize([store.items(r.context_item_refs) for r in records], with_grad=True, grad_last=grad_last)
        out = model.core_forward(tokens, None)
        e_a, a_mask = model.encode_actions([[c.action for c in r.decision.candidates] or [r.decision.chosen]
                                            for r in records], with_grad=True)
        e_g = model.encode_goals([r.goal_text for r in records], with_grad=True)
        z = model.decision_latent(out.b, e_a, e_g)
        dev, n = out.b.device, e_a.shape[1]
        chosen = torch.tensor([min(r.decision.chosen_index, n - 1) for r in records], device=dev, dtype=torch.long)
        probs = torch.zeros(len(records), n, device=dev)
        for i, r in enumerate(records):
            p = r.decision.probabilities or [1.0]
            probs[i, :len(p)] = torch.tensor(p[:n], device=dev)
        b_next = has_next = None
        if with_next:
            has = [bool(r.post_item_refs) for r in records]
            nxt = model.tokenize([store.items(r.post_item_refs if h else r.context_item_refs)
                                  for r, h in zip(records, has)], with_grad=True, grad_last=grad_last)
            b_next = model.core_forward(nxt, None).b
            has_next = torch.tensor(has, device=dev)
    return DecisionBatch(records=records, b=out.b, h=out.h, pad_mask=tokens.pad_mask, e_a=e_a, a_mask=a_mask, e_g=e_g,
                         z=z, chosen=chosen, propensity=probs.gather(1, chosen[:, None]).squeeze(1),
                         behaviour_probs=probs, b_next=b_next, has_next=has_next,
                         duration_s=torch.tensor([r.duration_s for r in records], dtype=torch.float64, device=dev),
                         ts=torch.tensor([r.decision.ts for r in records], dtype=torch.float64, device=dev))


def records_only_batch(model: LatentModelAPI, records: Sequence[ExperienceRecord]) -> DecisionBatch:
    """A batch that carries the records but no latents (zero-width tensors), for providers that declare
    ``needs_latents = False`` because they encode whole trajectories themselves."""
    n, dev = len(records), model.device
    e = torch.zeros(n, 0, device=dev)
    return DecisionBatch(records=list(records), b=e, h=torch.zeros(n, 0, 0, device=dev),
                         pad_mask=torch.zeros(n, 0, dtype=torch.bool, device=dev), e_a=torch.zeros(n, 0, 0, device=dev),
                         a_mask=torch.zeros(n, 0, dtype=torch.bool, device=dev), e_g=e, z=torch.zeros(n, 0, 0, device=dev),
                         chosen=torch.zeros(n, dtype=torch.long, device=dev), propensity=torch.ones(n, device=dev),
                         behaviour_probs=e,
                         duration_s=torch.tensor([r.duration_s for r in records], dtype=torch.float64, device=dev),
                         ts=torch.tensor([r.decision.ts for r in records], dtype=torch.float64, device=dev))


def _t_critical(z: float, dof: int) -> float:
    """One-sided critical value of Student's t with ``dof`` degrees of freedom at the normal level Phi(z) (the guard's
    z = 2 is t 13.97 for 1 degree of freedom, 2.43 for 7); z itself without scipy or for dof <= 0."""
    if dof <= 0:
        return math.inf
    try:
        from scipy import stats
    except ImportError:                 # pragma: no cover - scipy is a dependency of cam_live
        return float(z)
    return float(stats.t.ppf(stats.norm.cdf(float(z)), int(dof)))


def _norm(ts: Sequence[Optional[Tensor]]) -> float:
    sq = [t.detach().float().pow(2).sum() for t in ts if t is not None]      # tensors may live on two devices
    return float(torch.stack([s.to(sq[0].device) for s in sq]).sum().sqrt()) if sq else 0.0


@dataclass
class _LazyGrad:
    """A provider's adapter gradient before its embedding part is pushed through the backbone (``slow_deferred_vjp``):
    ``direct`` w.r.t. the parameters (paths that do not pass through ``embed(with_grad=True)``, e.g. the bridge
    log-likelihood) and ``cots``, (texts, d loss / d embedding) of every embedding leaf it reached."""
    direct: List[Optional[Tensor]]
    cots: List[Tuple[List[str], Tensor]]

    def scaled(self, w: float) -> "_LazyGrad":
        return _LazyGrad([None if x is None else w * x for x in self.direct], [(t, w * c) for t, c in self.cots])

    def plus(self, other: "_LazyGrad") -> "_LazyGrad":
        d = [b if a is None else (a if b is None else a + b) for a, b in zip(self.direct, other.direct)]
        return _LazyGrad(d, self.cots + other.cots)

    def finite(self) -> bool:
        return all(x is None or bool(torch.isfinite(x).all()) for x in self.direct) and \
            all(bool(torch.isfinite(c).all()) for _, c in self.cots)


def _lazy_grad(loss: Tensor, params: Sequence[Tensor], leaves: Sequence[Tuple[List[str], Tensor]],
               retain_graph: bool) -> _LazyGrad:
    n = len(params)
    gs = torch.autograd.grad(loss, list(params) + [lf for _, lf in leaves], retain_graph=retain_graph,
                             allow_unused=True)
    return _LazyGrad(list(gs[:n]), [(t, c.detach()) for (t, _), c in zip(leaves, gs[n:]) if c is not None])


def latent_probe(model: LatentModelAPI, batch: DecisionBatch, store: Any) -> Dict[str, Tensor]:
    """Built-in probe: the belief and the decision latent of the executed candidate."""
    return {"latent_b": batch.b, "latent_z": batch.z_chosen}


class ContinualLearner:
    """See the module docstring. ``credit`` (a ``providers.CreditAssigner``) is optional: when given, credit is
    re-assigned for the experience that triggered an update before the update, and the change is recorded."""

    def __init__(self, model: LatentModelAPI, store: Any, cfg: CamLiveConfig, *, clock: Optional[Clock] = None,
                 settings: Optional[LearnerSettings] = None, log_path: Optional[str] = None, credit: Any = None):
        self.model, self.store, self.cfg = model, store, cfg
        self.clock = clock or WallClock()
        self.settings = settings or LearnerSettings.from_cfg(cfg)
        self.log_path, self.credit = log_path, credit
        self.providers: List[LossProvider] = []
        self.probes: Dict[str, ProbeFn] = {"latent": latent_probe}
        self.optimizers: Dict[str, torch.optim.Optimizer] = {}
        self._opt_ids: Dict[str, set] = {g: set() for g in LEARNER_GROUPS}
        self.lr = {GROUP_EXPERIENTIAL: cfg.optim.lr_experiential, GROUP_HEADS: cfg.optim.lr_heads,
                   GROUP_ADAPTERS: cfg.optim.lr_adapters}
        self.clip = {GROUP_EXPERIENTIAL: cfg.optim.clip_experiential, GROUP_HEADS: cfg.optim.clip_heads,
                     GROUP_ADAPTERS: cfg.optim.clip_adapters}
        self.counters = {"frequent": 0, "slow": 0, "fast": 0, "skipped": 0, "slow_reverted": 0, "slow_deferred": 0,
                         "triggers": 0}
        self.sched_step = {g: 0 for g in LEARNER_GROUPS}
        self.probe_ids: List[str] = []
        self.elig_seq: Dict[str, Any] = {}
        self.trigger_state: Dict[str, Any] = {}
        self.history: List[LearningUpdateRecord] = []
        self.share_log: List[Dict[str, float]] = []
        self.fast_state = model.new_fast_state() if hasattr(model, "new_fast_state") else None
        self._hash_cache: Tuple[Any, Dict[str, str]] = (None, {})
        self._probe_cache: Tuple[Any, Dict[str, Tensor]] = (None, {})
        self._xobj: Tuple[Any, frozenset] = (None, frozenset())
        self._val_cache: Dict[Tuple[str, int, float], bool] = {}      # record split decisions (history is immutable)
        self.credit_selection: Dict[str, Any] = {}                      # last estimator-selection pass (RC-08)
        self.slow_guard_state: Dict[str, Any] = self._fresh_guard_state()
        #: per provider, the unit structure of the guard's last validation sample (``slow_guard_evidence``)
        self._guard_sample_info: Dict[str, Dict[str, Any]] = {}
        self._slow_t0: Optional[float] = None          # set during a slow attempt (its notes' total_s)
        self._slow_bb0: Dict[str, Any] = {}
        #: objectives with a record in a batch that a parameter step was taken on (never validation data)
        self.trained_objectives: set = set()
        #: credit units (segments of open objectives, ``credit.segments``) with such a record, plus their objectives
        self.trained_units: set = set()
        #: "segment" split: first store sequence number it applies to (records before keep the record split; their
        #: segments count as trained on). None until the learner first uses the segment split.
        self.segment_split_from_seq: Optional[int] = None
        self._sync_optimizers()
        if credit is not None and hasattr(credit, "attach_learner"):
            credit.attach_learner(self)
        if self.settings.val_split == "segment":
            self._segment_switch()      # records already in the store keep the record split (CR)

    # ------------------------------------------------------------------------------------------ registration
    def register(self, provider: LossProvider) -> LossProvider:
        """Add a loss. Heads the provider registered on the model are picked up by the ``heads`` optimizer."""
        for attr in ("name", "timescale", "weight", "eligible", "loss"):
            if not hasattr(provider, attr):
                raise TypeError(f"{type(provider).__name__} is not a LossProvider (missing {attr})")
        if provider.timescale not in (TIMESCALE_FREQUENT, TIMESCALE_SLOW):
            raise ValueError(f"unknown timescale {provider.timescale!r}")
        if any(p.name == provider.name for p in self.providers):
            raise ValueError(f"a provider named {provider.name!r} is already registered")
        self.providers.append(provider)
        self._sync_optimizers()
        return provider

    def run_providers(self, names: Sequence[str], steps: int = 1, budget_s: float = 30.0,
                      trigger: str = "per-decision") -> List[LearningUpdateRecord]:
        """Per-decision gradient steps of the named frequent-timescale providers only (EU's refresh recipe; LCL),
        with the learner's own optimizers, clipping, schedules and update log: each step is an ordinary frequent
        update restricted to those providers."""
        sel = [p for p in self.providers if p.name in set(names) and p.timescale == TIMESCALE_FREQUENT]
        if not sel:
            return []
        keep = self.providers
        out: List[LearningUpdateRecord] = []
        t0 = time.perf_counter()
        self.providers = sel
        try:
            for _ in range(max(1, int(steps))):
                rec = self._frequent_update(UpdatePlan(trigger=f"{trigger}: {','.join(names)}"), {})
                out.append(rec)
                if not rec.param_groups or time.perf_counter() - t0 > budget_s:
                    break
        finally:
            self.providers = keep
        return out

    def add_probe(self, name: str, fn: ProbeFn) -> None:
        """A behavioural probe: named tensors (predictions, action probabilities ...) on the fixed probe batch."""
        self.probes[name] = fn
        self._probe_cache = (None, {})

    def provider(self, name: str) -> LossProvider:
        return next(p for p in self.providers if p.name == name)

    # ------------------------------------------------------------------------------------------ optimizers
    def _params(self, group: str) -> List[torch.nn.Parameter]:
        return [p for p in self.model.param_groups().get(group, []) if p.requires_grad]

    def _sync_optimizers(self) -> None:
        """One AdamW per learner group; parameters registered later (new heads) are added, never the reward group."""
        o = self.cfg.optim
        reward = {id(p) for p in self.model.param_groups().get(GROUP_REWARD, [])}
        for g in LEARNER_GROUPS:
            new = [p for p in self._params(g) if id(p) not in self._opt_ids[g]]
            if any(id(p) in reward for p in new):
                raise RuntimeError("a reward parameter was offered to the continual learner")
            if not new:
                continue
            for decay, ps in ((o.weight_decay, [p for p in new if p.dim() >= 2]), (0.0, [p for p in new if p.dim() < 2])):
                if not ps:
                    continue
                grp = {"params": ps, "lr": self.lr[g], "weight_decay": decay}
                if g not in self.optimizers:
                    self.optimizers[g] = torch.optim.AdamW([grp], lr=self.lr[g], betas=self.settings.betas)
                else:
                    self.optimizers[g].add_param_group(grp)
            self._opt_ids[g] |= {id(p) for p in new}

    def lr_factor(self, step: int) -> float:
        s = self.settings
        if s.warmup_steps > 0 and step < s.warmup_steps:
            return (step + 1) / s.warmup_steps
        if s.decay_steps > 0:
            t = min(1.0, (step - s.warmup_steps) / s.decay_steps)
            return s.min_lr_factor + (1 - s.min_lr_factor) * 0.5 * (1 + math.cos(math.pi * t))
        return 1.0

    def _set_lr(self, group: str) -> float:
        lr = self.lr[group] * self.lr_factor(self.sched_step[group])
        if group == GROUP_ADAPTERS:
            lr *= float(self.slow_guard_state.get("step_scale", 1.0))
        for pg in self.optimizers[group].param_groups:
            pg["lr"] = lr
        return lr

    @property
    def model_version(self) -> str:
        return f"m{self.counters['frequent']}.{self.counters['slow']}"

    # ------------------------------------------------------------------------------------------ split / eligibility
    def experiment_objectives(self) -> frozenset:
        """Lifetimes that contain a decision of a registered randomised experiment (cached per store write)."""
        st = self.store
        if not self.settings.holdout_experiments or not hasattr(st, "experiment_objectives"):
            return frozenset()
        gen = getattr(st, "_gen", None)              # commit counter of the store: changes with every write
        key = ("gen", gen) if gen is not None else ("head", st.head_seq())
        if self._xobj[0] != key:
            self._xobj = (key, frozenset(st.experiment_objectives()))
        return self._xobj[1]

    def is_validation(self, rec: ExperienceRecord) -> bool:
        """Held out from training: every lifetime of a registered randomised experiment (``holdout_experiments``),
        and a seeded split of the rest: whole objectives by a hash (``val_split="objective"``), or single records
        stratified within their objective (``val_split="record"``, :meth:`_record_held_out`)."""
        if self.settings.holdout_experiments:
            if rec.decision.experiment_id or (rec.objective_id and rec.objective_id in self.experiment_objectives()):
                return True
        if self.settings.val_split == "segment" and rec.objective_id and int(rec.seq or 0) > 0:
            got = self._segment_held_out(rec)
            if got is not None:
                return got
        if self.settings.val_split != "objective" and rec.objective_id and int(rec.seq or 0) > 0 \
                and hasattr(self.store, "position_in_objective"):
            return self._record_held_out(rec)
        key = rec.objective_id if (self.settings.val_split == "objective" and rec.objective_id) else rec.exp_id
        h = int(hashlib.sha1(f"{self.settings.seed}|{key}".encode()).hexdigest()[:8], 16) / 2.0 ** 32
        return h < self.settings.val_fraction

    def _units(self) -> Any:
        u = getattr(self.credit, "units", None)
        return u if u is not None and getattr(u, "enabled", False) else None

    def _unit_ids(self, records: Sequence[ExperienceRecord]) -> set:
        u = self._units()
        out: set = set()
        for r in records:
            if not r.objective_id:
                continue
            out.add(r.objective_id)
            if u is not None:
                out.add(u.unit_of(r))
        return out

    def _segment_switch(self) -> int:
        """The first sequence number of the segment split; set on first use: every record already stored keeps the
        record split, and the segments (and objectives) holding such records count as trained on - they cannot be
        held-out credit units, whatever the learner did with them before (no assumption about older runs)."""
        if self.segment_split_from_seq is None:
            st = self.store
            head = int(st.head_seq()) if hasattr(st, "head_seq") else 0
            self.segment_split_from_seq = head + 1
            self._mark_pre_switch_trained()
        return self.segment_split_from_seq

    def _mark_pre_switch_trained(self) -> None:
        """Units (segments, objectives) holding a record stored before the segment split took effect."""
        st, u, sw = self.store, self._units(), self.segment_split_from_seq
        if u is None or not sw or sw <= 1 or not hasattr(st, "objective_ids"):
            return
        for oid in st.objective_ids():
            recs = [r for r in u.trajectory(oid) if int(r.seq or 0) < sw]
            self.trained_units |= self._unit_ids(recs)

    def _segment_held_out(self, rec: ExperienceRecord) -> Optional[bool]:
        """Blocked split (``val_split="segment"``): from the second segment on, the record's segment
        (``credit.segments``) is held out as a whole, every 1/f-th segment of the objective. None (record split
        instead) for the first segment, when the assigner has no segments, the record is older than the switch, or its
        position is unknown."""
        u = self._units()
        if u is None or int(rec.seq or 0) < self._segment_switch():
            return None
        s = self.settings
        ck = (rec.exp_id, s.seed, -float(s.val_fraction))
        hit = self._val_cache.get(ck)
        if hit is not None:
            return hit
        k = u.segment_index(rec)
        if k is None or k == 0:
            # the first segment keeps the record split: a short lifetime (fewer than K decisions) trains and still has
            # held-out records (INT3A-5's guarantee); blocks are held out from the second segment on
            return None
        out = u.held_out_segment(rec.objective_id, k, s.val_fraction, s.seed)
        if len(self._val_cache) > 200_000:
            self._val_cache.clear()
        self._val_cache[ck] = out
        return out

    def _record_held_out(self, rec: ExperienceRecord) -> bool:
        """Stratified record split (change request INT3A-5): the k-th stored record of an objective (k = its position
        in the append-only history) is held out iff floor(u + (k + 1) f) > floor(u + k f), f = ``val_fraction``,
        u = a seeded hash of the objective. Exactly every 1/f-th record of each objective is held out (fraction f,
        up to one record), so an objective with >= ceil(1 / f) records always has a held-out record; the old
        independent hash per record left a 14-record objective without one with probability 0.85^14 = 0.10.
        Deterministic given the seed and the stored history; a record is on one side only."""
        s = self.settings
        f = float(s.val_fraction)
        if f <= 0.0:
            return False
        if f >= 1.0:
            return True
        ck = (rec.exp_id, s.seed, f)
        hit = self._val_cache.get(ck)
        if hit is not None:
            return hit
        u = int(hashlib.sha1(f"{s.seed}|record-split|{rec.objective_id}".encode()).hexdigest()[:8], 16) / 2.0 ** 32
        k = int(self.store.position_in_objective(rec.objective_id, int(rec.seq)))
        out = math.floor(u + (k + 1) * f) > math.floor(u + k * f)
        if len(self._val_cache) > 200_000:
            self._val_cache.clear()
        self._val_cache[ck] = out
        return out

    def refresh_eligibility(self, exp_ids: Optional[Sequence[str]] = None, *, full: bool = False) -> Dict[str, int]:
        """Store, per provider, which records may be trained on (``provider.eligible`` and not held out) and which
        form its validation set (``"val:<name>"``). Incremental: records appended since the last call, the given
        records and every record of their objectives; ``full=True`` (or a provider seen for the first time)
        re-evaluates everything."""
        st = self.store
        head = st.head_seq()
        known = set(self.elig_seq.get("providers", []))
        names = [p.name for p in self.providers]
        if any(n not in known for n in names):
            full = True
        recs = {r.exp_id: r for r in st.iter_records(since_seq=0 if full else int(self.elig_seq.get("head", 0)))}
        if not full and exp_ids:
            for o in set(st.objective_of(exp_ids).values()):
                for r in st.trajectory(o):
                    recs.setdefault(r.exp_id, r)
        xobj = sorted(self.experiment_objectives())
        if not full:                              # lifetimes that became experiment lifetimes since the last call
            for o in set(xobj) - set(self.elig_seq.get("xobj", [])):
                for r in st.trajectory(o):
                    recs.setdefault(r.exp_id, r)
        changed = n_train = n_val = 0
        memos = [p.returns.pass_memo() for p in self.providers
                 if self.settings.eligibility_return_memo and hasattr(getattr(p, "returns", None), "pass_memo")]
        with st.batch(), contextlib.ExitStack() as es:
            for mm in memos:
                es.enter_context(mm)
            for rec in recs.values():
                val, dirty = self.is_validation(rec), False
                for p in self.providers:
                    ok = self._provider_eligible(p, rec)
                    for name, flag in ((p.name, ok and not val), (VAL_PREFIX + p.name, ok and val)):
                        if rec.eligible.get(name) is not flag:
                            rec.eligible[name], dirty = flag, True
                    n_train += ok and not val
                    n_val += ok and val
                if dirty:
                    st.update(rec)
                    changed += 1
        self.elig_seq = {"head": head, "providers": names, "xobj": xobj}
        return {"checked": len(recs), "changed": changed, "train_flags": int(n_train), "val_flags": int(n_val)}

    @staticmethod
    def _provider_eligible(p: LossProvider, rec: ExperienceRecord) -> bool:
        """``p.eligible(rec)`` judged without the flags the learner itself wrote for ``p`` (``eligible[p.name]`` and
        ``eligible["val:" + p.name]``). Providers that honour ``record.eligible[self.name]`` as an exclusion (e.g.
        ``predict.providers``) otherwise read the learner's own held-out exclusion, or a "not yet eligible" written
        before an outcome matured, as permanent: held-out records lost their validation flag at the next refresh
        and records never became trainable once they qualified (DX, found with G2L-4 / G2L-5)."""
        saved = {k: rec.eligible.pop(k) for k in (p.name, VAL_PREFIX + p.name) if k in rec.eligible}
        try:
            return bool(p.eligible(rec))
        finally:
            rec.eligible.update(saved)

    @staticmethod
    def _as_validation(p: LossProvider, recs: Sequence[ExperienceRecord]) -> List[ExperienceRecord]:
        """Held-out records as ``p`` sees them when its loss is evaluated: ``eligible[p.name]`` carries the provider's
        own eligibility (the ``val:`` flag), not the learner's training exclusion (in-memory copies only)."""
        out = []
        for r in recs:
            r = dataclasses.replace(r, eligible=dict(r.eligible))
            r.eligible[p.name] = bool(r.eligible.get(VAL_PREFIX + p.name, False))
            out.append(r)
        return out

    # ------------------------------------------------------------------------------------------ trigger
    def _unit(self, rec: ExperienceRecord) -> str:
        """Independence unit of a matured outcome: the top-level decision it belongs to."""
        cur, hops = rec, 0
        while cur.decision.chosen.parent_decision_id and hops < 16:
            parent = self.store.by_decision(cur.decision.chosen.parent_decision_id)
            if parent is None:
                break
            cur, hops = parent, hops + 1
        return cur.decision.decision_id

    def _informative(self, rec: ExperienceRecord) -> bool:
        lab = self.store.labels(rec.exp_id)
        if lab.get("surprise", 0.0) > 0.0:
            return lab["surprise"] >= self.settings.min_surprise
        return True                      # nothing was predicted about it: unexplained evidence is informative

    def poll(self) -> Optional[UpdatePlan]:
        """An ``UpdatePlan`` if enough independent informative outcomes matured since the last update, else
        ``None``. Reads the store's re-training queue; time is not an input."""
        queue = self.store.retrain_queue()
        matured = [q for q in queue if any(r in ("outcome_matured", "event_linked") for r in q["reasons"])]
        recs = {r.exp_id: r for r in self.store.get_many([q["exp_id"] for q in matured])}
        units: Dict[str, List[str]] = {}
        for q in matured:
            rec = recs.get(q["exp_id"])
            if rec is not None and self._informative(rec):
                units.setdefault(self._unit(rec), []).append(rec.exp_id)
        s = self.settings
        self.trigger_state = {"queued_rows": len(queue), "matured_rows": len(matured), "independent_units": len(units),
                              "threshold": s.min_independent_outcomes}
        if len(units) < s.min_independent_outcomes:
            return None
        steps = min(s.max_steps, max(1, (len(units) // s.min_independent_outcomes) * s.steps_per_trigger))
        self.counters["triggers"] += 1
        return UpdatePlan(trigger=f"matured_outcomes:{len(units)}_independent/{len(matured)}_rows",
                          timescales=(TIMESCALE_FREQUENT,), max_steps=steps, exp_ids=[q["exp_id"] for q in queue])

    # ------------------------------------------------------------------------------------------ sampling
    def _eligible_rows(self, records: Sequence[ExperienceRecord], name: str) -> List[int]:
        return [i for i, r in enumerate(records) if r.eligible.get(name, False)]

    def _sample(self, providers: Sequence[LossProvider], n: int, fresh_ids: Sequence[str] = ()
                ) -> Tuple[List[ExperienceRecord], Dict[str, int]]:
        """A replay batch shared by ``providers``: an equal quota of records eligible for each, drawn from the
        store's strata, plus (first) a share of the experience that triggered the update."""
        s, st = self.settings, self.store
        ids: List[str] = []
        origin: Dict[str, int] = {}
        names = {p.name for p in providers}
        if fresh_ids and s.fresh_fraction > 0:
            k = max(1, int(n * s.fresh_fraction))
            fresh = [r.exp_id for r in st.get_many(list(fresh_ids)[-4 * k:]) if any(r.eligible.get(x, False) for x in names)]
            ids += fresh[-k:]
            origin["fresh"] = len(ids)
        quota = max(1, math.ceil((n - len(ids)) / max(1, len(providers))))
        for p in providers:
            got = st.sample_ids(quota, loss=p.name, strata=s.strata, provenance=s.provenance)
            for k_, v in (getattr(st, "last_sample_info", {}).get("strata", {}) or {}).items():
                origin[k_] = origin.get(k_, 0) + v
            ids += [e for e in got if e not in ids]
        return st.get_many(ids[:max(n, 1)]), origin

    # ------------------------------------------------------------------------------------------ probe / hashes
    def _fingerprint(self) -> Tuple:
        groups = self.model.param_groups()
        return tuple(p._version for g, ps in groups.items() if g != GROUP_BACKBONE_FROZEN for p in ps) + \
            (sum(len(ps) for ps in groups.values()),)

    def group_hashes(self) -> Dict[str, str]:
        fp = self._fingerprint()
        if self._hash_cache[0] != fp:
            self._hash_cache = (fp, dict(self.model.group_hashes()))
        return dict(self._hash_cache[1])

    def set_probe(self, exp_ids: Optional[Sequence[str]] = None) -> List[str]:
        """Fix the probe batch (default: a seeded draw over the whole store, held-out records first)."""
        if exp_ids is None:
            pool = self.store.get_many(self.store.sample_ids(8 * self.settings.probe_size, loss=ANY_LOSS,
                                                             seed=self.settings.seed, provenance=self.settings.provenance))
            pool.sort(key=lambda r: (not self.is_validation(r),))
            exp_ids = [r.exp_id for r in pool[:self.settings.probe_size]]
        self.probe_ids = list(exp_ids)
        self._probe_cache = (None, {})
        return self.probe_ids

    @torch.no_grad()
    def probe(self) -> Dict[str, Tensor]:
        """Named behavioural outputs on the fixed probe batch (CPU tensors); cached while no parameter changed."""
        if not self.probe_ids and self.store.count():
            self.set_probe()
        if not self.probe_ids:
            return {}
        fp = self._fingerprint()
        if self._probe_cache[0] == fp:
            return self._probe_cache[1]
        recs = self.store.get_many(self.probe_ids)
        was = self.model.training
        self.model.eval()
        try:
            batch = encode_decisions(self.model, self.store, recs, with_next=self.settings.with_next, grad=False)
            out: Dict[str, Tensor] = {}
            for name, fn in self.probes.items():
                for k, v in fn(self.model, batch, self.store).items():
                    out[k if k.startswith(name) else f"{name}.{k}"] = v.detach().float().cpu()
        finally:
            self.model.train(was)
        self._probe_cache = (fp, out)
        return out

    @staticmethod
    def _probe_change(before: Dict[str, Tensor], after: Dict[str, Tensor]) -> Dict[str, float]:
        out = {}
        for k, a in after.items():
            b = before.get(k)
            if b is not None and b.shape == a.shape:
                d = torch.nan_to_num(a - b, nan=0.0, posinf=0.0, neginf=0.0).abs()
                out[k] = float(d.mean()) if d.numel() else 0.0
        out["max_abs"] = max(out.values(), default=0.0)
        return out

    # ------------------------------------------------------------------------------------------ validation
    @torch.no_grad()
    def validate(self, providers: Optional[Sequence[str]] = None, n: Optional[int] = None) -> Dict[str, float]:
        """Held-out loss of every provider on its validation records (never trained on). Deterministic sample."""
        out: Dict[str, float] = {}
        was = self.model.training
        self.model.eval()
        try:
            for p in self.providers:
                if providers is not None and p.name not in providers:
                    continue
                recs = self.store.sample(n or self.settings.val_batch, loss=VAL_PREFIX + p.name, seed=self.settings.seed,
                                         strata={"family": 1.0}, provenance=self.settings.provenance)
                if not recs:
                    continue
                recs = self._as_validation(p, recs)
                if getattr(p, "needs_latents", True):
                    batch = encode_decisions(self.model, self.store, recs, with_next=self.settings.with_next, grad=False)
                else:
                    batch = records_only_batch(self.model, recs)
                loss, _ = p.loss(self.model, batch, self.store)
                if loss is not None and math.isfinite(float(loss)):
                    out[p.name] = float(loss)
        finally:
            self.model.train(was)
        return out

    @contextlib.contextmanager
    def _cell_rng(self, name: str, exp_ids: Sequence[str]) -> Any:
        """``slow_guard_paired_draws``: a held-out cell's random draws (COCOA's subsample of max_pairs pairs) come from
        a seed of the cell's own - the same before and after the step, so the paired difference measures the adapter
        change and not two different draws - and the global RNG streams are left exactly as they were."""
        h = hashlib.sha1(f"{self.settings.seed}|guard-cell|{name}|{'|'.join(exp_ids)}".encode()).hexdigest()
        devs = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devs):
            torch.manual_seed(int(h[:12], 16))
            yield

    @torch.no_grad()
    def _validation_cells(self, *, unit_chunks: Optional[bool] = None, paired_draws: Optional[bool] = None,
                          info_out: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[Tuple[str, int], float]:
        """Held-out loss of every provider on each chunk of its fixed validation sample (the sample ``validate``
        uses): {(provider, chunk): loss}. The chunks give the noise estimate of the slow-step guard.
        ``unit_chunks`` / ``paired_draws`` override ``slow_guard_unit_chunks`` / ``slow_guard_paired_draws`` (an
        offline comparison of chunkings on the same adapters, ``scripts/accel_profile.py --guard-alt``). With
        ``slow_guard_evidence`` (or ``info_out``) the unit structure of each unit-level provider's sample is recorded
        (``info_out``, else ``self._guard_sample_info``) for :meth:`_provider_verdict`."""
        s = self.settings
        unit_chunks = s.slow_guard_unit_chunks if unit_chunks is None else bool(unit_chunks)
        paired_draws = s.slow_guard_paired_draws if paired_draws is None else bool(paired_draws)
        record = info_out is not None or s.slow_guard_evidence
        info: Dict[str, Dict[str, Any]] = info_out if info_out is not None else {}
        out: Dict[Tuple[str, int], float] = {}
        was = self.model.training
        self.model.eval()
        memo: Dict[Tuple[str, ...], DecisionBatch] = {}
        try:
            for p in self.providers:
                recs = self.store.sample(self.settings.val_batch, loss=VAL_PREFIX + p.name, seed=self.settings.seed,
                                         strata={"family": 1.0}, provenance=self.settings.provenance)
                if not recs:
                    continue
                recs = self._as_validation(p, recs)
                k = max(1, min(int(self.settings.slow_guard_chunks), len(recs)))
                chunk_rows: Optional[List[List[int]]] = None
                if unit_chunks and hasattr(p, "loss_unit_of"):
                    order: Dict[str, List[int]] = {}
                    for i, r in enumerate(recs):
                        order.setdefault(str(p.loss_unit_of(r)), []).append(i)
                    units = list(order.values())
                    k = max(1, min(int(self.settings.slow_guard_chunks), len(units)))
                    chunk_rows = [[i for u in units[j::k] for i in u] for j in range(k)]
                if record and hasattr(p, "loss_unit_of"):
                    rows_of = chunk_rows if chunk_rows is not None else [list(range(j, len(recs), k)) for j in range(k)]
                    info[p.name] = self._sample_unit_info(p, recs, rows_of)
                full = None
                if getattr(p, "needs_latents", True):
                    key = tuple(r.exp_id for r in recs)
                    hit = memo.get(key) if self.settings.slow_validation_reuse else None
                    if hit is not None:          # the same tensors; this provider's copies of the records
                        full = dataclasses.replace(hit, records=list(recs))
                    else:
                        full = encode_decisions(self.model, self.store, recs, with_next=self.settings.with_next,
                                                grad=False)
                        if self.settings.slow_validation_reuse:
                            memo[key] = full
                for j in range(k):
                    rows = chunk_rows[j] if chunk_rows is not None else list(range(j, len(recs), k))
                    sub = take(full, rows) if full is not None else records_only_batch(self.model, [recs[i] for i in rows])
                    with (self._cell_rng(p.name, [recs[i].exp_id for i in rows]) if paired_draws
                          else contextlib.nullcontext()):
                        loss, _ = p.loss(self.model, sub, self.store)
                    if loss is not None and math.isfinite(float(loss)):
                        out[(p.name, j)] = float(loss)
        finally:
            self.model.train(was)
        if record and info_out is None:
            self._guard_sample_info = info
        return out

    @staticmethod
    def _sample_unit_info(p: LossProvider, recs: Sequence[ExperienceRecord], rows_of: Sequence[Sequence[int]]
                          ) -> Dict[str, Any]:
        """Unit structure of a unit-level provider's guard sample: its loss on a chunk is a function of the chunk's
        credit units, so two chunks that share a unit are not independent measurements (and two chunks of the same
        units are one measurement counted twice). ``units_trained_on``: units of the sample that entered a training
        loss of the provider itself (``trained_objectives``; e.g. a record-split segment whose other records it trains
        on) - its held-out loss there is an in-sample loss of that unit."""
        unit = [str(p.loss_unit_of(r)) for r in recs]
        sets = [frozenset(unit[i] for i in rows) for rows in rows_of if rows]
        share = any(a & b for i, a in enumerate(sets) for b in sets[i + 1:])
        distinct = sorted(set(unit))
        trained = set(getattr(p, "trained_objectives", ()) or ())
        return {"records": len(recs), "units": len(distinct), "chunks": len(sets), "chunks_share_units": bool(share),
                "distinct_chunk_unit_sets": len(set(sets)),
                "units_trained_on": sum(1 for u in distinct if u in trained)}

    @staticmethod
    def _fresh_guard_state() -> Dict[str, Any]:
        return {"drift": 0.0, "drift_by_provider": {}, "accepted": 0, "rejected": 0, "deferred": 0,
                "reference": "start", "step_scale": 1.0}

    def set_slow_reference(self, label: str = "") -> None:
        """The current adapters become the reference of the drift bound (``promote_learner`` calls this when a
        checkpoint is promoted and after a rollback to the promoted checkpoint)."""
        deferred = int(self.slow_guard_state.get("deferred", 0))
        scale = float(self.slow_guard_state.get("step_scale", 1.0))
        self.slow_guard_state = self._fresh_guard_state()
        self.slow_guard_state["deferred"] = deferred
        self.slow_guard_state["step_scale"] = scale                  # the trust region is not reset by a promotion
        self.slow_guard_state["reference"] = label or self.model_version

    def _provider_verdict(self, name: str, before: Dict[int, float], after: Dict[int, float],
                          info: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Paired before / after change of one provider's held-out loss over its validation chunks, its tolerance
        and the drift bound (see the module docstring). ``slow_guard_evidence``: also the independence of the
        evidence and the basis of a veto (:meth:`_evidence`; ``info`` = the sample's unit structure, default the last
        validation pass's)."""
        out = self._provider_verdict_core(name, before, after)
        if self.settings.slow_guard_evidence:
            src = self._guard_sample_info if info is None else info
            out["evidence"] = self._evidence(out, (src or {}).get(name))
        return out

    def _evidence(self, v: Dict[str, Any], unit_info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """What one provider's verdict rests on (record only: the tolerance and the verdict are unchanged).

        noise_estimate  "independent": >= 2 chunks with a finite paired SE whose measurements are independent (records,
                        or a unit-level provider's chunks holding disjoint sets of credit units); "correlated": the
                        chunks of a unit-level provider share credit units - copies or overlapping functions of the
                        same units, so their spread is not the noise of the change (SE 0 when they are copies);
                        "none": one chunk (one unit), no noise estimate at all
        significant     the one-sided t-test of the paired change over the independent chunks at the guard's own
                        level (Phi(slow_guard_z); t with n - 1 degrees of freedom, so 2 chunks need ~14 SE at z = 2)
        veto_basis      for a veto on the size of the rise: "demonstrated_degradation" (independent and significant),
                        "rise_not_significant" (independent, but not significant by that test: the rise exceeded a
                        cap, the floor or z * SE over too few chunks), "insufficient_independent_evidence"
                        (noise_estimate "none" or "correlated"); None otherwise"""
        n, d, se = int(v.get("n_chunks") or 0), v.get("paired_change"), v.get("paired_se")
        z = self.settings.slow_guard_z
        ui = dict(unit_info or {})
        unit_level = bool(ui)
        if n < 2 or se is None or not math.isfinite(se):
            noise = "none"
        elif unit_level and (ui.get("chunks_share_units") or int(ui.get("units", n)) < 2):
            noise = "correlated"
        else:
            noise = "independent"
        t = t_crit = None
        significant = False
        if noise == "independent" and d is not None and math.isfinite(d):
            t_crit = _t_critical(z, n - 1)
            t = (d / se) if se > 0 else (math.inf if d > 0 else (-math.inf if d < 0 else 0.0))
            significant = t > t_crit
        rose = any(" rose by " in r for r in v.get("reasons") or [])
        basis = None
        if rose:
            basis = ("insufficient_independent_evidence" if noise != "independent"
                     else "demonstrated_degradation" if significant else "rise_not_significant")
        out = {"noise_estimate": noise, "independent_chunks": {"independent": n, "none": min(n, 1)}.get(noise),
               "t": t, "t_critical": t_crit, "significant": significant, "veto_basis": basis}
        if unit_level:
            out.update({"units": ui.get("units"), "chunks_share_units": ui.get("chunks_share_units"),
                        "distinct_chunk_unit_sets": ui.get("distinct_chunk_unit_sets"),
                        "units_trained_on": ui.get("units_trained_on")})
        return out

    def _provider_verdict_core(self, name: str, before: Dict[int, float], after: Dict[int, float]) -> Dict[str, Any]:
        s = self.settings
        common = sorted(j for j in before if j in after)
        c = [after[j] - before[j] for j in common]
        n = len(c)
        d = sum(c) / n if n else float("nan")
        se = math.sqrt(sum((x - d) ** 2 for x in c) / (n - 1) / n) if n > 1 else float("nan")
        mb = sum(before[j] for j in common) / n if n else float("nan")
        ma = sum(after[j] for j in common) / n if n else float("nan")
        scale = abs(mb) if math.isfinite(mb) else 0.0
        # smallest tolerance: a fixed small fraction of the provider's own held-out loss (G2L-9). The float floor
        # 1e-7 |loss| let a provider whose chunks all moved together (paired SE ~ 0), or that had one chunk, veto a
        # step over a rise of 1e-6 relative while another provider improved by 14 %.
        floor = max(s.slow_guard_min_rel_tol * scale, 1e-7 * max(1.0, scale))
        noise_tol = s.slow_guard_z * se if math.isfinite(se) else 0.0
        if s.slow_guard_rule == "calibrated":
            material = max(s.slow_guard_material_rel * scale, floor)
            tol = (min(s.slow_guard_max_rel * max(scale, 1e-6), max(noise_tol, material)) if n > 1 and math.isfinite(se)
                   else material)
            floor = material
        elif s.slow_guard_rule == "legacy":
            tol = min(s.slow_guard_abs_tol, s.slow_guard_tol * max(scale, 1e-6), max(noise_tol, floor))
            tol = max(tol, min(floor, s.slow_guard_tol * max(scale, 1e-6)))   # the caps never undercut the floor
        else:
            raise ValueError(f"unknown slow_guard_rule {s.slow_guard_rule!r} (legacy | calibrated)")
        drift_before = float((self.slow_guard_state.get("drift_by_provider") or {}).get(name, 0.0))
        drift = drift_before + (d if math.isfinite(d) else 0.0)
        drift_bound = max(s.slow_guard_max_drift, s.slow_guard_max_drift_rel * scale)
        reasons = []
        if len(common) < len(before):
            reasons.append(f"{name}: held-out loss not computable after the step on {len(before) - len(common)} of "
                           f"{len(before)} chunks")
        if not (math.isfinite(d) and math.isfinite(ma)):
            reasons.append(f"{name}: held-out loss not finite after the step")
        else:
            if d > tol:
                reasons.append(f"{name}: held-out loss rose by {d:.4g} (> tolerance {tol:.4g})")
            if drift > drift_bound:
                reasons.append(f"{name}: summed change since {self.slow_guard_state.get('reference')} would be "
                               f"{drift:.4g} (> {drift_bound:.4g})")
        return {"validation_before": mb, "validation_after": ma, "paired_change": d, "paired_se": se, "n_chunks": n,
                "tolerance": tol, "noise_tolerance": noise_tol, "min_tolerance": floor, "drift_bound": drift_bound,
                "rule": s.slow_guard_rule,
                "drift_before": drift_before, "drift_after": drift,
                "accepted": not reasons, "reasons": reasons}

    def _guard_verdict(self, before: Dict[Tuple[str, int], float], after: Dict[Tuple[str, int], float],
                       unjudged: Sequence[str] = (), info: Optional[Dict[str, Dict[str, Any]]] = None
                       ) -> Optional[Dict[str, Any]]:
        """Accept / reject a slow step from the paired held-out losses of *every* provider that has held-out records
        (``None`` when there are none: the caller treats that as "not shown safe"). The top-level numbers are those
        of the provider closest to (or furthest over) its tolerance; ``by_provider`` has all of them."""
        by: Dict[str, Dict[int, float]] = {}
        for (name, j), v in before.items():
            by.setdefault(name, {})[j] = v
        if not by:
            return None
        aft: Dict[str, Dict[int, float]] = {}
        for (name, j), v in after.items():
            aft.setdefault(name, {})[j] = v
        per = {name: self._provider_verdict(name, b, aft.get(name, {}), info) for name, b in sorted(by.items())}

        def margin(v: Dict[str, Any]) -> float:
            if not v["accepted"]:
                return float("inf")
            return v["paired_change"] - v["tolerance"]

        worst = max(per, key=lambda k: margin(per[k]))
        w = per[worst]
        reasons = [r for v in per.values() for r in v["reasons"]]
        cells = [(k, j) for k, j in before if (k, j) in after]
        agg_b = sum(before[k] for k in cells) / len(cells) if cells else float("nan")
        agg_a = sum(after[k] for k in cells) / len(cells) if cells else float("nan")
        out = {"validation_before": w["validation_before"], "validation_after": w["validation_after"],
               "paired_change": w["paired_change"], "paired_se": w["paired_se"], "n_chunks": w["n_chunks"],
               "tolerance": w["tolerance"], "noise_tolerance": w["noise_tolerance"], "drift_before": w["drift_before"],
               "drift_after": w["drift_after"], "binding_provider": worst,
               "reference": self.slow_guard_state.get("reference"), "accepted": not reasons, "reasons": reasons,
               "rule": "per_provider", "judged": sorted(per), "unjudged": sorted(unjudged),
               "by_provider": per, "mean_over_cells": {"before": agg_b, "after": agg_a,
                                                       "change": agg_a - agg_b}}
        if self.settings.slow_guard_evidence:   # what each veto rests on (record only)
            vb = {k: v["evidence"]["veto_basis"] for k, v in per.items() if (v.get("evidence") or {}).get("veto_basis")}
            out["veto_basis"] = vb
            out["degradation_demonstrated"] = any(b == "demonstrated_degradation" for b in vb.values())
        return out

    def _balance_adapter_grads(self, grads: Dict[str, List[Optional[Tensor]]]
                               ) -> Tuple[Dict[str, List[Optional[Tensor]]], Dict[str, Any]]:
        """Combination of the providers' adapter gradients for one slow step (CL-03 round 2).

        1. Conflict-aware (PCGrad, Yu et al. 2020): for every pair whose gradients conflict (negative inner product),
           the component of one provider's gradient along the other's is removed, so that to first order no
           provider's step increases another provider's (training) loss. Pairs are visited in name order
           (deterministic).
        2. Loss balancing as for the experiential group: no provider takes more than ``max_share`` of the summed
           adapter gradient norm (measured on the real configuration: the grounding loss had 7.0 against the world
           model's 0.026, so the step was the grounding loss alone).
        Returns the new gradients and a record of what was done."""
        names = sorted(k for k, g in grads.items() if _norm(g) > 0)
        info: Dict[str, Any] = {"providers": names}
        if len(names) < 2:
            return grads, info

        def dot(a: List[Optional[Tensor]], b: List[Optional[Tensor]]) -> float:
            tot = 0.0
            for x, y in zip(a, b):
                if x is not None and y is not None:
                    tot += float((x.double() * y.double()).sum())
            return tot

        orig = {k: grads[k] for k in names}
        sq = {k: dot(orig[k], orig[k]) for k in names}
        conflicts: List[str] = []
        out = {k: [None if t is None else t.clone() for t in orig[k]] for k in names}
        for i in names:
            for j in names:
                if i == j or sq[j] <= 0:
                    continue
                c = dot(out[i], orig[j])
                if c < 0:
                    conflicts.append(f"{i}|{j}")
                    f = c / sq[j]
                    out[i] = [x if (x is None or y is None) else x - f * y for x, y in zip(out[i], orig[j])]
                    if all(x is None for x in out[i]):
                        break
        norms = {k: _norm(out[k]) for k in names}
        tot = sum(norms.values())
        shares = {k: (v / tot if tot > 0 else 0.0) for k, v in norms.items()}
        scale = {k: 1.0 for k in names}
        nonzero = [k for k in names if norms[k] > 0]
        if len(nonzero) > 1:
            top = max(nonzero, key=lambda k: norms[k])
            rest = tot - norms[top]
            if shares[top] > self.settings.max_share and rest > 0:
                scale[top] = self.settings.max_share * rest / ((1.0 - self.settings.max_share) * norms[top])
                out[top] = [None if x is None else x * scale[top] for x in out[top]]
        tot2 = sum(norms[k] * scale[k] for k in names)
        info.update({"conflicts": conflicts, "norm_before": {k: math.sqrt(sq[k]) for k in names},
                     "norm_projected": norms, "share_projected": shares, "scale": scale,
                     "share_applied": {k: (norms[k] * scale[k] / tot2 if tot2 > 0 else 0.0) for k in names}})
        new = dict(grads)
        new.update(out)
        return new, info

    def _running_state(self) -> Dict[str, Any]:
        """Running statistics that a loss evaluated with gradients updates as a side effect: every model buffer
        (e.g. the world model's ``KindNormaliser`` loss scales) and the providers' ``heads.scaler`` (the real-valued
        target normaliser). A slow step computes the losses only for their adapter gradient; without restoring these,
        the held-out losses after the step were measured in shifted units, which G2-learn round 2 saw as world-model
        "degradations" of 1-8 % that no adapter change caused (DX round 2)."""
        bufs = {n: b.detach().clone() for n, b in self.model.named_buffers()}
        scalers = {}
        for p in self.providers:
            sc = getattr(getattr(p, "heads", None), "scaler", None)
            if sc is not None and hasattr(sc, "state") and hasattr(sc, "load_state") and id(sc) not in scalers:
                scalers[id(sc)] = (sc, sc.state())
        return {"buffers": bufs, "scalers": scalers}

    @torch.no_grad()
    def _restore_running_state(self, snap: Dict[str, Any]) -> List[str]:
        changed = []
        for n, b in self.model.named_buffers():
            old = snap["buffers"].get(n)
            if old is not None and old.shape == b.shape and not torch.equal(old.to(b.device), b):
                b.copy_(old.to(b.device))
                changed.append(n)
        for sc, st in snap["scalers"].values():
            if sc.state() != st:
                sc.load_state(st)
                changed.append(f"{type(sc).__name__}")
        return changed

    def _readers(self, validated: set, have: set) -> List[LossProvider]:
        return [p for p in self.providers
                if p.name in validated and p.name not in have and hasattr(p, "adapter_sensitivity_loss")]

    def _reader_fallback_records(self, p: LossProvider, max_units: int = 2) -> List[ExperienceRecord]:
        """One record of each of the newest ``max_units`` credit units holding a record ``p`` may be trained on (its
        ``eligible`` flag; for COCOA that requires a matured unit) - training data only."""
        st, units = self.store, self._units()
        head = int(st.head_seq()) if hasattr(st, "head_seq") else 0
        out: List[ExperienceRecord] = []
        seen: set = set()
        for since in (max(0, head - 512), 0):
            for r in sorted(st.iter_records(since_seq=since), key=lambda r: -int(r.seq or 0)):
                if not r.eligible.get(p.name, False):
                    continue
                u = units.unit_of(r) if units is not None else r.objective_id
                if u in seen:
                    continue
                seen.add(u)
                out.append(r)
                if len(out) >= max_units:
                    return out
            if out:
                return out
        return out

    def _reader_sensitivity(self, batch: DecisionBatch, params: Sequence[torch.nn.Parameter], validated: set,
                            have: set, deferred: Any = None) -> Dict[str, Any]:
        """Adapter gradients of judged providers that read the representation but do not train the adapters (they
        define ``adapter_sensitivity_loss``), evaluated in eval mode on their own training records only. With
        ``deferred`` (``slow_deferred_vjp``) each is a :class:`_LazyGrad`, checked once materialised."""
        out: Dict[str, Any] = {}
        model, st = self.model, self.store
        for p in self.providers:
            if p.name not in validated or p.name in have or not hasattr(p, "adapter_sensitivity_loss"):
                continue
            memo: Dict[str, bool] = {}

            def train_ok(exp_id: str, _name: str = p.name) -> bool:
                if exp_id not in memo:
                    r = st.get(exp_id)
                    memo[exp_id] = bool(r is not None and r.eligible.get(_name, False))
                return memo[exp_id]

            was = model.training
            model.eval()
            # eval mode on one reader's records: no recomputation needed, so the core's activation checkpointing is
            # off here. (Live run 8's "'NoneType' object is not a mapping" here was a Triton autotuner race between the
            # two GPUs' backward threads, fixed in nn.backbone.serialize_autotuner_runs; a reader that fails for any
            # reason is skipped and counted below.)
            cores = [m for m in model.modules() if type(m).__name__ == "ExperientialCore"]
            ck = [getattr(m, "activation_checkpoint", True) for m in cores]
            for m in cores:
                m.activation_checkpoint = False
            mark = deferred.mark() if deferred is not None else 0
            try:
                with torch.enable_grad():
                    loss = p.adapter_sensitivity_loss(model, batch, st, train_ok=train_ok, grad_last=self.settings.grad_last)
                    if loss is None or not loss.requires_grad or not math.isfinite(float(loss.detach())):
                        continue
                    if deferred is not None:
                        g = _lazy_grad(p.weight * loss, params, deferred.since(mark), retain_graph=False)
                    else:
                        g = list(torch.autograd.grad(p.weight * loss, params, allow_unused=True))
            except torch.OutOfMemoryError:            # this reader's protection is skipped (counted); the slow guard
                loss = None                           # still validates the step on held-out records
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.counters["reader_sensitivity_oom"] = self.counters.get("reader_sensitivity_oom", 0) + 1
                continue
            except Exception as ex:  # noqa: BLE001 - as an OOM: one reader's protection skipped, counted and named
                self.counters["reader_sensitivity_error"] = self.counters.get("reader_sensitivity_error", 0) + 1
                self.last_reader_error = f"{p.name}: {type(ex).__name__}: {ex}"[:200]
                continue
            finally:
                model.train(was)
                for m, v in zip(cores, ck):
                    m.activation_checkpoint = v
            if deferred is not None:
                if g.finite():
                    out[p.name] = g
            elif _norm(g) > 0 and all(x is None or bool(torch.isfinite(x).all()) for x in g):
                out[p.name] = g
        return out

    @torch.no_grad()
    def _project_update(self, params: Sequence[torch.nn.Parameter], before: Sequence[Tensor],
                        protect: Dict[str, List[Optional[Tensor]]], passes: int = 4) -> Dict[str, Any]:
        """Make the applied adapter update Delta first-order non-increasing for every provider whose loss reaches the
        adapters (A-GEM-style, Chaudhry et al. 2019, applied to the optimizer's update rather than to the gradient,
        since AdamW's per-coordinate scaling can turn a conflict-free gradient into an update that raises another
        loss): while <g_k, Delta> > 0 for some provider k, Delta <- Delta - (<g_k, Delta> / |g_k|^2) g_k (a few
        passes over the providers in name order). Records each provider's first-order change before and after."""
        delta = [p.detach() - b for p, b in zip(params, before)]

        def dot(g: List[Optional[Tensor]], d: List[Tensor]) -> float:     # per tensor: they may live on two devices
            return float(sum(float((x.double() * y.double()).sum()) for x, y in zip(g, d) if x is not None))

        sq = {k: dot(g, [x if x is not None else torch.zeros(()) for x in g]) for k, g in protect.items()}
        first = {k: dot(g, delta) for k, g in protect.items()}
        n_proj = 0
        for _ in range(passes):
            moved = False
            for k in sorted(protect):
                if sq[k] <= 0:
                    continue
                c = dot(protect[k], delta)
                if c > 1e-12 * math.sqrt(sq[k]) * max(_norm(delta), 1e-30):
                    f = c / sq[k]
                    delta = [d if g is None else d - f * g.to(d.dtype) for d, g in zip(delta, protect[k])]
                    moved, n_proj = True, n_proj + 1
            if not moved:
                break
        for p, b, d in zip(params, before, delta):
            p.copy_(b + d)
        after = {k: dot(g, delta) for k, g in protect.items()}
        return {"first_order_change_before": first, "first_order_change_after": after, "projections": n_proj,
                "norm_after": _norm(delta)}

    def _providers_with_training_data(self) -> List[str]:
        """Providers with at least one record they may be trained on (their ``eligible`` flag is True)."""
        out = []
        for p in self.providers:
            try:
                n = self.store.count(loss=p.name, provenance=self.settings.provenance)
            except TypeError:                     # stores without the provenance filter
                n = self.store.count(loss=p.name)
            if n:
                out.append(p.name)
        return out

    # ------------------------------------------------------------------------------------------ fast timescale
    def reset_fast(self, kind: Optional[str] = None) -> None:
        """New objective: task-specific fast beliefs return to the (current, learned) prior (spec 10.4)."""
        if self.fast_state is not None:
            prior = getattr(getattr(self.model, "exp", None), "fast_prior", None)
            self.fast_state.reset(kind, prior=prior) if kind is None else self.fast_state.reset(kind)

    def fast_update(self, phi: Tensor, y: Any, kind: str, *, exposure: Any = None, censored: Any = None,
                    exp_id: str = "", trigger: str = "outcome_observed") -> LearningUpdateRecord:
        """Immediate belief update on new evidence: no gradient, no persistent parameter changes."""
        if self.fast_state is None:
            raise RuntimeError("the model has no fast belief state")
        fp = self._fingerprint()
        with torch.no_grad():
            info = self.fast_state.update(phi.detach(), y, kind, exposure=exposure, censored=censored)
        if self._fingerprint() != fp:
            raise RuntimeError("a fast update modified persistent parameters")
        self.counters["fast"] += 1
        stats = {k: float(v) for k, v in info.items() if isinstance(v, (int, float, bool))}
        rec = LearningUpdateRecord(update_id=new_id("upd"), ts=self.clock.now(), trigger=trigger, timescale=TIMESCALE_FAST,
                                   losses={"surprise": stats.get("surprise", 0.0)}, param_groups=[],
                                   n_experiences=1 if exp_id else 0, exp_ids=[exp_id] if exp_id else [],
                                   model_version=self.model_version,
                                   notes=json.dumps({"kind": kind, "fast": stats}, sort_keys=True))
        self._log(rec)
        return rec

    # ------------------------------------------------------------------------------------------ updates
    def learn(self, plan: UpdatePlan) -> List[LearningUpdateRecord]:
        """Carry out ``plan``: frequent updates (and the slow adapter update whenever it falls due), or a slow update
        when the plan asks for one explicitly. Returns one record per update attempted."""
        t0 = time.perf_counter()
        out: List[LearningUpdateRecord] = []
        self._sync_optimizers()
        credit_changes: Dict[str, float] = {}
        evaluates = bool(getattr(self.credit, "evaluates_experiments", False))
        if evaluates:              # the caller's experiments reach the store before the held-out split is refreshed
            try:                   # never lets the copy fail a learning update (recorded, not silent)
                self.credit.record_experiments()
            except Exception as e:  # noqa: BLE001
                self.credit_selection = {"ran": False, "error": f"record_experiments: {type(e).__name__}: {e}"[:300]}
        if self.credit is not None and plan.exp_ids:
            up = self.credit.assign(plan.exp_ids, reason=plan.trigger)
            credit_changes = dict(up.changes)
            credit_changes["n_records_changed"] = float(len(up.exp_ids))
        self.refresh_eligibility(plan.exp_ids)
        if TIMESCALE_FREQUENT in plan.timescales:
            for i in range(max(1, plan.max_steps)):
                rec = self._frequent_update(plan, credit_changes if i == 0 else {})
                out.append(rec)
                applied = bool(rec.param_groups)
                if applied and self.counters["frequent"] % max(1, self.settings.adapter_every) == 0 \
                        and GROUP_ADAPTERS in self.optimizers and self._slow_due():
                    out.append(self._slow_update(plan, forced=False))
                if not applied or time.perf_counter() - t0 > plan.budget_s:
                    break
        if TIMESCALE_SLOW in plan.timescales:
            out.append(self._slow_update(plan, forced=True))
        if plan.exp_ids and hasattr(self.store, "pop_retrain"):
            self.store.pop_retrain(plan.exp_ids)
        if evaluates:              # RC-08: estimator selection on held-out randomised evidence (or why it did not run)
            try:
                ev = self.credit.evaluate_experiments()
                self.credit_selection = {"ran": ev.ran, "default": ev.default_after, "n_evidence": ev.n_evidence,
                                         "reason": ev.reason[:300]}
            except Exception as e:  # noqa: BLE001 — recorded (status + selection log), never silently dropped
                err = f"{type(e).__name__}: {e}"
                self.credit_selection = {"ran": False, "error": err[:300]}
                sel = getattr(self.credit, "selector", None)
                if sel is not None and hasattr(sel, "log_row"):
                    sel.log_row({"evaluation": None, "selection": None, "error": err, "ts": self.clock.now()})
        return out

    def _collect(self, providers: Sequence[LossProvider], batch: DecisionBatch, params: Sequence[torch.nn.Parameter],
                 deferred: Any = None, mark: int = 0,
                 ) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Any], Dict[str, int]]:
        """Loss, metrics and gradient (w.r.t. ``params``) of each provider on its eligible rows of ``batch``. With
        ``deferred`` (``slow_deferred_vjp``) each gradient is a :class:`_LazyGrad` over the embedding leaves recorded
        since ``mark`` (the batch's encoding and whatever a provider encodes itself)."""
        losses, metrics, grads, rows_used = {}, {}, {}, {}
        live = []
        for p in providers:
            if getattr(p, "uses_batch", True):
                rows = self._eligible_rows(batch.records, p.name)
                if not rows:
                    continue
                sub = take(batch, rows)
            else:                                    # e.g. retention: it reads its own anchors
                rows, sub = [], batch
            loss, m = p.loss(self.model, sub, self.store)
            metrics[p.name] = {k: float(v) for k, v in (m or {}).items()}
            rows_used[p.name] = len(rows)
            if loss is None or not loss.requires_grad:
                continue
            losses[p.name] = float(loss.detach())
            live.append((p, loss))
        for i, (p, loss) in enumerate(live):
            if deferred is not None:
                grads[p.name] = _lazy_grad(p.weight * loss, params, deferred.since(mark),
                                           retain_graph=i < len(live) - 1)
                continue
            grads[p.name] = list(torch.autograd.grad(p.weight * loss, params, retain_graph=i < len(live) - 1,
                                                     allow_unused=True))
        return losses, metrics, grads, rows_used

    def _collect_chunks(self, providers: Sequence[LossProvider], chunks: Sequence[Sequence[ExperienceRecord]],
                        params: Sequence[torch.nn.Parameter], deferred: Any = None
                        ) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Any], Dict[str, int]]:
        """``_collect`` over the records in chunks (``slow_micro_batch``): each provider's gradient is the row-weighted
        mean of its chunk gradients - exact for a loss that is a mean over rows, an estimate with the same direction
        for one that averages other counts (the world model's targets and transitions). Providers that read their own
        data instead of the batch (``uses_batch`` False) are evaluated once."""
        s, model = self.settings, self.model
        gsum: Dict[str, Any] = {}
        lsum: Dict[str, float] = {}
        msum: Dict[str, Dict[str, float]] = {}
        wsum: Dict[str, float] = {}
        rows_used: Dict[str, int] = {}
        by_name = {p.name: p for p in providers}
        for ci, chunk in enumerate(chunks):
            provs = list(providers) if ci == 0 else [p for p in providers if getattr(p, "uses_batch", True)]
            mark = deferred.mark() if deferred is not None else 0
            b = encode_with_adapter_grad(model, self.store, chunk, grad_last=s.grad_last, with_next=s.with_next)
            l, m, g, r = self._collect(provs, b, params, deferred=deferred, mark=mark)
            del b
            for name in set(l) | set(m):
                batched = getattr(by_name.get(name), "uses_batch", True)
                w = float(r.get(name, 0)) if batched else 1.0
                if w <= 0:
                    continue
                rows_used[name] = rows_used.get(name, 0) + int(r.get(name, 0))
                wsum[name] = wsum.get(name, 0.0) + w
                if name in l:
                    lsum[name] = lsum.get(name, 0.0) + w * l[name]
                for k, v in (m.get(name) or {}).items():
                    msum.setdefault(name, {})[k] = msum.get(name, {}).get(k, 0.0) + w * float(v)
                if name in g and isinstance(g[name], _LazyGrad):
                    gsum[name] = g[name].scaled(w) if name not in gsum else gsum[name].plus(g[name].scaled(w))
                elif name in g:
                    acc = gsum.setdefault(name, [None] * len(g[name]))
                    for j, x in enumerate(g[name]):
                        if x is not None:
                            acc[j] = w * x if acc[j] is None else acc[j] + w * x
        losses = {k: v / wsum[k] for k, v in lsum.items()}
        metrics = {k: {kk: vv / wsum[k] for kk, vv in d.items()} for k, d in msum.items()}
        grads = {k: (gs.scaled(1.0 / wsum[k]) if isinstance(gs, _LazyGrad)
                     else [None if x is None else x / wsum[k] for x in gs]) for k, gs in gsum.items()}
        return losses, metrics, grads, rows_used

    def _materialize(self, grads: Dict[str, Any], params: Sequence[torch.nn.Parameter]
                     ) -> Dict[str, List[Optional[Tensor]]]:
        """:class:`_LazyGrad` entries -> gradients w.r.t. ``params``: one ``embedding_vjp`` for all of them."""
        lazy = {k: v for k, v in grads.items() if isinstance(v, _LazyGrad)}
        if not lazy:
            return grads
        vj = self.model.embedding_vjp({k: v.cots for k, v in lazy.items()}, params)
        out = dict(grads)
        for k, v in lazy.items():
            out[k] = [b if a is None else (a if b is None else a + b.to(a.device)) for a, b in zip(v.direct, vj[k])]
        return out

    def _frequent_update(self, plan: UpdatePlan, credit_changes: Dict[str, float]) -> LearningUpdateRecord:
        s, model = self.settings, self.model
        providers = [p for p in self.providers if p.timescale == TIMESCALE_FREQUENT]
        rec = LearningUpdateRecord(update_id=new_id("upd"), ts=self.clock.now(), trigger=plan.trigger,
                                   timescale=TIMESCALE_FREQUENT, credit_changes=dict(credit_changes),
                                   model_version=self.model_version)
        notes: Dict[str, Any] = {}
        sampled = [p for p in providers if getattr(p, "uses_batch", True)]
        records, origin = self._sample(sampled, s.batch_size, plan.exp_ids) if sampled else ([], {})
        if sampled and not records:
            return self._skip(rec, notes, "no eligible experience")
        hash_before = self.group_hashes()
        probe_before = self.probe()
        exp_p, head_p = self._params(GROUP_EXPERIENTIAL), self._params(GROUP_HEADS)
        params = exp_p + head_p
        was = model.training
        model.train()
        try:
            if not sampled:                        # only self-sampling providers (e.g. lcl): no shared batch
                batch = None
            elif any(getattr(p, "needs_latents", True) for p in sampled):
                batch = encode_decisions(model, self.store, records, with_next=s.with_next)
            else:
                batch = records_only_batch(model, records)
            losses, metrics, grads, rows_used = self._collect(providers, batch, params)
        finally:
            model.train(was)
        if FAULT_HOOK is not None:
            FAULT_HOOK(TIMESCALE_FREQUENT, "after_backward")
        rec.losses, rec.n_experiences, rec.exp_ids = losses, len(records), [r.exp_id for r in records]
        notes.update({"strata": origin, "rows": rows_used, "metrics": metrics})
        if not grads:
            return self._skip(rec, notes, "no provider produced a loss")
        ne = len(exp_p)
        exp_norm = {k: _norm(g[:ne]) for k, g in grads.items()}
        head_norm = {k: _norm(g[ne:]) for k, g in grads.items()}
        tot = sum(exp_norm.values())
        shares = {k: (v / tot if tot > 0 else 0.0) for k, v in exp_norm.items()}
        scale = {k: 1.0 for k in grads}
        nonzero = [k for k, v in exp_norm.items() if v > 0]
        if len(nonzero) > 1:
            top = max(nonzero, key=lambda k: exp_norm[k])
            rest = tot - exp_norm[top]
            if shares[top] > s.max_share:
                scale[top] = s.max_share * rest / ((1.0 - s.max_share) * exp_norm[top])
        elif len(nonzero) == 1:
            notes["balance"] = "single provider reaches the experiential group"
        tot2 = sum(exp_norm[k] * scale[k] for k in grads)
        shares_after = {k: (exp_norm[k] * scale[k] / tot2 if tot2 > 0 else 0.0) for k in grads}
        notes.update({"experiential_share": shares, "experiential_share_applied": shares_after, "balance_scale": scale,
                      "experiential_grad_norm_by_loss": exp_norm, "heads_grad_norm_by_loss": head_norm})
        self.share_log.append(dict(shares_after))
        for j, p in enumerate(params):
            g = None
            for k, gs in grads.items():
                if gs[j] is not None:
                    part = gs[j] * scale[k] if j < ne else gs[j]
                    g = part if g is None else g + part
            p.grad = None if g is None else g.contiguous()     # an expanded gradient cannot be clipped in place
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params) or \
                any(not math.isfinite(v) for v in losses.values()):
            for p in params:
                p.grad = None
            return self._skip(rec, notes, "non-finite loss or gradient")
        before = [p.detach().clone() for p in params]
        for g, ps in ((GROUP_EXPERIENTIAL, exp_p), (GROUP_HEADS, head_p)):
            with_grad = [p for p in ps if p.grad is not None]
            rec.grad_norms[g] = float(torch.nn.utils.clip_grad_norm_(with_grad, self.clip[g])) if with_grad else 0.0
            if with_grad and g in self.optimizers:
                notes.setdefault("lr", {})[g] = self._set_lr(g)
                self.optimizers[g].step()
                self.sched_step[g] += 1
        for p in params:
            p.grad = None
        self.counters["frequent"] += 1
        self.trained_objectives.update(r.objective_id for r in records if r.objective_id)
        self.trained_units |= self._unit_ids(records)
        with torch.no_grad():
            rec.weight_delta = {g: _norm([p - b for p, b in zip(ps, bs)]) for g, ps, bs in
                                ((GROUP_EXPERIENTIAL, exp_p, before[:ne]), (GROUP_HEADS, head_p, before[ne:]))}
        del before
        return self._finish(rec, notes, hash_before, probe_before)

    #: after k reverted slow steps in a row the next one is attempted only after adapter_every * 2**min(k, cap) more
    #: frequent updates (live run 8, 2026-12-01: 11 steps of ~20 min each were reverted one after another)
    SLOW_REVERT_BACKOFF_CAP = 4

    def _slow_due(self) -> bool:
        k = int(self.slow_guard_state.get("consecutive_reverts", 0) or 0)
        if k <= 0:
            return True
        wait = max(1, int(self.settings.adapter_every)) * (2 ** min(k, self.SLOW_REVERT_BACKOFF_CAP))
        if self.counters["frequent"] - int(self.slow_guard_state.get("last_attempt_frequent", 0) or 0) >= wait:
            return True
        self.counters["slow_backoff"] = self.counters.get("slow_backoff", 0) + 1
        return False

    def _slow_update(self, plan: UpdatePlan, forced: bool) -> LearningUpdateRecord:
        """The slow adapter step; out of GPU memory it is skipped (recorded) instead of aborting the whole learning
        call - the frequent updates and LCL's steps of the same cycle still happen (live 2026-11-30: every cycle
        was lost while the slow step could not fit beside the 9B backbone)."""
        self.slow_guard_state["last_attempt_frequent"] = int(self.counters.get("frequent", 0))
        self._slow_t0 = time.perf_counter()
        bb = getattr(self.model, "backbone", None)
        self._slow_bb0 = dict(getattr(bb, "stats", {}) or {})
        self._slow_booked = False
        try:
            rec = self._slow_update_impl(plan, forced)
            if not self._slow_booked:              # an attempt that did not end in _finish / _skip
                try:
                    notes = json.loads(rec.notes) if rec.notes else {}
                except (TypeError, ValueError):
                    notes = {}
                if isinstance(notes, dict):
                    self._slow_bookkeeping(rec, notes)
                    rec.notes = json.dumps(notes, sort_keys=True, default=str)
            return rec
        except torch.OutOfMemoryError as e:
            for p in self._params(GROUP_ADAPTERS):
                p.grad = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.counters["slow_oom"] = self.counters.get("slow_oom", 0) + 1
            rec = LearningUpdateRecord(update_id=new_id("upd"), ts=self.clock.now(), timescale=TIMESCALE_SLOW,
                                       trigger=plan.trigger if forced else "slow adapter step",
                                       model_version=self.model_version)
            return self._skip(rec, {"forced": forced}, f"out of GPU memory: {str(e)[:160]}")
        finally:
            self._slow_t0 = None

    def _slow_bookkeeping(self, rec: LearningUpdateRecord, notes: Dict[str, Any]) -> None:
        """Revert streak (``_slow_due``), total duration and the backbone's work counters of a slow attempt, written
        into its notes before the record is logged (they were added after the log line before ACCEL, so the journal's
        rows never had total_s / consecutive_reverts)."""
        t0 = getattr(self, "_slow_t0", None)
        if t0 is None or rec.timescale != TIMESCALE_SLOW:
            return
        self._slow_booked = True
        g = notes.get("guard")
        if isinstance(g, dict) and g.get("reverted"):
            self.slow_guard_state["consecutive_reverts"] = int(
                self.slow_guard_state.get("consecutive_reverts", 0) or 0) + 1
        elif rec.param_groups:
            self.slow_guard_state["consecutive_reverts"] = 0
        notes["total_s"] = round(time.perf_counter() - t0, 1)
        notes["consecutive_reverts"] = int(self.slow_guard_state.get("consecutive_reverts", 0) or 0)
        bb = getattr(self.model, "backbone", None)
        st, st0 = dict(getattr(bb, "stats", {}) or {}), getattr(self, "_slow_bb0", {}) or {}
        notes["backbone_work"] = {k: round(float(v) - float(st0.get(k, 0) or 0), 3) for k, v in st.items()
                                  if isinstance(v, (int, float)) and float(v) != float(st0.get(k, 0) or 0)}

    def _slow_update_impl(self, plan: UpdatePlan, forced: bool) -> LearningUpdateRecord:
        s, model = self.settings, self.model
        rec = LearningUpdateRecord(update_id=new_id("upd"), ts=self.clock.now(), timescale=TIMESCALE_SLOW,
                                   trigger=plan.trigger if forced else f"{self.counters['frequent']} frequent updates "
                                   f"(adapter_every={s.adapter_every})", model_version=self.model_version)
        notes: Dict[str, Any] = {"forced": forced}
        timing: Dict[str, float] = {}
        notes["timing"] = timing
        _t = [time.perf_counter()]

        def lap(name: str) -> None:                   # phase durations (seconds) of this attempt
            now = time.perf_counter()
            timing[name] = round(timing.get(name, 0.0) + now - _t[0], 2)
            _t[0] = now

        params = self._params(GROUP_ADAPTERS)
        if not params or GROUP_ADAPTERS not in self.optimizers:
            return self._skip(rec, notes, "the model has no trainable semantic adapters")
        providers = [p for p in self.providers if getattr(p, "uses_batch", True)
                     and (p.timescale == TIMESCALE_SLOW or getattr(p, "adapter_grad", True))]
        records, origin = self._sample(providers, s.slow_batch_size) if providers else ([], {})
        lap("sample_s")
        if not records:
            return self._skip(rec, notes, "no eligible experience")
        val_before = self._validation_cells() if s.slow_guard else {}
        lap("validation_before_s")
        validated = {k[0] for k in val_before}
        if s.slow_guard and not validated:          # fail closed (G2L-4): nothing can show the step is safe
            return self._defer(rec, notes, "no provider has held-out validation records: the slow step is deferred "
                                           "until held-out evidence exists")
        hash_before = self.group_hashes()
        probe_before = self.probe()
        lap("hash_probe_before_s")
        was = model.training
        model.train()
        running = self._running_state()          # the slow step changes the adapters only (see _running_state)
        micro = max(0, int(getattr(s, "slow_micro_batch", 0) or 0))
        deferred_vjp = bool(s.slow_deferred_vjp) and hasattr(model, "deferred_embedding_grad")
        _tc0 = time.perf_counter()
        chunks = [list(records)] if micro <= 0 or len(records) <= micro else \
            [list(records[i:i + micro]) for i in range(0, len(records), micro)]
        try:
            with (model.deferred_embedding_grad() if deferred_vjp else contextlib.nullcontext()) as dfr:
                if len(chunks) == 1:
                    mark = dfr.mark() if dfr is not None else 0
                    batch = encode_with_adapter_grad(model, self.store, records, grad_last=s.grad_last,
                                                     with_next=s.with_next)
                    losses, metrics, grads, rows_used = self._collect(providers, batch, params, deferred=dfr,
                                                                      mark=mark)
                else:
                    batch = None
                    losses, metrics, grads, rows_used = self._collect_chunks(providers, chunks, params, deferred=dfr)
                    notes["micro_batches"] = [len(c) for c in chunks]
            lap("collect_core_s")
            if deferred_vjp:
                grads = self._materialize(grads, params)
                lap("collect_vjp_s")
        finally:
            model.train(was)
            notes["running_state_restored"] = self._restore_running_state(running)
        if FAULT_HOOK is not None:
            FAULT_HOOK(TIMESCALE_SLOW, "after_backward")
        notes["collect_s"] = round(time.perf_counter() - _tc0, 1)
        rec.losses, rec.n_experiences, rec.exp_ids = losses, len(records), [r.exp_id for r in records]
        notes.update({"strata": origin, "rows": rows_used, "metrics": metrics, "grad_last": s.grad_last,
                      "adapter_grad_norm_by_loss": {k: _norm(g) for k, g in grads.items()}})
        if not grads:
            return self._skip(rec, notes, "no provider produced a loss")
        if s.slow_guard:                            # a loss without held-out records of its own does not move adapters
            unvalidated = sorted(k for k, g in grads.items() if k not in validated and _norm(g) > 0)
            if unvalidated:
                notes["excluded_without_held_out"] = unvalidated
                grads = {k: g for k, g in grads.items() if k not in unvalidated}
            if unvalidated and not any(_norm(g) > 0 for g in grads.values()):
                return self._defer(rec, notes, f"no loss that reaches the adapters has held-out validation records "
                                               f"({', '.join(unvalidated)}): the slow step is deferred")
        protect = {k: g for k, g in grads.items() if _norm(g) > 0}      # the providers' own adapter gradients
        _tr0 = time.perf_counter()
        lap("combine_s")
        if s.slow_balance and s.slow_protect_readers:
            extra = self._reader_pass(batch, chunks, records, params, validated, set(protect), deferred_vjp, notes)
            if extra:
                notes["protected_readers"] = {k: _norm(g) for k, g in extra.items()}
                protect.update(extra)
        notes["readers_s"] = round(time.perf_counter() - _tr0, 1)
        lap("readers_s")
        if s.slow_balance:
            grads, notes["slow_balance"] = self._balance_adapter_grads(grads)
        for j, p in enumerate(params):
            g = None
            for gs in grads.values():
                if gs[j] is not None:
                    g = gs[j] if g is None else g + gs[j]
            p.grad = None if g is None else g.contiguous()
        if all(p.grad is None for p in params):
            return self._skip(rec, notes, "no loss reached the adapters")
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in params):
            for p in params:
                p.grad = None
            return self._skip(rec, notes, "non-finite adapter gradient")
        bb = getattr(model, "backbone", None)
        if bb is not None and hasattr(bb, "lora_parameters"):
            lora = {id(p) for p in bb.lora_parameters()}
            notes["adapter_grad_norm"] = {"lora": _norm([p.grad for p in params if id(p) in lora]),
                                          "bridge": _norm([p.grad for p in params if id(p) not in lora])}
        before = [p.detach().clone() for p in params]
        opt = self.optimizers[GROUP_ADAPTERS]
        opt_before = None
        if s.slow_guard and val_before:            # everything a rejected step must give back
            opt_before = ({p: ({k: (v.clone() if torch.is_tensor(v) else v) for k, v in opt.state[p].items()}
                               if p in opt.state else None) for pg in opt.param_groups for p in pg["params"]},
                          [pg["lr"] for pg in opt.param_groups], self.sched_step[GROUP_ADAPTERS])
        cache_handle = model.adapter_cache_state() \
            if (s.slow_cache_restore and s.slow_guard and val_before and hasattr(model, "adapter_cache_state")) else None
        lap("combine_s")
        with_grad = [p for p in params if p.grad is not None]
        rec.grad_norms[GROUP_ADAPTERS] = float(torch.nn.utils.clip_grad_norm_(with_grad, self.clip[GROUP_ADAPTERS]))
        notes.setdefault("lr", {})[GROUP_ADAPTERS] = self._set_lr(GROUP_ADAPTERS)
        notes["step_scale"] = float(self.slow_guard_state.get("step_scale", 1.0))
        if s.slow_update_rule == "adamw":
            opt.step()
        elif s.slow_update_rule == "gradient_trust":
            notes["update_rule"] = self._gradient_trust_step(opt)
        else:
            raise ValueError(f"unknown slow_update_rule {s.slow_update_rule!r} (adamw | gradient_trust)")
        self.sched_step[GROUP_ADAPTERS] += 1
        for p in params:
            p.grad = None
        lap("step_s")
        if s.slow_balance and len(protect) > 1:    # the update itself, not only its gradient (AdamW rescales per
            notes["update_projection"] = self._project_update(params, before, protect)   # coordinate)
        if hasattr(model, "mark_adapters_updated"):
            model.mark_adapters_updated()
        with torch.no_grad():
            rec.weight_delta = {GROUP_ADAPTERS: _norm([p - b for p, b in zip(params, before)])}
            if bb is not None and hasattr(bb, "lora_parameters"):
                notes["adapter_delta_norm"] = {
                    "lora": _norm([p - b for p, b in zip(params, before) if id(p) in lora]),
                    "bridge": _norm([p - b for p, b in zip(params, before) if id(p) not in lora])}
        lap("project_s")
        reverted = False
        if s.slow_guard and val_before:
            unjudged = sorted(set(self._providers_with_training_data()) - validated)
            verdict = self._guard_verdict(val_before, self._validation_cells(), unjudged)
            lap("validation_after_s")
            if verdict is None:                    # cannot happen with val_before non-empty; never keep unjudged
                verdict = {"accepted": False, "reasons": ["no held-out verdict could be formed"], "rule": "per_provider"}
            if verdict is not None:
                notes["guard"] = verdict
                if verdict["accepted"]:
                    by = verdict.get("by_provider") or {}
                    dp = dict(self.slow_guard_state.get("drift_by_provider") or {})
                    dp.update({k: v["drift_after"] for k, v in by.items()})
                    self.slow_guard_state["drift_by_provider"] = dp
                    self.slow_guard_state["drift"] = max(dp.values(), default=0.0)
                    self.slow_guard_state["accepted"] = int(self.slow_guard_state.get("accepted", 0)) + 1
                    self.slow_guard_state["step_scale"] = min(1.0, float(self.slow_guard_state.get("step_scale", 1.0))
                                                              * s.slow_recover)
                else:                              # undo the step completely
                    with torch.no_grad():
                        for p, b in zip(params, before):
                            p.copy_(b)
                    state, lrs, step = opt_before
                    for p, st_p in state.items():
                        if st_p is None:
                            opt.state.pop(p, None)
                        else:
                            opt.state[p] = st_p
                    for pg, lr in zip(opt.param_groups, lrs):
                        pg["lr"] = lr
                    self.sched_step[GROUP_ADAPTERS] = step
                    if cache_handle is not None:
                        notes["embedding_cache_restored"] = bool(model.restore_adapter_cache_state(cache_handle))
                    elif hasattr(model, "mark_adapters_updated"):
                        model.mark_adapters_updated()
                    self.counters["slow_reverted"] += 1
                    self.slow_guard_state["rejected"] = int(self.slow_guard_state.get("rejected", 0)) + 1
                    self.slow_guard_state["step_scale"] = max(s.slow_backoff_min, float(
                        self.slow_guard_state.get("step_scale", 1.0)) * s.slow_backoff)
                    notes["guard"]["reverted"] = True
                    rec.weight_delta = {GROUP_ADAPTERS: 0.0}
                    reverted = True
                    lap("revert_s")
        del before, cache_handle
        if not reverted:
            self.counters["slow"] += 1
            self.trained_objectives.update(r.objective_id for r in records if r.objective_id)
            self.trained_units |= self._unit_ids(records)
        out = self._finish(rec, notes, hash_before, probe_before, timing=timing, lap=lap)
        return out

    @torch.no_grad()
    def _gradient_trust_step(self, opt: torch.optim.Optimizer) -> Dict[str, Any]:
        """``slow_update_rule = "gradient_trust"`` (research): p <- p (1 - lr wd) - rho g / |g| over the parameters with
        a gradient, rho = lr * sqrt(n) (AdamW's step norm from empty state, whose every coordinate moves by lr)."""
        ps = [(p, pg) for pg in opt.param_groups for p in pg["params"] if p.grad is not None]
        n = sum(int(p.grad.numel()) for p, _ in ps)
        gn = math.sqrt(sum(float(p.grad.detach().double().pow(2).sum()) for p, _ in ps)) if ps else 0.0
        lr = float(opt.param_groups[0]["lr"]) if opt.param_groups else 0.0
        rho = lr * math.sqrt(max(n, 1))
        if gn <= 0 or not math.isfinite(gn):
            return {"rule": "gradient_trust", "skipped": "zero or non-finite gradient"}
        for p, pg in ps:
            if pg.get("weight_decay", 0.0):
                p.mul_(1.0 - float(pg["lr"]) * float(pg["weight_decay"]))
            p.add_(p.grad.to(p.dtype), alpha=-rho / gn)
        return {"rule": "gradient_trust", "trust_norm": rho, "grad_norm": gn, "n": n}

    def _reader_pass(self, batch: Optional[DecisionBatch], chunks: Sequence[Sequence[ExperienceRecord]],
                     records: Sequence[ExperienceRecord], params: Sequence[torch.nn.Parameter], validated: set,
                     have: set, deferred_vjp: bool, notes: Dict[str, Any]) -> Dict[str, List[Optional[Tensor]]]:
        """The readers' adapter sensitivity of one slow step (see :meth:`_reader_sensitivity`): on the step's batch,
        or micro-batched, each chunk's sensitivity weighted by its share of the records. ``slow_reader_dedup``: no
        chunk is re-encoded with an adapter graph when every reader reads records only, and chunks with the same
        ``sensitivity_key`` are evaluated once with their summed weight (the same function of the same inputs)."""
        s, model = self.settings, self.model
        readers = self._readers(validated, have)
        if not readers:
            return {}
        dctx = model.deferred_embedding_grad if deferred_vjp else None
        out: Dict[str, Any] = {}
        if batch is not None:
            with (dctx() if dctx else contextlib.nullcontext()) as dfr:
                out = self._reader_sensitivity(batch, params, validated, have, deferred=dfr)
        else:
            groups: List[Tuple[Sequence[ExperienceRecord], float]] = []
            records_only = bool(s.slow_reader_dedup) and all(
                getattr(p, "sensitivity_reads_records_only", False) for p in readers)
            keyed = records_only and all(hasattr(p, "sensitivity_key") for p in readers)
            index: Dict[Any, int] = {}
            for c in chunks:
                w = len(c) / max(1, len(records))
                if keyed:
                    rb = records_only_batch(model, c)
                    key = tuple(p.sensitivity_key(rb) for p in readers)
                    if key in index:
                        groups[index[key]] = (groups[index[key]][0], groups[index[key]][1] + w)
                        continue
                    index[key] = len(groups)
                groups.append((c, w))
            if keyed:
                notes["reader_chunks_evaluated"] = len(groups)
            with (dctx() if dctx else contextlib.nullcontext()) as dfr:
                for c, w in groups:
                    if records_only:
                        cb = records_only_batch(model, c)
                    else:
                        cb = encode_with_adapter_grad(model, self.store, c, grad_last=s.grad_last,
                                                      with_next=s.with_next)
                    for k, gs in self._reader_sensitivity(cb, params, validated, have, deferred=dfr).items():
                        if isinstance(gs, _LazyGrad):
                            out[k] = gs.scaled(w) if k not in out else out[k].plus(gs.scaled(w))
                            continue
                        acc = out.setdefault(k, [None] * len(gs))
                        for j, g in enumerate(gs):
                            if g is not None:
                                acc[j] = w * g if acc[j] is None else acc[j] + w * g
                    del cb
        if s.slow_reader_fallback:
            missing = [p for p in readers if p.name not in out]
            for p in missing:
                fb = self._reader_fallback_records(p)
                if not fb:
                    continue
                with (dctx() if dctx else contextlib.nullcontext()) as dfr:
                    got = self._reader_sensitivity(records_only_batch(model, fb), params, validated,
                                                   have | {q.name for q in readers if q is not p}, deferred=dfr)
                if p.name in got:
                    out[p.name] = got[p.name]
                    notes.setdefault("reader_fallback", {})[p.name] = [r.exp_id for r in fb]
        if deferred_vjp and out:
            try:
                out = self._materialize(out, params)
            except torch.OutOfMemoryError:            # as an OOM inside one reader: the protection is skipped
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.counters["reader_sensitivity_oom"] = self.counters.get("reader_sensitivity_oom", 0) + 1
                return {}
            out = {k: g for k, g in out.items()
                   if _norm(g) > 0 and all(x is None or bool(torch.isfinite(x).all()) for x in g)}
        return out

    # ------------------------------------------------------------------------------------------ records
    def _defer(self, rec: LearningUpdateRecord, notes: Dict[str, Any], why: str) -> LearningUpdateRecord:
        """A slow step the guard cannot judge is not taken (it is attempted again when the next one falls due)."""
        self.counters["slow_deferred"] = self.counters.get("slow_deferred", 0) + 1
        self.slow_guard_state["deferred"] = int(self.slow_guard_state.get("deferred", 0)) + 1
        notes["guard"] = None
        notes["deferred"] = True
        return self._skip(rec, notes, why)

    def _skip(self, rec: LearningUpdateRecord, notes: Dict[str, Any], why: str) -> LearningUpdateRecord:
        self.counters["skipped"] += 1
        notes["skipped"] = why
        self._slow_bookkeeping(rec, notes)
        rec.notes = json.dumps(notes, sort_keys=True, default=str)
        self._log(rec)
        return rec

    def _finish(self, rec: LearningUpdateRecord, notes: Dict[str, Any], hash_before: Dict[str, str],
                probe_before: Dict[str, Tensor], timing: Optional[Dict[str, float]] = None,
                lap: Optional[Callable[[str], None]] = None) -> LearningUpdateRecord:
        hash_after = self.group_hashes()
        rec.hash_before = {g: h for g, h in hash_before.items() if g != GROUP_BACKBONE_FROZEN}
        rec.hash_after = {g: h for g, h in hash_after.items() if g != GROUP_BACKBONE_FROZEN}
        rec.param_groups = [g for g in rec.hash_after if rec.hash_before.get(g) != rec.hash_after[g]]
        if GROUP_REWARD in rec.param_groups:
            raise RuntimeError("a continual-learner update changed the reward parameters")
        rec.prediction_change = self._probe_change(probe_before, self.probe())
        if lap is not None:
            lap("hash_probe_after_s")
        changed = rec.prediction_change.get("max_abs", 0.0) > self.settings.probe_tol
        notes["behaviour_changed"] = changed
        if rec.param_groups and not changed:
            notes["flag"] = "weights changed but probe predictions and action probabilities did not"
        rec.model_version = self.model_version
        self._slow_bookkeeping(rec, notes)
        rec.notes = json.dumps(notes, sort_keys=True, default=str)
        self._log(rec)
        return rec

    def _log(self, rec: LearningUpdateRecord) -> None:
        self.history.append(rec)
        if len(self.history) > 2048:
            del self.history[:1024]
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            with open(self.log_path, "a") as fh:
                fh.write(rec.to_json() + "\n")

    # ------------------------------------------------------------------------------------------ state
    def state_dict(self) -> Dict[str, Any]:
        """Schedules and counters (JSON-native). Weights, optimizer and RNG states are captured by
        ``credit.checkpoint.capture_learner``."""
        return {"version": 1, "counters": dict(self.counters), "sched_step": dict(self.sched_step),
                "probe_ids": list(self.probe_ids), "elig_seq": dict(self.elig_seq),
                "trained_objectives": sorted(self.trained_objectives), "slow_guard": dict(self.slow_guard_state),
                "trained_units": sorted(self.trained_units), "segment_split_from_seq": self.segment_split_from_seq,
                "settings": dataclasses.asdict(self.settings), "lr": dict(self.lr), "clip": dict(self.clip),
                "providers": [p.name for p in self.providers], "model_version": self.model_version}

    def load_state_dict(self, st: Dict[str, Any]) -> Dict[str, Any]:
        self.counters.update(st.get("counters", {}))
        self.sched_step.update(st.get("sched_step", {}))
        self.probe_ids = list(st.get("probe_ids", []))
        self.elig_seq = dict(st.get("elig_seq", {}))
        self.trained_objectives = set(st.get("trained_objectives", []))
        # CR: a checkpoint written before segment units had none: its objectives' units are counted as trained on
        self.trained_units = set(st.get("trained_units", [])) | set(self.trained_objectives)
        if st.get("segment_split_from_seq") is not None:
            self.segment_split_from_seq = int(st["segment_split_from_seq"])
        if "trained_units" not in st and self.settings.val_split == "segment":
            self._segment_switch()
            self._mark_pre_switch_trained()
        self.slow_guard_state = dict(st.get("slow_guard", {})) or self._fresh_guard_state()
        self._probe_cache, self._hash_cache = (None, {}), (None, {})
        saved = st.get("providers", [])
        mine = [p.name for p in self.providers]
        return {"providers_missing": [n for n in saved if n not in mine],
                "providers_new": [n for n in mine if n not in saved]}

    def status(self) -> Dict[str, Any]:
        last = self.history[-1] if self.history else None
        return {"counters": dict(self.counters), "model_version": self.model_version, "trigger": dict(self.trigger_state),
                "credit_selection": dict(self.credit_selection),
                "providers": [{"name": p.name, "timescale": p.timescale, "weight": p.weight} for p in self.providers],
                "last_update": None if last is None else {"timescale": last.timescale, "trigger": last.trigger,
                                                          "param_groups": last.param_groups, "losses": last.losses},
                "lr": {g: self.lr[g] * self.lr_factor(self.sched_step[g]) for g in self.optimizers}}
