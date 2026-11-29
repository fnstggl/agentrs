"""cam_live.predict.consequence — history-dependent consequences of an action (EU, operator investigations 3-5).

Why. CAM's registered execution prediction (``action.succeeded``: world-model Bernoulli + the fast layer's shared
logit) was worse than chance on its own live and staging records (AUC 0.27-0.51 in 9 of 11 stores with both
classes), while one-line rules over the objective's history reach 0.83-0.92 (``docs/EU.md`` §A). The prediction's
variance was a single decision-level logit (sd 0.29-0.46, the same for every candidate) that moved with every
outcome - a momentum statistic, anti-predictive where success causes refusal (rate limits) and failures are followed
by a switch; the candidate-specific part was 0.03-0.13 logits. Nothing in the learned path read "what happened the
last times I did something like this".

What. :class:`ConsequenceHead` predicts, for every candidate, from its decision latent ``z`` and an action-conditioned
read of the window (:class:`cam_live.nn.readout.ActionHistoryReadout`):

    class    p(ok | refused | failed | other)      the execution outcome (refused = denied by the runtime /
                                                    authorization layer, e.g. a rate limit or a permission scope;
                                                    failed = executed and failed; other = timeout / cancelled)
    novelty  p(the result is new)                   the result's identity (:func:`result_identity`) was not
                                                    returned by any earlier execution in the objective

Both targets are observed for every executed decision (needs_approval is skipped until it executes), need no
verifier, and depend on the history by construction (an identical action repeats an identical result; a write
inside a refusal's window is refused again). A bootstrapped ensemble (``n_members``) gives the epistemic spread.
:class:`ConsequenceLoss` trains it in the continual learner (frequent timescale, section ``consequence``, off by
default). With ``exec_source`` the head's p(ok) becomes the registered ``action.succeeded`` prediction (and so the
input of the CB2 execution residual, which earns its weight on observed execution outcomes through the existing
LCB gate).
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..contracts import ActionSpec, ExperienceRecord, ExperienceStore, ResultStatus
from .world import EnsembleLinear, _EnsembleMLP, bootstrap_weights

HEAD_CONSEQUENCE = "predict_consequence"
SECTION = "consequence"
CLASSES: Tuple[str, ...] = ("ok", "refused", "failed", "other")
C_OK, C_REFUSED, C_FAILED, C_OTHER = range(4)
F64 = torch.float64


@dataclasses.dataclass
class ConsequenceConfig:
    """Section ``consequence`` of the configuration (all off by default)."""
    enabled: bool = False
    readout: bool = True            # the action-conditioned history readout (False: from z alone)
    # defaults = the configuration measured held out on CAM's live stores (docs/EU.md section B): a linear read-out
    # of what the matched earlier items WERE (kind and age), no hidden layer; the larger variants memorised the stores
    hidden: int = 0                 # 0: linear read-out per member; > 0: an MLP of that width
    n_members: int = 3
    n_heads: int = 8
    d_head: int = 8
    sim_init: float = 4.0           # sharpness of the content match, head 1 .. sim_max for the last head
    sim_max: float = 64.0
    sim_temp: float = 1.0           # multiplies every head's content-match sharpness (sim_init .. sim_max): the cosine
                                    # geometry is the backbone's (same-operation cosines 0.97 +- 0.04 on Qwen3-4B,
                                    # 0.93 +- 0.08 on Ornith-1.5-9B), so it is fitted per backbone on the inner
                                    # validation split of a replay (docs/EU.md section 8), not tied to one backbone
    recency_max: float = 2.0        # initial recency per log-second of the broadest head (0 for the sharpest)
    values: str = "kind"            # readout values: "kind" (item kind and age only), "event" (the token without its
                                    # text content: kind, trust, exact quantities, time gap) or "full" (core output +
                                    # input token)
    head_input: str = "z"           # what the head reads beside the readout: "z" (decision latent, incl. the belief)
                                    # or "action" (the candidate's action encoding only)
    z_dropout: float = 0.0          # dropout on that input while training
    weight: float = 0.5             # provider weight in the continual learner
    class_weight: float = 1.0
    novelty_weight: float = 1.0
    exec_source: bool = False       # the registered action.succeeded prediction is this head's p(ok)
    record_cut: int = 0             # > 0: also record the predictions from the window cut to goal / tools + newest n
    collapse_weight: float = 0.0    # VICReg variance + covariance on the batch's latents (0: off)
    collapse_on: str = "z"          # which latents: "z" (decision latents of the executed actions) or "b" (beliefs)
    # per-decision head refresh (section 6 of the amendment 2026-11-29c; ConsequenceRefresher; 0 steps = off)
    refresh_steps: int = 0          # head-only steps after every executed decision
    refresh_lr: float = 2e-4
    refresh_batch: int = 16         # the newest record + recent records of the objective + retention replay
    refresh_retain: float = 0.25    # share of the batch drawn from other objectives' records (retention replay)
    refresh_val: int = 24           # held-out records (the learner's validation split) the guard scores
    refresh_tol: float = 0.02       # revert a refresh that raises the held-out NLL by more than this (nats)
    seed: int = 0

    @classmethod
    def from_cfg(cls, cfg: Any) -> "ConsequenceConfig":
        sec = {} if cfg is None or not hasattr(cfg, "section") else dict(cfg.section(SECTION) or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(sec) - known)
        if unknown:
            raise KeyError(f"unknown keys in the '{SECTION}' configuration section: {unknown}")
        if cfg is not None and hasattr(cfg, "seed"):
            sec.setdefault("seed", int(cfg.seed))
        if cfg is not None and getattr(getattr(cfg, "core", None), "d_model", 1024) < 128:
            sec.setdefault("hidden", 64)
            sec.setdefault("n_heads", 2)
            sec.setdefault("d_head", 16)
        return cls(**sec)


def outcome_class(status: str) -> Optional[int]:
    """Index into :data:`CLASSES`; None for a result that has not executed yet (awaiting approval)."""
    s = str(status)
    if s == ResultStatus.NEEDS_APPROVAL:
        return None
    if s == ResultStatus.OK:
        return C_OK
    if s == ResultStatus.DENIED:
        return C_REFUSED
    if s == ResultStatus.FAILED:
        return C_FAILED
    return C_OTHER


def result_identity(result: Any) -> str:
    """The identity of what an execution produced: the agent's result signature (status, failure class and detail,
    observation texts and quantities with volatile parts removed), so learned and count-based novelty agree."""
    from ..agent import CamLiveAgent                       # lazy: agent imports predict
    return CamLiveAgent.result_signature(result)


# ---------------------------------------------------------------------------------------------------------------
class ConsequenceOutput:
    """Per-member logits: ``cls`` [M, ..., 4] and ``novel`` [M, ...]."""

    def __init__(self, cls: Tensor, novel: Tensor):
        self.cls, self.novel = cls, novel

    @property
    def n_members(self) -> int:
        return int(self.cls.shape[0])

    def class_probs(self) -> Tensor:
        """[..., 4] mixture over members."""
        return torch.softmax(self.cls.to(F64), -1).mean(0)

    def p_ok(self) -> Tensor:
        return self.class_probs()[..., C_OK]

    def p_ok_members(self) -> Tensor:
        return torch.softmax(self.cls.to(F64), -1)[..., C_OK]

    def p_new(self) -> Tensor:
        return torch.sigmoid(self.novel.to(F64)).mean(0)

    def p_new_members(self) -> Tensor:
        return torch.sigmoid(self.novel.to(F64))


class ConsequenceHead(nn.Module):
    """``forward(z [B, N, D], r [B, N, D] | None) -> ConsequenceOutput``; :meth:`read` computes ``r``."""

    def __init__(self, d_model: int, cfg: ConsequenceConfig):
        super().__init__()
        from ..nn.readout import ActionHistoryReadout
        self.cfg = cfg
        self.d_model = int(d_model)
        self.readout = ActionHistoryReadout(d_model, cfg.n_heads, cfg.d_head, cfg.sim_init * cfg.sim_temp,
                                            sim_max=cfg.sim_max * cfg.sim_temp,
                                            recency_max=cfg.recency_max, values=cfg.values) if cfg.readout else None
        if cfg.head_input not in ("z", "action"):
            raise ValueError("head_input must be 'z' or 'action'")
        d_in = d_model * (2 if cfg.readout else 1)
        self.norm_z = nn.LayerNorm(d_model)
        self.norm_r = nn.LayerNorm(d_model) if cfg.readout else None
        g = torch.Generator().manual_seed(int(cfg.seed) + 6_000_011)
        self.n_members = int(cfg.n_members)
        if cfg.hidden > 0:
            self.inp = nn.Linear(d_in, cfg.hidden)
            self.norm = nn.LayerNorm(cfg.hidden)
            self.members = _EnsembleMLP(self.n_members, cfg.hidden, cfg.hidden, len(CLASSES) + 1,
                                        out_std=0.1 / math.sqrt(cfg.hidden), generator=g)
        else:                                   # hidden 0: a linear read-out per member (low capacity)
            self.inp = self.norm = None
            self.members = EnsembleLinear(self.n_members, d_in, len(CLASSES) + 1, std=0.1 / math.sqrt(d_in),
                                          generator=g)
        #: calibration temperatures of the class logits and the novelty logit (fitted on held-out records by
        #: :func:`fit_temperature`; 1 = uncalibrated). A buffer: no gradient step moves it.
        self.register_buffer("temp", torch.ones(2))

    def forward(self, z: Tensor, r: Optional[Tensor] = None) -> ConsequenceOutput:
        parts = [F.dropout(self.norm_z(z.float()), self.cfg.z_dropout, self.training)]
        if self.readout is not None:
            parts.append(self.norm_r(r.float()) if r is not None else torch.zeros_like(parts[0]))
        x = torch.cat(parts, -1)
        if self.inp is not None:
            x = F.silu(self.norm(self.inp(x)))
        o = self.members(x.unsqueeze(0).expand((self.n_members,) + x.shape))
        t = self.temp.to(o.dtype).clamp_min(1e-2)
        return ConsequenceOutput(o[..., :len(CLASSES)] / t[0], o[..., len(CLASSES)] / t[1])

    def first_input(self, z: Tensor, e_a: Tensor) -> Tensor:
        """What :meth:`forward` reads beside the readout (``head_input``): the decision latent or the action encoding."""
        return z if self.cfg.head_input == "z" else e_a

    def read(self, model: Any, tokens: Any, h: Tensor, actions: Sequence[Sequence[ActionSpec]], e_a: Tensor,
             now: Tensor) -> Optional[Tensor]:
        """[B, N, D] history readout of every candidate (None without a readout)."""
        if self.readout is None:
            return None
        from ..nn.readout import window_inputs
        w = window_inputs(model, tokens, now.to(h.device))
        c_a, _ = model.action_content(actions)
        return self.readout(c_a, e_a, w["c"], h, w["x"], w["pad"], w["dt"], w["kind_ids"])


def ensure_consequence_head(model: Any, cfg: Optional[ConsequenceConfig] = None) -> ConsequenceHead:
    """The model's consequence head, registered (group heads) on first use; also makes the model keep the content
    channel of its token batches (the readout matches candidates to items by content). A checkpoint without the
    head reports its weights missing in the non-strict restore and it starts from its seeded initialisation."""
    cfg = cfg or ConsequenceConfig.from_cfg(getattr(model, "cfg", None))
    if cfg.readout:
        model.keep_content = True
    try:
        return model.head(HEAD_CONSEQUENCE)
    except (KeyError, AttributeError):
        pass
    from ..nn.api import GROUP_HEADS
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6_000_011 + int(cfg.seed))
        head = ConsequenceHead(model.d_model, cfg)
    return model.register_head(HEAD_CONSEQUENCE, head, GROUP_HEADS)


# ---------------------------------------------------------------------------------------------------------------
class NoveltyLabels:
    """``novel(record)``: 1.0 when the record's result identity was not returned by any earlier executed record of
    its objective (``record.decision.ts`` order), 0.0 when it was, None without an executed result. Kept per
    objective and rebuilt from the store when a record is not covered yet."""

    def __init__(self) -> None:
        self._obj: Dict[Any, Dict[str, Optional[float]]] = {}

    def _build(self, store: ExperienceStore, objective_id: str) -> Dict[str, Optional[float]]:
        recs = [r for r in store.iter_records(objective_id=objective_id) if r.result is not None]
        recs.sort(key=lambda r: (float(r.decision.ts), r.exp_id))
        seen: set = set()
        out: Dict[str, Optional[float]] = {}
        for r in recs:
            if outcome_class(r.result.status) is None:
                out[r.exp_id] = None
                continue
            sig = result_identity(r.result)
            out[r.exp_id] = 0.0 if sig in seen else 1.0
            seen.add(sig)
        return out

    def __call__(self, store: ExperienceStore, record: ExperienceRecord) -> Optional[float]:
        key = (id(store), record.objective_id)       # per store: replays mix stores whose ids repeat
        tab = self._obj.get(key)
        if tab is None or record.exp_id not in tab:
            tab = self._build(store, record.objective_id)
            self._obj[key] = tab
        return tab.get(record.exp_id)


def consequence_forward(model: Any, head: ConsequenceHead, store: ExperienceStore,
                        records: Sequence[ExperienceRecord], *, return_z: bool = False, core_grad: bool = True) -> Any:
    """The head's output for the executed action of each record from the record's own decision context (one
    encoding, with gradient unless ``core_grad`` is False: then only the head's own computation has a graph)."""
    contexts = [store.items(r.context_item_refs) for r in records]
    with torch.set_grad_enabled(core_grad and torch.is_grad_enabled()):
        tokens = model.tokenize(contexts)
        out = model.core_forward(tokens, None)
        acts = [[r.decision.chosen] for r in records]
        e_a, _ = model.encode_actions(acts)
        e_g = model.encode_goals([r.goal_text for r in records])
        z = model.decision_latent(out.b, e_a, e_g)
    now = torch.tensor([float(r.decision.ts) for r in records], dtype=F64)
    r_a = head.read(model, tokens, out.h, acts, e_a, now)
    o = head(head.first_input(z, e_a), r_a)
    return (o, z[:, 0], out.b) if return_z else o


def consequence_nll(out: ConsequenceOutput, y_cls: Tensor, m_cls: Tensor, y_new: Tensor, m_new: Tensor,
                    member_weights: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
    """(class NLL, novelty NLL) per member and row [M, B] (0 where masked); ``out`` has N = 1."""
    cls = out.cls[:, :, 0].to(F64)                                         # [M, B, 4]
    nov = out.novel[:, :, 0].to(F64)                                       # [M, B]
    yc = y_cls.clamp_min(0).long()
    l_c = -torch.log_softmax(cls, -1).gather(-1, yc[None, :, None].expand(cls.shape[0], -1, 1)).squeeze(-1)
    l_n = F.binary_cross_entropy_with_logits(nov, y_new.to(F64)[None].expand_as(nov), reduction="none")
    l_c = torch.where(m_cls[None], l_c, torch.zeros_like(l_c))
    l_n = torch.where(m_new[None], l_n, torch.zeros_like(l_n))
    if member_weights is not None:
        l_c, l_n = l_c * member_weights, l_n * member_weights
    return l_c, l_n


class ConsequenceLoss:
    """Loss provider (frequent timescale): class NLL + novelty NLL of every executed decision, bootstrap weights per
    member, normalised by its own magnitude like the other prediction providers."""
    name = "consequence"
    weight = 0.5
    batch_kwargs: Dict[str, Any] = {"with_next": False, "with_grad_semantic": False}

    def __init__(self, heads: Any, cfg: ConsequenceConfig, model: Any = None,
                 allowed_provenance: Optional[Sequence[str]] = None):
        from ..learning_api import TIMESCALE_FREQUENT
        self.timescale = TIMESCALE_FREQUENT
        self.heads, self.cfg = heads, cfg
        self.weight = float(cfg.weight)
        self.allowed_provenance = tuple(allowed_provenance or heads.cfg.allowed_provenance)
        self.labels = NoveltyLabels()

    def eligible(self, record: ExperienceRecord) -> bool:
        return record.provenance in self.allowed_provenance and record.result is not None and \
            outcome_class(record.result.status) is not None

    def targets(self, store: ExperienceStore, recs: Sequence[ExperienceRecord]
                ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        yc, mc, yn, mn = [], [], [], []
        for r in recs:
            c = outcome_class(r.result.status) if r.result is not None else None
            yc.append(-1 if c is None else c)
            mc.append(c is not None)
            n = self.labels(store, r) if c is not None else None
            yn.append(0.0 if n is None else n)
            mn.append(n is not None)
        return (torch.tensor(yc), torch.tensor(mc), torch.tensor(yn, dtype=F64), torch.tensor(mn))

    def loss(self, model: Any, batch: Any, store: ExperienceStore) -> Tuple[Optional[Tensor], Dict[str, float]]:
        recs = [r for r in batch.records if self.eligible(r)]
        if not recs:
            return None, {"consequence_n": 0.0}
        head = ensure_consequence_head(model, self.cfg)
        yc, mc, yn, mn = self.targets(store, recs)
        out, z, b = consequence_forward(model, head, store, recs, return_z=True)
        dev = out.cls.device
        w = bootstrap_weights([r.exp_id for r in recs], head.n_members, 31).to(dev, F64)
        l_c, l_n = consequence_nll(out, yc.to(dev), mc.to(dev), yn.to(dev), mn.to(dev), w)
        den_c = (w * mc.to(dev)[None]).sum().clamp_min(1e-12)
        den_n = (w * mn.to(dev)[None]).sum().clamp_min(1e-12)
        loss = self.cfg.class_weight * l_c.sum() / den_c + self.cfg.novelty_weight * l_n.sum() / den_n
        with torch.no_grad():
            p_ok = out.p_ok()[:, 0].cpu()
            metrics = {"consequence_n": float(len(recs)), "consequence_class_nll": float(l_c.sum() / den_c),
                       "consequence_novelty_nll": float(l_n.sum() / den_n),
                       "consequence_p_ok_mean": float(p_ok.mean())}
        tot = loss.to(torch.float32)
        tot = tot / max(1.0, abs(float(tot.detach())))
        if self.cfg.collapse_weight > 0:                  # keep distinctions between decision latents (3A)
            from .horizon import anti_collapse
            l_ac, m_ac = anti_collapse(b if self.cfg.collapse_on == "b" else z, 1.0)
            tot = tot + self.cfg.collapse_weight * l_ac.to(tot.dtype)
            metrics.update({f"consequence_{k}": v for k, v in m_ac.items()})
        return tot, metrics


@torch.no_grad()
def fit_temperature(cls_logits: Tensor, y_cls: Tensor, nov_logits: Tensor, y_new: Tensor,
                    grid: Sequence[float] = tuple(0.5 * 1.1 ** i for i in range(40))) -> Tuple[float, float]:
    """Temperatures (class, novelty) minimising the held-out NLL of the members' mixture, by a geometric grid
    (0.5 .. ~20). ``cls_logits`` [M, B, 4] and ``nov_logits`` [M, B] are the UNTEMPERED member logits."""
    def nll_c(t: float) -> float:
        p = torch.softmax(cls_logits.double() / t, -1).mean(0)
        return float(-torch.log(p.gather(-1, y_cls.long()[:, None]).clamp_min(1e-12)).mean())

    def nll_n(t: float) -> float:
        p = torch.sigmoid(nov_logits.double() / t).mean(0).clamp(1e-12, 1 - 1e-12)
        y = y_new.double()
        return float(-(y * torch.log(p) + (1 - y) * torch.log1p(-p)).mean())
    return min(grid, key=nll_c), min(grid, key=nll_n)


class ConsequenceRefresher:
    """Section 6 (in-run learning at a useful rate): after every executed decision, ``refresh_steps`` head-only
    AdamW steps on the newest record + recent records of its objective + a ``refresh_retain`` share of other
    objectives' records (retention replay), the experiential network not moved (no graph through it). Guard: the
    head's NLL on up to ``refresh_val`` records of the learner's validation split, before vs after; a refresh that
    raises it by more than ``refresh_tol`` nats is reverted (weights and optimizer). Counts in ``stats``."""

    def __init__(self, model: Any, heads: Any, cfg: ConsequenceConfig, store: ExperienceStore,
                 is_validation: Optional[Any] = None, seed: int = 0):
        import random as _random
        self.model, self.cfg, self.store = model, cfg, store
        self.head = ensure_consequence_head(model, cfg)
        self.loss = ConsequenceLoss(heads, cfg)
        self.opt = torch.optim.AdamW(self.head.parameters(), lr=cfg.refresh_lr, weight_decay=0.0)
        self.is_validation = is_validation or (lambda r: False)
        self.rng = _random.Random(seed)
        self.stats = {"refreshes": 0, "steps": 0, "reverted": 0, "skipped": 0}
        self.recent: List[str] = []

    def _val(self, exclude: str) -> List[ExperienceRecord]:
        recs = [r for r in self.store.iter_records() if r.exp_id != exclude and self.loss.eligible(r)
                and self.is_validation(r)]
        return recs[-self.cfg.refresh_val:]

    def _nll(self, recs: Sequence[ExperienceRecord]) -> Optional[float]:
        if not recs:
            return None
        with torch.no_grad():
            yc, mc, yn, mn = self.loss.targets(self.store, recs)
            out = consequence_forward(self.model, self.head, self.store, recs, core_grad=False)
            l_c, l_n = consequence_nll(out, yc.to(out.cls.device), mc.to(out.cls.device), yn.to(out.cls.device),
                                       mn.to(out.cls.device))
            return float((l_c.sum() + l_n.sum()) / max(1, out.n_members * len(recs)))

    def step(self, record: ExperienceRecord) -> Dict[str, Any]:
        cfg = self.cfg
        if cfg.refresh_steps <= 0 or not self.loss.eligible(record) or self.is_validation(record):
            self.stats["skipped"] += 1
            return {"refreshed": False}
        self.recent = (self.recent + [record.exp_id])[-256:]
        same = [r for r in self.store.get_many(self.recent[:-1]) if self.loss.eligible(r)]
        others: List[ExperienceRecord] = []
        n_ret = int(round(cfg.refresh_retain * (cfg.refresh_batch - 1)))
        if n_ret:
            try:
                pool = self.store.get_many(self.store.sample_ids(8 * n_ret, loss=self.loss.name))
            except (AttributeError, TypeError, KeyError):
                pool = list(self.store.iter_records())
                self.rng.shuffle(pool)
            others = [r for r in pool if r.objective_id != record.objective_id
                      and self.loss.eligible(r) and not self.is_validation(r)][:n_ret]
        val = self._val(record.exp_id)
        before = self._nll(val)
        snap = ({k: v.detach().clone() for k, v in self.head.state_dict().items()},
                copy.deepcopy(self.opt.state_dict()))
        was = self.head.training
        self.head.train()
        for _ in range(cfg.refresh_steps):
            k = max(0, cfg.refresh_batch - 1 - len(others))
            batch = [record] + self.rng.sample(same, min(k, len(same))) + others
            yc, mc, yn, mn = self.loss.targets(self.store, batch)
            out = consequence_forward(self.model, self.head, self.store, batch, core_grad=False)
            dev = out.cls.device
            l_c, l_n = consequence_nll(out, yc.to(dev), mc.to(dev), yn.to(dev), mn.to(dev))
            n_c, n_n = mc.sum().clamp_min(1).to(dev), mn.sum().clamp_min(1).to(dev)
            loss = l_c.sum() / (out.n_members * n_c) + l_n.sum() / (out.n_members * n_n)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
            self.opt.step()
            self.stats["steps"] += 1
        self.head.train(was)
        after = self._nll(val)
        reverted = before is not None and after is not None and after > before + cfg.refresh_tol
        if reverted:
            self.head.load_state_dict(snap[0])
            self.opt.load_state_dict(snap[1])
            self.stats["reverted"] += 1
        self.stats["refreshes"] += 1
        return {"refreshed": True, "reverted": reverted, "val_before": before, "val_after": after,
                "batch": 1 + len(same[:cfg.refresh_batch]) + len(others)}


def consequence_provider(heads: Any, model_cfg: Any = None) -> Optional[ConsequenceLoss]:
    """The provider when section ``consequence`` enables it, else None (the configuration is read from
    ``model_cfg`` or from the one ``ensure_content_head`` recorded on the content head)."""
    cfg_src = model_cfg if model_cfg is not None else getattr(getattr(heads, "content", None), "model_cfg", None)
    cfg = ConsequenceConfig.from_cfg(cfg_src)
    return ConsequenceLoss(heads, cfg) if cfg.enabled else None


__all__ = ["CLASSES", "ConsequenceConfig", "ConsequenceHead", "ConsequenceLoss", "ConsequenceOutput",
           "ConsequenceRefresher", "fit_temperature",
           "HEAD_CONSEQUENCE", "NoveltyLabels", "consequence_forward", "consequence_nll", "consequence_provider",
           "ensure_consequence_head", "outcome_class", "result_identity"]
