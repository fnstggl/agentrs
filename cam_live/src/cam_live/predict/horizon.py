"""cam_live.predict.horizon — multi-horizon, action-conditioned prediction of what the environment will show
(EU; operator amendment 2026-11-29c section 1: p(z_{t+k} | z_t, a_{t:t+k-1}), k = 1, 4, 16 decisions).

Target (stable, frozen): the change of the environment over the next k decisions, in the fixed semantic space of
IMP's content target (``predict.content.ContentTarget``: frozen base-backbone embeddings of the items the k results
returned, a fixed projection, exact quantities by hashed name):

    y_{t,k} = ContentTarget( returned items of decisions t, t+1, ..., t+k-1 of the same objective )

Inputs: the decision latent of the action taken at t (``z_t``: the experiential core's belief, the action, the goal),
the horizon, the elapsed time to decision t+k (``nn.core.elapsed_features``; delayed consequences) and the actions
taken in between (mean of their action encodings; zero for k = 1). The predictor is IMP's ``ContentHead`` (ensemble
with randomised prior functions, Gaussian per dimension) reading ``z_t + C(k, dt, a_{t+1:t+k-1})`` with ``C`` a
zero-initialised linear map, so k = 1 starts as the content head's question. Nothing names a task or a tool.

Anti-collapse (optional, ``collapse_weight``): VICReg's variance and covariance terms on the batch of beliefs ``b``
(hinge on each dimension's standard deviation, squared off-diagonal covariances), so that distinctions between
experiences survive training (CT measured world + content training making single-item beliefs 4x closer).

``HorizonLoss`` is a frequent-timescale provider (section ``horizon``, off by default); ``horizon_nll`` measures a
record's held-out NLL per horizon for the replay baselines (history-free, action-free, shuffled history).
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..contracts import ExperienceRecord, ExperienceStore
from .content import CONTENT_DIM, ContentHead, content_target_for, returned_items

HEAD_HORIZON = "predict_horizon"
SECTION = "horizon"
F64 = torch.float64


@dataclasses.dataclass
class HorizonConfig:
    enabled: bool = False
    horizons: Tuple[int, ...] = (1, 4, 16)
    weight: float = 0.25
    hidden: int = 128
    n_members: int = 5
    collapse_weight: float = 0.0       # VICReg variance + covariance on the batch of beliefs (0: off)
    collapse_gamma: float = 1.0        # target standard deviation per dimension (beliefs are RMS-normalised)
    action_free: bool = False          # baseline: read the belief b instead of z_t and no later actions
    inputs: str = "z"                  # "z": the decision latent z_t (action through the trunk); "belief": the belief b
                                       # with the actions through a rank-``action_rank`` bottleneck (the z-path
                                       # memorised the live stores: action-free beat it held out)
    action_rank: int = 8
    recent_skip: bool = True           # the mean adds a learned per-dimension gain times the same target computed
                                       # from the window's own newest k decisions (y of t-k .. t-1, when present)
    seed: int = 0

    @classmethod
    def from_cfg(cls, cfg: Any) -> "HorizonConfig":
        sec = {} if cfg is None or not hasattr(cfg, "section") else dict(cfg.section(SECTION) or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(sec) - known)
        if unknown:
            raise KeyError(f"unknown keys in the '{SECTION}' configuration section: {unknown}")
        if "horizons" in sec:
            sec["horizons"] = tuple(int(k) for k in sec["horizons"])
        if cfg is not None and hasattr(cfg, "seed"):
            sec.setdefault("seed", int(cfg.seed))
        return cls(**sec)


class HorizonHead(nn.Module):
    """``forward(z [B, D], k_index [B], dt [B] seconds, a_mean [B, D], has_a [B]) -> ContentOutput``."""

    def __init__(self, d_model: int, cfg: HorizonConfig):
        super().__init__()
        from ..nn.core import N_TIME_FEATS
        self.cfg = cfg
        self.n_h = len(cfg.horizons)
        r = int(cfg.action_rank) if cfg.inputs == "belief" else 0
        self.a_low = nn.Linear(d_model, r, bias=False) if r else None
        self.cond = nn.Linear(self.n_h + N_TIME_FEATS + d_model + 1 + 2 * r, d_model)
        nn.init.zeros_(self.cond.weight)
        nn.init.zeros_(self.cond.bias)
        self.a_norm = nn.LayerNorm(d_model)
        self.body = ContentHead(d_model, CONTENT_DIM, hidden=cfg.hidden, n_members=cfg.n_members, seed=cfg.seed + 11)
        self.recent_gain = nn.Parameter(torch.full((self.n_h, CONTENT_DIM), 0.5))

    @property
    def n_members(self) -> int:
        return self.body.n_members

    @property
    def k(self) -> int:
        return self.body.k

    def forward(self, z: Tensor, k_index: Tensor, dt: Tensor, a_mean: Tensor, has_a: Tensor,
                y_recent: Optional[Tensor] = None, has_recent: Optional[Tensor] = None,
                a_first: Optional[Tensor] = None) -> Any:
        from ..nn.core import elapsed_features
        from .content import ContentOutput
        oh = F.one_hot(k_index.long(), self.n_h).to(z.dtype)
        ha = has_a[:, None].to(z.dtype)
        parts = [oh, elapsed_features(dt).to(z.dtype), self.a_norm(a_mean.to(z.dtype)) * ha, ha]
        if self.a_low is not None:                     # belief inputs: the actions through a low-rank bottleneck
            af = torch.zeros_like(z) if a_first is None else F.layer_norm(a_first.to(z.dtype), a_first.shape[-1:])
            parts += [self.a_low(af), self.a_low(self.a_norm(a_mean.to(z.dtype))) * ha]
        c = torch.cat(parts, -1)
        out = self.body(z + self.cond(c))
        if y_recent is None or not self.cfg.recent_skip:
            return out
        g = self.recent_gain[k_index.long()].to(out.member_mean.dtype)                    # [R, K]
        skip = g * y_recent.to(out.member_mean.dtype) * has_recent[:, None].to(out.member_mean.dtype)
        return ContentOutput(out.member_mean + skip[None], out.member_log_var)


def ensure_horizon_head(model: Any, cfg: Optional[HorizonConfig] = None) -> HorizonHead:
    cfg = cfg or HorizonConfig.from_cfg(getattr(model, "cfg", None))
    try:
        return model.head(HEAD_HORIZON)
    except (KeyError, AttributeError):
        pass
    from ..nn.api import GROUP_HEADS
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7_000_019 + int(cfg.seed))
        head = HorizonHead(model.d_model, cfg)
    return model.register_head(HEAD_HORIZON, head, GROUP_HEADS)


class Timeline:
    """Per objective, the executed records in decision order (rebuilt from the store when a record is not covered)."""

    def __init__(self) -> None:
        self._obj: Dict[Any, Tuple[List[ExperienceRecord], Dict[str, int]]] = {}

    def later(self, store: ExperienceStore, rec: ExperienceRecord, k: int) -> Optional[List[ExperienceRecord]]:
        """Records t, ..., t+k-1 and t+k (the state reached) of rec's objective, or None if t+k is not stored yet."""
        key = (id(store), rec.objective_id)              # per store: replays mix stores whose ids repeat
        tab = self._obj.get(key)
        if tab is None or rec.exp_id not in tab[1] or tab[1][rec.exp_id] + k >= len(tab[0]):
            recs = [r for r in store.iter_records(objective_id=rec.objective_id) if r.result is not None]
            recs.sort(key=lambda r: (float(r.decision.ts), r.exp_id))
            tab = (recs, {r.exp_id: i for i, r in enumerate(recs)})
            self._obj[key] = tab
        recs, idx = tab
        i = idx.get(rec.exp_id)
        if i is None or i + k >= len(recs):
            return None
        return recs[i:i + k + 1]


#: replay diagnostics only: a function applied to each record's window before the recent-content summary is read
#: (the history-free / shuffled baselines must cut or shuffle what this summary sees, as they do for the model)
CONTEXT_FILTER: Any = None


def window_segments(items: Sequence[Any]) -> List[List[Any]]:
    """The window split into executed decisions: each executed action's item (``ref`` ending in ``:act``) with the
    items that follow it until the next one (outcome readings left out, as in ``content.returned_items``)."""
    segs: List[List[Any]] = []
    for it in items:
        if str(getattr(it, "ref", "")).endswith(":act"):
            segs.append([it])
        elif segs and it.kind != "outcome":
            segs[-1].append(it)
    return segs


def recent_targets(model: Any, contexts: Sequence[Sequence[Any]], horizons: Sequence[int]) -> Tuple[Tensor, Tensor]:
    """([B, H, K] the content target of each window's newest k executed decisions, [B, H] present)."""
    groups, where = [], []
    for b, ctx in enumerate(contexts):
        segs = window_segments(CONTEXT_FILTER(list(ctx)) if CONTEXT_FILTER is not None else ctx)
        for j, k in enumerate(horizons):
            if len(segs) >= 1:
                groups.append([it for sg in segs[-k:] for it in sg])
                where.append((b, j))
    K = CONTENT_DIM
    y = torch.zeros(len(contexts), len(horizons), K, dtype=F64)
    m = torch.zeros(len(contexts), len(horizons), dtype=torch.bool)
    if groups:
        yy, mm = content_target_for(model)(model, groups)
        for n, (b, j) in enumerate(where):
            y[b, j], m[b, j] = yy[n], mm[n]
    return y, m


def horizon_rows(model: Any, store: ExperienceStore, records: Sequence[ExperienceRecord], cfg: HorizonConfig,
                 timeline: Timeline, *, action_free: bool = False) -> Dict[str, Any]:
    """Flattened (record, horizon) rows with targets: rec index [R], k index [R], dt [R], later-action mean [R, D],
    has-later [R], y [R, K], mask [R]."""
    rows, groups, dts, later = [], [], [], []
    for i, r in enumerate(records):
        for j, k in enumerate(cfg.horizons):
            seq = timeline.later(store, r, k)
            if seq is None:
                continue
            items = [it for x in seq[:k] for it in returned_items(store, x)]
            if not items:
                continue
            rows.append((i, j))
            groups.append(items)
            dts.append(max(0.0, float(seq[k].decision.ts) - float(r.decision.ts)))
            later.append([x.decision.chosen for x in seq[1:k]])
    dev = model.device
    if not rows:
        return {"n": 0}
    y, mask = content_target_for(model)(model, groups)
    D = model.d_model
    a_mean = torch.zeros(len(rows), D, device=dev)
    has_a = torch.zeros(len(rows), dtype=torch.bool, device=dev)
    todo = [n for n, acts in enumerate(later) if acts and not action_free]
    if todo:
        e_a, m = model.encode_actions([later[n] for n in todo])                         # [n, L, D]
        mf = m.to(e_a.dtype).unsqueeze(-1)
        a_mean[todo] = ((e_a * mf).sum(1) / mf.sum(1).clamp_min(1.0)).detach()
        has_a[todo] = True
    yr, mr = recent_targets(model, [store.items(r.context_item_refs) for r in records], cfg.horizons)
    ri = torch.tensor([a for a, _ in rows])
    ki = torch.tensor([b for _, b in rows])
    return {"n": len(rows), "y_recent": yr[ri, ki].to(dev), "has_recent": mr[ri, ki].to(dev),
            "rec": torch.tensor([a for a, _ in rows], device=dev),
            "k": torch.tensor([b for _, b in rows], device=dev), "dt": torch.tensor(dts, dtype=F64, device=dev),
            "a_mean": a_mean, "has_a": has_a, "y": y.to(dev), "mask": mask.to(dev)}


def anti_collapse(b: Tensor, gamma: float = 1.0) -> Tuple[Tensor, Dict[str, float]]:
    """VICReg variance (hinge on per-dimension std) + covariance (squared off-diagonal / D) of a batch [B, D]."""
    if b.shape[0] < 3:
        return b.sum() * 0.0, {}
    b = b.to(torch.promote_types(b.dtype, torch.float32))
    x = b - b.mean(0, keepdim=True)
    std = torch.sqrt(x.var(0) + 1e-4)
    var_t = F.relu(gamma - std).mean()
    cov = (x.T @ x) / (x.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_t = off.pow(2).sum() / x.shape[1]
    return var_t + cov_t, {"collapse_var": float(var_t.detach()), "collapse_cov": float(cov_t.detach()),
                          "belief_std_mean": float(std.mean().detach())}


class HorizonLoss:
    """Frequent-timescale provider: horizon NLL (per dimension, bootstrap weights per member) + optional anti-collapse
    term on the batch's beliefs; normalised by its own magnitude like the other prediction providers."""
    name = "horizon"
    weight = 0.25
    batch_kwargs: Dict[str, Any] = {"with_next": False, "with_grad_semantic": False}

    def __init__(self, heads: Any, cfg: HorizonConfig, allowed_provenance: Optional[Sequence[str]] = None):
        from ..learning_api import TIMESCALE_FREQUENT
        self.timescale = TIMESCALE_FREQUENT
        self.heads, self.cfg = heads, cfg
        self.weight = float(cfg.weight)
        self.allowed_provenance = tuple(allowed_provenance or heads.cfg.allowed_provenance)
        self.timeline = Timeline()

    def eligible(self, record: ExperienceRecord) -> bool:
        return record.provenance in self.allowed_provenance and record.result is not None and \
            bool(record.post_item_refs)

    def loss(self, model: Any, batch: Any, store: ExperienceStore) -> Tuple[Optional[Tensor], Dict[str, float]]:
        from .world import bootstrap_weights
        head = ensure_horizon_head(model, self.cfg)
        recs = batch.records
        hr = horizon_rows(model, store, recs, self.cfg, self.timeline, action_free=self.cfg.action_free)
        z = batch.b if (self.cfg.action_free or self.cfg.inputs == "belief") else batch.z_chosen
        a_first = None if (self.cfg.action_free or self.cfg.inputs != "belief") else batch.e_a_chosen
        total = z.sum() * 0.0
        metrics: Dict[str, float] = {"horizon_n": float(hr["n"])}
        if hr["n"]:
            out = head(z[hr["rec"]], hr["k"], hr["dt"], hr["a_mean"], hr["has_a"], hr["y_recent"], hr["has_recent"],
                       None if a_first is None else a_first[hr["rec"]])
            nll = out.member_nll(hr["y"]) / head.k                                        # [M, R]
            keys = [f"{recs[int(i)].exp_id}|{int(k)}" for i, k in zip(hr["rec"], hr["k"])]
            w = bootstrap_weights(keys, head.n_members, 37).to(nll.device, nll.dtype) * hr["mask"].to(nll.dtype)[None]
            l_h = (nll * w).sum() / w.sum().clamp_min(1e-12)
            total = total + (l_h / max(1.0, abs(float(l_h.detach())))).to(z.dtype)
            metrics["horizon_nll"] = float(l_h.detach())
        if self.cfg.collapse_weight > 0 and getattr(batch, "b", None) is not None:
            l_c, mc = anti_collapse(batch.b, self.cfg.collapse_gamma)
            total = total + self.cfg.collapse_weight * l_c.to(total.dtype)
            metrics.update(mc)
        if not hr["n"] and self.cfg.collapse_weight <= 0:
            return None, metrics
        return total, metrics


@torch.no_grad()
def horizon_nll(model: Any, store: ExperienceStore, records: Sequence[ExperienceRecord], cfg: HorizonConfig,
                timeline: Optional[Timeline] = None) -> List[Dict[str, Any]]:
    """Per (record, horizon): predictive NLL per dimension under the current weights, the target and the predicted
    mean (the replay's baselines are scored on the same rows)."""
    from ..learning_api import encode_decisions
    head = ensure_horizon_head(model, cfg)
    timeline = timeline or Timeline()
    out: List[Dict[str, Any]] = []
    for s in range(0, len(records), 16):
        chunk = list(records[s:s + 16])
        action_free = cfg.action_free
        hr = horizon_rows(model, store, chunk, cfg, timeline, action_free=action_free)
        if not hr["n"]:
            continue
        batch = encode_decisions(model, store, chunk, grad=False)
        belief = action_free or cfg.inputs == "belief"
        z = batch.b if belief else batch.z_chosen
        a_first = None if (action_free or cfg.inputs != "belief") else batch.e_a_chosen
        o = head(z[hr["rec"]], hr["k"], hr["dt"], hr["a_mean"], hr["has_a"], hr["y_recent"], hr["has_recent"],
                 None if a_first is None else a_first[hr["rec"]])
        nll = (o.predictive_nll(hr["y"]) / head.k).cpu()
        mean = o.member_mean.mean(0).cpu() if hasattr(o, "member_mean") else None
        for n in range(hr["n"]):
            if bool(hr["mask"][n]):
                out.append({"exp_id": chunk[int(hr["rec"][n])].exp_id, "k": cfg.horizons[int(hr["k"][n])],
                            "nll": float(nll[n]), "y": hr["y"][n].cpu(), "mean": None if mean is None else mean[n]})
    return out


def horizon_provider(heads: Any, model_cfg: Any = None) -> Optional[HorizonLoss]:
    cfg_src = model_cfg if model_cfg is not None else getattr(getattr(heads, "content", None), "model_cfg", None)
    cfg = HorizonConfig.from_cfg(cfg_src)
    return HorizonLoss(heads, cfg) if cfg.enabled else None


__all__ = ["HEAD_HORIZON", "HorizonConfig", "HorizonHead", "HorizonLoss", "Timeline", "anti_collapse",
           "ensure_horizon_head", "horizon_nll", "horizon_provider", "horizon_rows"]
