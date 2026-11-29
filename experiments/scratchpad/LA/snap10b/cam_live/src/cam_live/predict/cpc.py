"""cam_live.predict.cpc — history-contrastive predictive coding: a generic self-supervised target whose optimum needs
the history (CT; PS-3, operator redirection 2026-11-28b §1).

Why. On every target CAM was trained on (``action.succeeded``, executor bookkeeping, a constant membership reading,
IMP's content of what an action returns), cutting the context to the goal + newest 3 items changed the loss by
<= 0.026 nats on the real stores (docs/PS.md §7.2): ignoring the history was loss-optimal, and the experiential core
learned to ignore it. This module adds three objectives that cannot be solved without the history, all read through
the belief ``b`` (and the decision latent ``z = trunk(b, e_a, e_g)``) that every other prediction reads:

* **novelty — "what is new"** (from ``z`` of the executed action): the fraction of what the action returned that the
  agent did not already have, ``nu = mean_r (1 - max_c cos(u_r, u_c))`` over its returned items r and the items c of
  its decision context, a Gaussian with learned mean and variance. ``u`` is the *frozen base* backbone's semantic
  embedding (LoRA off, ``ContentTarget.base_embeddings``; fixed, IMP's target embedding). The same action has a
  different target depending on whether its result is already in the window (a repeated read, setting or request
  returns nothing new), so the action alone cannot predict it: the history is needed by construction. Its prediction
  is the expected new content of a candidate — a generic, learned signal against redundant actions and for the
  content part of information value; nothing names a tool or a task.
* **result — "what will I find"** (from ``z``): InfoNCE over keys = the returned items of every record in the batch
  plus the record's own context items; positives are the returned item and every key whose content equals it
  (cos >= ``dup_cos``: an earlier identical result in the window counts as the answer); the other returned items of
  the same record are masked. A contrastive lower bound on I(returned content; belief, action) — IMP's content target
  in a form that does not reduce to a 16-dim regression.
* **recall — "what I know"** (from ``b``): InfoNCE from the belief to items of its own window older than the newest
  ``recall_min_lag - 1`` items, against items of the other records' windows that are not in its own window. Keeps
  the content distinctions of what was read in the belief (PS measured them collapsing 12-51x in real checkpoints).
  It makes the belief depend on older items by construction, so the belief-sensitivity measurement alone is not
  evidence of *consequential* use when recall is on (docs/CT.md §4).

Keys are fixed functions of the item texts (frozen base embedding -> fixed seeded projection -> learned linear map);
no gradient reaches the target embeddings. Items without text carry no content here.

Configuration: section ``history_cpc`` (``HistoryCPCConfig``; ``enabled`` false by default — the master decides).
``predict.providers.default_providers`` adds :class:`HistoryCPCLoss` when the model's configuration enables it, so the
agent's continual learner trains it (frequent timescale) with no agent change. :func:`evaluate_records` gives
per-record NLLs with a fixed key set (for truncation / ablation measurements and for realised information value).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..contracts import ExperienceItem, ExperienceRecord, ExperienceStore
from .content import content_target_for, returned_items

SECTION = "history_cpc"
HEAD_HCPC = "predict_history_cpc"
LOG2PI = math.log(2.0 * math.pi)


@dataclasses.dataclass
class HistoryCPCConfig:
    enabled: bool = False
    weight: float = 0.25                 # the provider's weight in the continual learner
    result: float = 1.0                  # term weights inside the provider
    novelty: float = 1.0
    recall: float = 1.0
    d_key: int = 128
    d_proj: int = 256                    # fixed seeded projection of the frozen base embedding (cosines ~preserved)
    hidden: int = 256
    dup_cos: float = 0.95                # frozen-embedding cosine at which two items count as the same content
    recall_min_lag: int = 4              # recall anchors are older than the newest recall_min_lag - 1 items
    recall_anchors: int = 4              # anchors per record and step
    tau_init: float = 0.1
    counterfactual: float = 1.0          # probability that a row whose returned content is already in its window gets a
                                         # twin without those items (novelty / result terms; 0 = off)
    action_readout: bool = False         # diagnostic (docs/CT.md §5): the novelty head also reads the window's token
                                         # latents with the candidate action as the attention query
    seed: int = 0

    @classmethod
    def from_cfg(cls, cfg: Any) -> "HistoryCPCConfig":
        sec = {} if cfg is None or not hasattr(cfg, "section") else dict(cfg.section(SECTION) or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(sec) - known)
        if unknown:
            raise KeyError(f"unknown keys in the '{SECTION}' configuration section: {unknown}")
        if cfg is not None and hasattr(cfg, "seed"):
            sec.setdefault("seed", int(cfg.seed))
        if cfg is not None and getattr(getattr(cfg, "core", None), "d_model", 1024) < 128:
            sec.setdefault("hidden", 64)
            sec.setdefault("d_key", 32)
            sec.setdefault("d_proj", 64)
        return cls(**sec)


def _mlp(d_in: int, hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, d_out))


class ActionReadout(nn.Module):
    """Diagnostic: multi-head attention from a candidate's action embedding to the window's token latents ``h`` —
    an action-conditioned read of the history that does not pass through the candidate-independent belief ``b``.
    The output projection starts at zero, so at initialisation the novelty head reads exactly ``z``."""

    def __init__(self, d: int, n_heads: int = 4, d_head: int = 32):
        super().__init__()
        self.nh, self.dh = int(n_heads), int(d_head)
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q = nn.Linear(d, self.nh * self.dh)
        self.k = nn.Linear(d, self.nh * self.dh)
        self.v = nn.Linear(d, self.nh * self.dh)
        self.o = nn.Linear(self.nh * self.dh, d)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, e_a: Tensor, h: Tensor, pad: Tensor) -> Tensor:
        one = e_a.dim() == 2
        ea = e_a[:, None] if one else e_a                                     # [B, N, D]
        B, N, _ = ea.shape
        T = h.shape[1]
        q = self.q(self.nq(ea)).view(B, N, self.nh, self.dh).transpose(1, 2)      # [B, H, N, dh]
        hk = self.nk(h.to(ea.dtype))
        k = self.k(hk).view(B, T, self.nh, self.dh).transpose(1, 2)               # [B, H, T, dh]
        v = self.v(hk).view(B, T, self.nh, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)                    # [B, H, N, T]
        att = att.masked_fill(~pad.bool()[:, None, None, :], float("-inf"))
        w = torch.nan_to_num(torch.softmax(att, -1))
        o = self.o((w @ v).transpose(1, 2).reshape(B, N, self.nh * self.dh))
        return o[:, 0] if one else o


class HistoryCPCHead(nn.Module):
    """Query maps from ``z`` (result, novelty) and ``b`` (recall), the learned key map on fixed text features."""

    def __init__(self, d_model: int, d_sem: int, cfg: HistoryCPCConfig):
        super().__init__()
        self.cfg = cfg
        g = torch.Generator().manual_seed(4_000_037 + int(cfg.seed))
        self.register_buffer("proj", torch.randn(d_sem, cfg.d_proj, generator=g) / math.sqrt(cfg.d_proj),
                             persistent=False)                       # fixed (re-created from the seed, not trained)
        self.key = nn.Linear(cfg.d_proj, cfg.d_key)
        self.q_result = _mlp(d_model, cfg.hidden, cfg.d_key)
        self.q_recall = _mlp(d_model, cfg.hidden, cfg.d_key)
        self.novelty = _mlp(d_model, cfg.hidden, 2)
        self.log_tau = nn.Parameter(torch.tensor(math.log(cfg.tau_init)))
        self.readout = ActionReadout(d_model) if cfg.action_readout else None
        with torch.no_grad():                                        # start at the marginal: mean 0.5, sd ~0.37
            self.novelty[-1].weight.mul_(0.1)
            self.novelty[-1].bias.copy_(torch.tensor([0.5, -2.0]))

    def tau(self) -> Tensor:
        return self.log_tau.exp().clamp(0.01, 1.0)

    def keys(self, u: Tensor) -> Tensor:
        """[n, d_sem] frozen embeddings -> [n, d_key] unit keys."""
        f = u.to(self.proj.device, self.proj.dtype) @ self.proj
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return F.normalize(self.key(f), dim=-1)

    def novelty_in(self, z: Tensor, e_a: Optional[Tensor] = None, h: Optional[Tensor] = None,
                   pad: Optional[Tensor] = None) -> Tensor:
        """The novelty head's input: ``z``, plus the action-conditioned read of the window when enabled."""
        if self.readout is None or e_a is None or h is None or pad is None:
            return z
        return z + self.readout(e_a.to(self.proj.dtype), h, pad).to(z.dtype)

    def novelty_dist(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        o = self.novelty(z.to(self.proj.dtype))
        return o[..., 0], o[..., 1].clamp(-9.0, 3.0)                  # mean, log variance


def ensure_history_cpc_head(model: Any, cfg: Optional[HistoryCPCConfig] = None) -> HistoryCPCHead:
    """The model's history-CPC head, registered (group heads) on first use. A checkpoint without it reports its
    weights missing in the non-strict restore and the head starts from its (seeded) initialisation."""
    try:
        return model.head(HEAD_HCPC)
    except (KeyError, AttributeError):
        pass
    from ..nn.api import GROUP_HEADS
    cfg = cfg or HistoryCPCConfig.from_cfg(getattr(model, "cfg", None))
    d_sem = int(getattr(model, "d_sem", 0) or model.embed_texts(["x"]).shape[-1])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5_000_011 + int(cfg.seed))
        head = HistoryCPCHead(model.d_model, d_sem, cfg)
    return model.register_head(HEAD_HCPC, head, GROUP_HEADS)


def _has_text(it: ExperienceItem) -> bool:
    return bool((it.text or "").strip())


@dataclasses.dataclass
class Layout:
    """The unique texts of a batch with their frozen embeddings and exact cosines, and each row's index lists."""
    u: Tensor                        # [n, d_sem] float64 (CPU) frozen base embeddings
    cos: Tensor                      # [n, n] float64 (computed in float32) cosines
    ctx: List[List[int]]             # per row: unique ids of its context items (window order, text only)
    ret: List[List[int]]             # per row: unique ids of its returned items (text only)
    ctx_refs: Optional[List[List[str]]] = None   # per row: the refs of those context items (same order)


def layout(model: Any, store: ExperienceStore, records: Sequence[ExperienceRecord],
           contexts: Optional[Sequence[Sequence[ExperienceItem]]] = None) -> Layout:
    contexts = [store.items(r.context_item_refs) for r in records] if contexts is None else contexts
    rets = [returned_items(store, r) for r in records]
    index: Dict[str, int] = {}
    texts: List[str] = []

    def idx(it: ExperienceItem) -> int:
        t = it.text or ""
        if t not in index:
            index[t] = len(texts)
            texts.append(t)
        return index[t]
    ctx = [[idx(it) for it in c if _has_text(it)] for c in contexts]
    ctx_refs = [[it.ref for it in c if _has_text(it)] for c in contexts]
    ret = [[idx(it) for it in g if _has_text(it)] for g in rets]
    if texts:
        u = content_target_for(model).base_embeddings(model, texts).to(torch.float64)
        dev = getattr(model, "device", torch.device("cpu"))
        un = u.to(dev, torch.float32)                                 # cosines on the model's device (float32)
        un = un / un.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos = (un @ un.T).to("cpu", torch.float64).clamp(-1.0, 1.0)
        cos.fill_diagonal_(1.0)
    else:
        u, cos = torch.zeros(0, 1, dtype=torch.float64), torch.zeros(0, 0, dtype=torch.float64)
    return Layout(u=u, cos=cos, ctx=ctx, ret=[list(dict.fromkeys(r)) for r in ret], ctx_refs=ctx_refs)


def counterfactual_twins(lay: Layout, records: Sequence[ExperienceRecord], dup: float, p: float, key: str
                         ) -> Tuple[List[ExperienceRecord], List[int]]:
    """Context dropout aimed at the history the self-supervised targets depend on: for each row whose returned
    content is already in its window (an item other than the first with cosine >= ``dup`` to a returned item), with
    probability ``p`` a twin of the record whose context lacks those items. The targets are functions of (context,
    result), so the twin's are recomputed from its own context — true targets of "had it not seen this" — and the
    same action with the same result now has a different answer: only the window can tell the two apart (in a small
    replay store the executed action's identity otherwise lets a model memorise "this action returns nothing new").
    Returns (twins, source row index)."""
    out, src = [], []
    if p <= 0 or lay.ctx_refs is None:
        return out, src
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % 2 ** 62)
    for i, r in enumerate(records):
        if not lay.ret[i] or len(lay.ctx[i]) < 2:
            continue
        hit = (lay.cos[lay.ret[i]][:, lay.ctx[i]] >= dup).any(0)            # [n_ctx]
        hit[0] = False                                                        # the first item (the goal) stays
        if not bool(hit.any()) or float(torch.rand(1, generator=g)) >= p:
            continue
        drop = {lay.ctx_refs[i][j] for j in range(len(lay.ctx[i])) if bool(hit[j])}
        out.append(dataclasses.replace(r, context_item_refs=[x for x in r.context_item_refs if x not in drop]))
        src.append(i)
    return out, src


def novelty_targets(lay: Layout) -> Tuple[Tensor, Tensor]:
    """(nu [B] float64, mask [B] bool): the mean over a record's returned items of 1 - the largest cosine to any item
    of its decision context (0: everything returned was already there; ~1: unlike anything it had)."""
    b = len(lay.ret)
    nu = torch.zeros(b, dtype=torch.float64)
    mask = torch.zeros(b, dtype=torch.bool)
    for i in range(b):
        if not lay.ret[i]:
            continue
        if lay.ctx[i]:
            best = lay.cos[lay.ret[i]][:, lay.ctx[i]].max(1).values
        else:
            best = torch.zeros(len(lay.ret[i]), dtype=torch.float64)
        nu[i] = (1.0 - best.clamp(-1.0, 1.0)).clamp(0.0, 2.0).mean()
        mask[i] = True
    return nu, mask


def _info_nce(logits: Tensor, pos: Tensor, valid: Tensor) -> Tensor:
    """[A] -log sum_pos softmax over the valid keys (pos subset of valid; rows without a positive give 0)."""
    neg_inf = torch.finfo(logits.dtype).min
    lp = torch.logsumexp(logits.masked_fill(~pos, neg_inf), -1)
    la = torch.logsumexp(logits.masked_fill(~valid, neg_inf), -1)
    return torch.where(pos.any(-1), la - lp, torch.zeros_like(la))


def result_terms(head: HistoryCPCHead, z: Tensor, lay: Layout, keys: Tensor,
                 bank: Optional[Sequence[int]] = None) -> Tuple[Tensor, Tensor]:
    """Per record (mean over its returned items): InfoNCE NLL of what the action returned among the batch's (or the
    given ``bank``'s) returned items and the record's own context items. Returns (nll [B], mask [B])."""
    dup = head.cfg.dup_cos
    b = len(lay.ret)
    pool = sorted(set(bank) if bank is not None else {k for r in lay.ret for k in r})
    rows, pos_l, val_l = [], [], []
    n = lay.cos.shape[0]
    for i in range(b):
        if not lay.ret[i]:
            continue
        valid = torch.zeros(n, dtype=torch.bool)
        valid[pool] = True
        valid[lay.ret[i]] = True
        if lay.ctx[i]:
            valid[lay.ctx[i]] = True
        same = lay.cos[lay.ret[i]] >= dup                                    # [R_i, n]
        for j, r in enumerate(lay.ret[i]):
            p = same[j] & valid
            p[r] = True
            others = torch.cat([same[:j], same[j + 1:]], 0).any(0) if len(lay.ret[i]) > 1 else torch.zeros_like(p)
            rows.append(i)
            pos_l.append(p)
            val_l.append(valid & (p | ~others))
    nll = torch.zeros(b, dtype=z.dtype, device=z.device)
    mask = torch.tensor([bool(r) for r in lay.ret], device=z.device)
    if not rows:
        return nll, mask
    q = F.normalize(head.q_result(z.to(keys.dtype)), dim=-1)                # [B, d_key]
    logits = (q[torch.tensor(rows, device=z.device)] @ keys.T) / head.tau()  # [A, n]
    per = _info_nce(logits, torch.stack(pos_l).to(z.device), torch.stack(val_l).to(z.device))
    ri = torch.tensor(rows, device=z.device)
    tot = torch.zeros(b, dtype=per.dtype, device=z.device).index_add(0, ri, per)
    cnt = torch.zeros(b, dtype=per.dtype, device=z.device).index_add(0, ri, torch.ones_like(per))
    return (tot / cnt.clamp_min(1.0)).to(z.dtype), mask


def recall_anchor_ids(lay: Layout, i: int, min_lag: int, k: int, key: str) -> List[int]:
    """Up to k unique ids of row i's context items at lag >= min_lag (1 = newest), excluding the first item (the
    goal, which every truncation keeps); a deterministic choice given (key, row)."""
    c = lay.ctx[i]
    old = list(dict.fromkeys(c[1:max(1, len(c) - (min_lag - 1))]))
    if len(old) <= k:
        return old
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % 2 ** 62)
    pick = torch.randperm(len(old), generator=g)[:k].tolist()
    return [old[j] for j in sorted(pick)]


def recall_terms(head: HistoryCPCHead, b: Tensor, lay: Layout, keys: Tensor, anchor_keys: Sequence[str],
                 anchors: Optional[int] = None, pool: Optional[Sequence[int]] = None) -> Tuple[Tensor, Tensor]:
    """Per record: InfoNCE NLL of older items of its own window from its belief, against items of the other
    windows (or ``pool``) that are not in its window. Returns (nll [B], mask [B])."""
    cfg = head.cfg
    dup = cfg.dup_cos
    n = lay.cos.shape[0]
    k = int(anchors if anchors is not None else cfg.recall_anchors)
    all_ctx = sorted(set(pool) if pool is not None else {x for c in lay.ctx for x in c})
    rows, pos_l, val_l = [], [], []
    for i in range(len(lay.ctx)):
        anc = recall_anchor_ids(lay, i, cfg.recall_min_lag, k, anchor_keys[i])
        if not anc or not lay.ctx[i]:
            continue
        mine = (lay.cos[lay.ctx[i]] >= dup).any(0)                          # [n] in (or equal to) my window
        valid = torch.zeros(n, dtype=torch.bool)
        valid[all_ctx] = True
        valid[lay.ctx[i]] = True
        same = lay.cos[anc] >= dup                                            # [A_i, n]
        for j, a in enumerate(anc):
            p = same[j] & valid
            p[a] = True
            rows.append(i)
            pos_l.append(p)
            val_l.append(valid & (p | ~mine))
    nll = torch.zeros(len(lay.ctx), dtype=b.dtype, device=b.device)
    mask = torch.zeros(len(lay.ctx), dtype=torch.bool, device=b.device)
    if not rows:
        return nll, mask
    q = F.normalize(head.q_recall(b.to(keys.dtype)), dim=-1)
    ri = torch.tensor(rows, device=b.device)
    logits = (q[ri] @ keys.T) / head.tau()
    per = _info_nce(logits, torch.stack(pos_l).to(b.device), torch.stack(val_l).to(b.device))
    tot = torch.zeros(len(lay.ctx), dtype=per.dtype, device=b.device).index_add(0, ri, per)
    cnt = torch.zeros(len(lay.ctx), dtype=per.dtype, device=b.device).index_add(0, ri, torch.ones_like(per))
    mask[ri] = True
    return (tot / cnt.clamp_min(1.0)).to(b.dtype), mask


def novelty_nll(head: HistoryCPCHead, z: Tensor, nu: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """(nll [B], predicted mean [B], predicted sd [B]) of the novelty targets under the head's Gaussian."""
    mu, lv = head.novelty_dist(z)
    y = nu.to(mu.device, mu.dtype)
    nll = 0.5 * ((y - mu) ** 2 * torch.exp(-lv) + lv + LOG2PI)
    return nll, mu, torch.exp(0.5 * lv)


class HistoryCPCLoss:
    """Loss provider (frequent timescale): weighted novelty + result + recall terms of executed decisions."""
    name = "history_cpc"
    batch_kwargs: Dict[str, Any] = {"with_next": False, "with_grad_semantic": False}

    def __init__(self, heads: Any, cfg: Optional[HistoryCPCConfig] = None,
                 allowed_provenance: Optional[Sequence[str]] = None):
        from ..learning_api import TIMESCALE_FREQUENT
        self.timescale = TIMESCALE_FREQUENT
        self.heads = heads
        self.cfg = cfg or HistoryCPCConfig(enabled=True)
        self.weight = float(self.cfg.weight)
        self.allowed_provenance = tuple(allowed_provenance or heads.cfg.allowed_provenance)
        self.steps = 0

    def eligible(self, record: ExperienceRecord) -> bool:
        return record.provenance in self.allowed_provenance and record.result is not None and \
            bool(record.post_item_refs) and bool(record.context_item_refs)

    def loss(self, model: Any, batch: Any, store: ExperienceStore) -> Tuple[Optional[Tensor], Dict[str, float]]:
        recs = list(batch.records)
        head = ensure_history_cpc_head(model, self.cfg)
        lay = layout(model, store, recs)
        if lay.u.shape[0] == 0:
            return None, {"hcpc_n": 0.0}
        keys = head.keys(lay.u)
        z, b = batch.z_chosen, batch.b
        c = self.cfg
        parts: List[Tensor] = []
        m: Dict[str, float] = {}
        nu, nmask = novelty_targets(lay)
        nmask = nmask.to(z.device)
        # counterfactual-history twins (context without the items the result repeats), encoded with gradient
        twins, src = counterfactual_twins(lay, recs, c.dup_cos, c.counterfactual, f"cf|{self.steps}|{recs[0].exp_id}")
        tw = None
        if twins and (c.novelty > 0 or c.result > 0):
            from ..learning_api import encode_decisions
            tlay = layout(model, store, twins)
            tb = encode_decisions(model, store, twins, grad=True)
            tw = (tlay, head.keys(tlay.u), tb.z_chosen, head.novelty_in(tb.z_chosen, tb.e_a_chosen, tb.h, tb.pad_mask))
            m["hcpc_twins"] = float(len(twins))
        if c.novelty > 0 and bool(nmask.any()):
            nl, mu, _sd = novelty_nll(head, head.novelty_in(z, batch.e_a_chosen, batch.h, batch.pad_mask), nu)
            terms = [nl[nmask]]
            if tw is not None:
                tnu, tmask = novelty_targets(tw[0])
                tnl, tmu, _ = novelty_nll(head, tw[3], tnu)
                terms.append(tnl[tmask.to(z.device)])
                m["hcpc_twin_novelty_target"] = float(tnu[tmask].mean()) if bool(tmask.any()) else float("nan")
            parts.append(c.novelty * torch.cat(terms).mean())
            m.update(hcpc_novelty_nll=float(nl[nmask].mean().detach()), hcpc_novelty_target=float(nu[nmask.cpu()].mean()),
                     hcpc_novelty_pred=float(mu[nmask].mean().detach()))
        if c.result > 0:
            rl, rmask = result_terms(head, z, lay, keys)
            if bool(rmask.any()):
                terms = [rl[rmask]]
                if tw is not None:
                    trl, trm = result_terms(head, tw[2], tw[0], tw[1])
                    terms.append(trl[trm])
                parts.append(c.result * torch.cat(terms).mean())
                m["hcpc_result_nll"] = float(rl[rmask].mean().detach())
        if c.recall > 0:
            akeys = [f"{r.exp_id}|{self.steps}" for r in recs]
            ml, mmask = recall_terms(head, b, lay, keys, akeys)
            if bool(mmask.any()):
                parts.append(c.recall * ml[mmask].mean())
                m["hcpc_recall_nll"] = float(ml[mmask].mean().detach())
        self.steps += 1
        if not parts:
            return None, {"hcpc_n": 0.0}
        tot = torch.stack([p.to(z.dtype) for p in parts]).sum()
        m.update(hcpc_n=float(nmask.sum()), hcpc_tau=float(head.tau().detach()), hcpc_loss=float(tot.detach()))
        return tot / max(1.0, abs(float(tot.detach()))), m


def history_cpc_provider(heads: Any, model_cfg: Any = None) -> Optional[HistoryCPCLoss]:
    """The provider when the model's configuration enables it (section ``history_cpc``), else None. The configuration
    is read from ``model_cfg`` or from the one ``ensure_content_head`` recorded on the content head."""
    cfg_src = model_cfg if model_cfg is not None else getattr(getattr(heads, "content", None), "model_cfg", None)
    cfg = HistoryCPCConfig.from_cfg(cfg_src)
    return HistoryCPCLoss(heads, cfg) if cfg.enabled else None


# ---------------------------------------------------------------------------------------------- measurement / VOI
@torch.no_grad()
def evaluate_records(model: Any, store: ExperienceStore, records: Sequence[ExperienceRecord], *,
                     bank: Optional[Sequence[ExperienceRecord]] = None, chunk: int = 8,
                     anchors: int = 8, cache: Optional[Dict[str, Any]] = None) -> List[Dict[str, Optional[float]]]:
    """Per record, under the current weights and from the record's own decision context (``model.tokenize`` as it
    is — a diagnostic may patch it to cut the window; the targets and keys always come from the stored, full
    context): novelty target / prediction / NLL, result InfoNCE NLL and recall InfoNCE NLL, with a *fixed* key set
    (the returned items and context items of ``bank``, default ``records``), so values are comparable across
    conditions. Recall anchors are fixed per record (``anchors`` of its items at lag >= recall_min_lag). ``cache`` (a
    dict the caller keeps) reuses the bank's layout across calls with the same records."""
    from ..learning_api import encode_decisions
    recs = list(records)
    bank = list(bank) if bank is not None else recs
    head = ensure_history_cpc_head(model)
    allr = bank + [r for r in recs if r.exp_id not in {x.exp_id for x in bank}]
    ck = tuple(r.exp_id for r in allr)
    if cache is not None and cache.get("key") == ck:                 # the layout of a fixed bank (texts, cosines)
        lay_all = cache["layout"]
    else:
        lay_all = layout(model, store, allr)
        if cache is not None:
            cache.update(key=ck, layout=lay_all)
    pos = {r.exp_id: i for i, r in enumerate(allr)}
    ret_pool = sorted({k for r in bank for k in lay_all.ret[pos[r.exp_id]]})
    ctx_pool = sorted({k for r in bank for k in lay_all.ctx[pos[r.exp_id]]})
    keys = head.keys(lay_all.u)
    nu_all, nmask_all = novelty_targets(lay_all)
    out: List[Dict[str, Optional[float]]] = []
    for s in range(0, len(recs), chunk):
        part = recs[s:s + chunk]
        ids = [pos[r.exp_id] for r in part]
        sub = Layout(u=lay_all.u, cos=lay_all.cos, ctx=[lay_all.ctx[i] for i in ids], ret=[lay_all.ret[i] for i in ids])
        bt = encode_decisions(model, store, part, grad=False)
        z, b = bt.z_chosen, bt.b
        nu = nu_all[ids]
        nl, mu, sd = novelty_nll(head, head.novelty_in(z, bt.e_a_chosen, bt.h, bt.pad_mask), nu)
        rl, rmask = result_terms(head, z, sub, keys, bank=ret_pool)
        ml, mmask = recall_terms(head, b, sub, keys, [r.exp_id for r in part], anchors=anchors, pool=ctx_pool)
        for j, r in enumerate(part):
            has = bool(nmask_all[ids[j]])
            out.append({"exp_id": r.exp_id, "op": r.decision.chosen.operation,
                        "novelty_target": float(nu[j]) if has else None,
                        "novelty_pred": float(mu[j]), "novelty_sd": float(sd[j]),
                        "novelty_nll": float(nl[j]) if has else None,
                        "result_nll": float(rl[j]) if bool(rmask[j]) else None,
                        "recall_nll": float(ml[j]) if bool(mmask[j]) else None})
    return out


@torch.no_grad()
def candidate_novelty_for(model: Any, items: Sequence[ExperienceItem], goal_text: str, actions: Sequence[Any]
                          ) -> Tuple[List[float], List[float]]:
    """Decision time: the predicted novelty (mean, sd) of each candidate action's result from the current window —
    the same tokenizer / core / trunk path as ``learning_api.encode_decisions``. ([], []) without the head."""
    try:
        head = model.head(HEAD_HCPC)
    except (KeyError, AttributeError):
        return [], []
    acts = list(actions)
    if not acts:
        return [], []
    tok = model.tokenize([list(items)])
    out = model.core_forward(tok, None)
    e_a, _mask = model.encode_actions([acts])
    e_g = model.encode_goals([goal_text or ""])
    z = model.decision_latent(out.b, e_a, e_g)
    mu, lv = head.novelty_dist(head.novelty_in(z, e_a, out.h, tok.pad_mask)[0])
    return [float(x) for x in mu.cpu()], [float(x) for x in torch.exp(0.5 * lv).cpu()]


@torch.no_grad()
def record_history_nll(model: Any, store: ExperienceStore, records: Sequence[ExperienceRecord]
                       ) -> List[Optional[float]]:
    """Per record: the result InfoNCE NLL (nats per returned item) of what its action returned, read from the
    *given* record's context (which a caller may have changed, e.g. with an earlier decision's items removed), with
    targets and keys from the *stored* record (full context; the same key set for every variant of one record set),
    so ``record_history_nll(cf) - record_history_nll(orig)`` is a realised information value of the removed items.
    None without returned items or without the head. Same signature as ``predict.content.record_content_nll``."""
    try:
        model.head(HEAD_HCPC)
    except (KeyError, AttributeError):
        return [None] * len(records)
    recs = list(records)
    stored = []
    for r in recs:
        s = store.get(r.exp_id) if hasattr(store, "get") else None
        stored.append(s if s is not None else r)
    out: List[Optional[float]] = [None] * len(recs)
    keep = [i for i, r in enumerate(stored) if r.post_item_refs]
    if not keep:
        return out
    head = ensure_history_cpc_head(model)
    lay = layout(model, store, [stored[i] for i in keep])
    keys = head.keys(lay.u)
    from ..learning_api import encode_decisions
    bt = encode_decisions(model, store, [recs[i] for i in keep], grad=False)
    nll, mask = result_terms(head, bt.z_chosen, lay, keys)
    for j, i in enumerate(keep):
        if bool(mask[j]):
            out[i] = float(nll[j])
    return out
