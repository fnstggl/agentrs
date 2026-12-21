"""Dual-timescale learner, first version: a frozen slow learner (L1 WakeSleepLearner) plus a disposable fast state.

Fast state = evidence items from recent tasks: (task features, production counts, kind, weight). Kinds:
  verified   the support task's verified program (base form)
  nearmiss   counts from the best non-consistent candidates of a failed search (ng/nearmiss.py), fixed total mass

Query grammar (the slow learner's conditioned phase is replaced, the budget split is unchanged):
  P_q = Dirichlet posterior with base = the slow learner's conditioned (or unconditioned) distribution for q and
        evidence = sum_s k(q, s) * w_kind(s) * counts(s),  concentration a
  k(q, s) = 1 (no retrieval) or exp(-||D (f_q - f_s)||^2 / tau) over standardised task features (retrieval)
With no evidence P_q is the slow learner's distribution, so the K = 0 behaviour is exactly the slow learner's.
The slow learner's state (memory, prior, recognizer, library) is never modified here.
"""
from __future__ import annotations

import math
import types
from dataclasses import dataclass, field

import numpy as np

from ..ws.features import task_features
from ..ws.program import Grammar
from . import prior as PR
from .nearmiss import NearMissCollector


@dataclass
class FastConfig:
    a: float = 2.0                  # Dirichlet concentration around the slow distribution
    kernel: str = "none"            # none | feat
    tau: float = 1.0
    metric: list | None = None      # per-feature scale for the kernel (default: 1 / sd of the slow recognizer)
    w_verified: float = 1.0
    w_nearmiss: float = 0.0         # 0 = failures are ignored (the slow learner's rule)
    nm_mass: float = 1.0            # total program-equivalents of one failed task's near-miss evidence
    nm_n: int = 16
    target: str = "cond"            # which slow phase the local evidence modifies: cond | uncond | both
    online: bool = True             # support tasks are themselves searched with the adapted grammar
    mode: str = "mix"               # mix: the fast posterior replaces the targeted slow phase
                                    # phase: a separate "fast" phase gets `share` of the SAME total budget and the
                                    #        slow phases keep their own grammars on the rest (protected allocation)
    share: float = 0.25


@dataclass
class Item:
    feats: np.ndarray
    ev: dict
    kind: str
    weight: float = 1.0
    meta: dict = field(default_factory=dict)


class FastState:
    def __init__(self):
        self.items: list[Item] = []

    def reset(self):
        self.items = []

    def __len__(self):
        return len(self.items)


def _slow_P(L, feats, phase: str) -> dict:
    if phase == "cond" and L.has_recognizer():
        return PR.from_logw(L.recog.task_logw(feats, L.base_logp(), L.cfg.eps_mix))
    return PR.from_logw(L.rec_prior_logw() if L.cfg.recog_base else L.base_logw())


def evidence_for(L, feats, st: FastState, cfg: FastConfig) -> tuple[dict, float]:
    ev: dict = {}
    mass = 0.0
    if not st.items:
        return ev, mass
    if cfg.kernel == "feat":
        sd = np.array(cfg.metric) if cfg.metric is not None else (
            1.0 / L.recog.sd if L.recog is not None else np.ones_like(feats))
    for it in st.items:
        w = it.weight * (cfg.w_verified if it.kind == "verified" else cfg.w_nearmiss)
        if w <= 0:
            continue
        if cfg.kernel == "feat":
            d = (feats - it.feats) * sd
            w *= math.exp(-float(d @ d) / (cfg.tau * len(d)))
        for n, k in it.ev.items():
            ev[n] = ev.get(n, 0.0) + w * k
        mass += w
    return ev, mass


def adapted_P(L, feats, st: FastState, cfg: FastConfig, phase: str = "cond") -> dict | None:
    ev, mass = evidence_for(L, feats, st, cfg)
    if mass <= 0:
        return None
    return PR.posterior(ev, _slow_P(L, feats, phase), cfg.a)


def attach(L, st: FastState, cfg: FastConfig):
    """Make L.wake use the fast state (instance-level override of phases_for; identity with no evidence)."""
    orig = type(L).phases_for

    def phases_for(self, feats, budget):
        if not st.items:
            return orig(self, feats, budget)
        if cfg.mode == "phase":
            P = adapted_P(self, feats, st, cfg, phase="cond" if self.has_recognizer() else "uncond")
            if P is None:
                return orig(self, feats, budget)
            bf = int(round(budget * cfg.share))
            slow = orig(self, feats, budget - bf)
            return [("fast", Grammar(self.rec_reg, PR.logw(P)), bf)] + slow
        ph = orig(self, feats, budget)
        out = []
        for name, G, b in ph:
            tgt = cfg.target in (name, "both") or (len(ph) == 1)
            if tgt:
                P = adapted_P(self, feats, st, cfg, phase=name)
                if P is not None:
                    G = Grammar(self.rec_reg if (name == "cond" or self.cfg.recog_base) else self.reg, PR.logw(P))
                    name = name + "+fast"
            out.append((name, G, b))
        return out
    L.phases_for = types.MethodType(phases_for, L)
    return L


def observe_support(L, task, budget: int, st: FastState, cfg: FastConfig) -> dict:
    """Search one support task (online: with the current fast state), then update the fast state. The slow learner
    is not updated (learn=False). Failed tasks add near-miss evidence when cfg.w_nearmiss > 0."""
    from ..ws.program import parse
    feats = task_features(task.demo_in, task.demo_out)
    col = NearMissCollector(task.demo_in, task.demo_out, keep=64) if cfg.w_nearmiss > 0 else None
    saved = list(st.items)
    if not cfg.online:
        st.items = []
    L._observe = col
    try:
        rec = L.wake(task, learn=False, budget=budget)
    finally:
        L._observe = None
        st.items = saved
    if rec.get("corpus"):
        st.items.append(Item(feats, dict(PR.counts(parse(rec["corpus"]))), "verified", 1.0,
                             {"uid": task.uid}))
    elif col is not None:
        best = col.best(cfg.nm_n)
        if best:
            z = sum(b[0] for b in best)
            ev: dict = {}
            for b in best:
                for n, k in PR.counts(b[4]).items():
                    ev[n] = ev.get(n, 0.0) + cfg.nm_mass * b[0] / z * k
            st.items.append(Item(feats, ev, "nearmiss", 1.0, {"uid": task.uid, "top": best[0][0]}))
    rec["_fast_items"] = len(st.items)
    return rec
