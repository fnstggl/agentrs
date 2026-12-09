"""R6-CONFIRM schema-matched ("layout-given") baselines: B-RP-L / B-RF-L / B-KNN-L (reviews/R3/REQUESTS.md, Q-SYNVCEN-3,
Q-ADVFAIR-3). Owner R6-CONFIRM; lives OUTSIDE src/ (write scope of Round 6) and is imported by the evalx learner child
through the R6 driver, which appends this directory to the child's PYTHONPATH (experiments/R6-PLAN/drive6.py;
declared deviation D-R6 in reviews/R6/PLAN.md). Factory: ``r6lb:build`` with kwargs {"arm": "ridgeL" | "replayL" |
"knnL", "x_layout": <the episode's PUBLIC public_info["x_layout"] string, copied verbatim into the manifest>, ...}.

Each arm receives exactly the declared layout information the schema-conditional candidates receive, and nothing
else (no generator object, no mechanism count, no assignment):

* E-B4 ``[x_1..x_p (d_s each), cue_1..cue_p (d_c each)]`` -> p typed slots; slot j's mechanism input is x_j, its
  context block is cue_j, its output is y_j; ONE model shared by all slots (the typed-slot declaration that RES-E's
  ``mech-layout`` receives as ``shared`` + ``ctx_map``, clr.baselines.layouts).
* E-B3 ``[x(d), e(m)]`` -> one "slot": mechanism input x, context (descriptor) block e, all outputs (the declaration
  CRISP's ``tensor`` family and VCEN's ``*_schema`` arms receive).

Arms (all regression-only; E-B3 / E-B4 are regression families):
  ridgeL   exact cumulative RF ridge (clr.analytic.RidgeStats, gamma = 1, no protection) on the tensor features
           [relu-RF_D(mech), 1] (x) [ctx, 1] of each slot, statistics shared by all slots. On E-B3 this is the
           function class of CRISP's tensor block (e (x) [RF(x), 1]) and of VCEN's tensor family
           (RF'(x) (x) [e, 1]) plus the plain [RF(x), 1] block, without any protection / gating / versioning.
  replayL  MLP + reservoir replay (clr.neural_replay.Replay, unchanged training loop, buffer and persistence) whose
           network is applied per slot with shared weights: h1 = relu(W1 [mech_j, ctx_j] + b1),
           h2 = relu(W2 h1 + b2) * (G ctx_j + g) (the declared context block enters multiplicatively: SYN-VCEN's
           B-RP-L "hidden (.) linear(e)"; G = 0, g = 1 at initialisation, so it starts as the plain shared slot MLP),
           y_j = W3 h2 + b3. The buffer stores raw rows (bytes identical to storing the p slot samples).
  knnL     k-NN (clr.baselines.memory.KNN, unchanged) over slot samples [mech_j, ctx_j] -> y_j, shared by all slots
           (capacity counted in slot samples). On E-B3 (one slot holding every column) it equals plain kNN, so it is
           only run on E-B4.
Size knobs (RF width D, hidden width + buffer rows, kNN capacity) are set by the R5 byte rule
(experiments/R6-PLAN/r6sizing.py, same procedure as clr.baselines.sizing).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Optional

import numpy as np

SLOTS_RE = re.compile(r"\[x_1\.\.x_(\d+) \((\d+) each\), cue_1\.\.cue_(\d+) \((\d+) each\)\]")
XE_RE = re.compile(r"\[x\((\d+)\), e\((\d+)\)\]")
ARMS = ("ridgeL", "replayL", "knnL")


# =====================================================================================================================
# layout
# =====================================================================================================================
def parse_layout(x_layout: str, in_dim: int, out_dim: int) -> dict:
    """PUBLIC x_layout string -> {"kind", "raw", "slots": [{"mech": cols, "ctx": cols, "out": cols}, ...]}.
    All slots have equal widths (one shared model); the slots' output columns partition range(out_dim)."""
    if not x_layout:
        raise ValueError("layout-given baselines need the public x_layout string")
    s = str(x_layout).strip()
    m = SLOTS_RE.fullmatch(s)
    if m:
        p, ds, pc, dc = (int(g) for g in m.groups())
        if pc != p:
            raise ValueError(f"slot count mismatch in {s!r}")
        if p * (ds + dc) != in_dim or out_dim != p:
            raise ValueError(f"layout {s!r} does not match in_dim {in_dim} / out_dim {out_dim}")
        slots = [{"mech": list(range(j * ds, (j + 1) * ds)),
                  "ctx": list(range(p * ds + j * dc, p * ds + (j + 1) * dc)) if dc else [],
                  "out": [j]} for j in range(p)]
        return {"kind": "slots", "raw": s, "slots": slots}
    m = XE_RE.fullmatch(s)
    if m:
        d, e = (int(g) for g in m.groups())
        if d + e != in_dim:
            raise ValueError(f"layout {s!r} does not match in_dim {in_dim}")
        return {"kind": "x_e", "raw": s,
                "slots": [{"mech": list(range(d)), "ctx": list(range(d, d + e)), "out": list(range(out_dim))}]}
    raise ValueError(f"no layout-given baseline parser for x_layout {s!r}")


class _Slots:
    """Index helpers: rows (n, in_dim) -> slot samples (n * p, .), slot-major within a row (row i, slot j at i*p+j)."""

    def __init__(self, lay: dict, out_dim: int):
        sl = lay["slots"]
        self.p = len(sl)
        self.dm, self.dg, self.k = len(sl[0]["mech"]), len(sl[0]["ctx"]), len(sl[0]["out"])
        if any((len(s["mech"]), len(s["ctx"]), len(s["out"])) != (self.dm, self.dg, self.k) for s in sl):
            raise ValueError("unequal slot widths: no shared model")
        self.mech = np.array([s["mech"] for s in sl], np.int64)                   # (p, dm)
        self.ctx = np.array([s["ctx"] for s in sl], np.int64).reshape(self.p, self.dg)
        self.unit = np.concatenate([self.mech, self.ctx], 1)                      # (p, dm + dg)
        self.outc = np.array([s["out"] for s in sl], np.int64)                    # (p, k)
        order = self.outc.reshape(-1)
        if sorted(order.tolist()) != list(range(out_dim)):
            raise ValueError("slot outputs must partition the output columns")
        self.inv = np.argsort(order, kind="stable")

    def stack(self, X: np.ndarray, cols: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float64).reshape(len(X), -1)
        return X[:, cols].reshape(len(X) * self.p, cols.shape[1])

    def targets(self, Y: np.ndarray) -> np.ndarray:
        Y = np.asarray(Y, np.float64).reshape(len(Y), -1)
        return Y[:, self.outc].reshape(len(Y) * self.p, self.k)

    def unstack(self, P: np.ndarray, n: int) -> np.ndarray:
        return np.asarray(P).reshape(n, self.p * self.k)[:, self.inv]


# =====================================================================================================================
# ridgeL
# =====================================================================================================================
class SlotTensorRidge:
    """Exact cumulative ridge (gamma = 1) on [relu-RF_D(mech), 1] (x) [ctx, 1], shared by all slots."""

    uses_retrieval_at_inference = False

    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", x_layout: Optional[str] = None,
                 width: int = 64, lam: float = 1.0, scale: float = 1.0, seed: int = 0, name: Optional[str] = None):
        from clr.analytic import FeatureMap, RidgeStats
        if kind != "regression":
            raise ValueError("ridgeL: regression only (E-B3 / E-B4)")
        self.in_dim, self.out_dim, self.kind = int(in_dim), int(out_dim), kind
        self.x_layout, self.width, self.lam, self.scale, self.seed = x_layout, int(width), float(lam), float(scale), \
            int(seed)
        self.lay = parse_layout(x_layout, self.in_dim, self.out_dim)
        self.S_ = _Slots(self.lay, self.out_dim)
        self.fmap = FeatureMap("relu", self.S_.dm, self.width, seed=self.seed, scale=self.scale, bias=True)
        self.F = self.fmap.dim * (self.S_.dg + 1)
        self.stats = RidgeStats(self.F, self.S_.k, self.lam, 1.0)
        self.train_flops = 0.0
        self.n_observed = 0
        self.name = name or f"ridgeL[D={self.width},F={self.F},lam={self.lam}]"

    def features(self, X: np.ndarray) -> np.ndarray:
        P = self.fmap(self.S_.stack(X, self.S_.mech))                    # (n p, D + 1)
        if self.S_.dg == 0:
            return P
        G = self.S_.stack(X, self.S_.ctx)
        Gb = np.concatenate([G, np.ones((len(G), 1))], 1)                # (n p, dg + 1)
        return (P[:, :, None] * Gb[:, None, :]).reshape(len(P), -1)

    def observe(self, x, y, task_id=None) -> None:
        Z = self.features(x)
        self.stats.update(Z, self.S_.targets(y))
        self.train_flops += 2.0 * len(Z) * self.F * (self.F + self.S_.k)
        self.n_observed += len(np.asarray(x).reshape(len(x), -1))

    def predict(self, x, task_id=None) -> np.ndarray:
        n = len(np.asarray(x).reshape(len(x), -1))
        return self.S_.unstack(self.stats.predict(self.features(x)), n)

    def end_task(self, task_id=None) -> None:
        return None

    def config(self) -> dict:
        return {"arm": "ridgeL", "x_layout": self.x_layout, "width": self.width, "lam": self.lam, "scale": self.scale,
                "seed": self.seed, "F": self.F}

    def state_dict(self) -> dict:
        return {"fmap": self.fmap.config(), "stats": self.stats.state_dict(), "n_observed": int(self.n_observed),
                "train_flops": float(self.train_flops), "config": json.dumps(self.config(), sort_keys=True)}

    def load_state_dict(self, sd: dict) -> None:
        from clr.analytic import FeatureMap
        fm = FeatureMap.from_config(sd["fmap"])
        if fm.content_hash() != self.fmap.content_hash():
            raise RuntimeError("ridgeL: feature map differs from the configured one")
        self.fmap = fm
        self.stats.load_state_dict(sd["stats"])
        self.n_observed, self.train_flops = int(sd["n_observed"]), float(sd["train_flops"])

    def resources(self) -> dict:
        return {"n_params_total": int(self.F * self.S_.k), "n_params_active": int(self.F * self.S_.k),
                "persistent_bytes": int(self.stats.persistent_bytes()),
                "regenerable_bytes": int(self.fmap.W.nbytes + self.fmap.b.nbytes), "stored_samples": 0,
                "train_flops": float(self.train_flops),
                "notes": f"layout-given exact RF ridge, tensor features (D+1)(dg+1) = {self.F}, shared over "
                         f"{self.S_.p} slot(s)"}


# =====================================================================================================================
# replayL
# =====================================================================================================================
def _slot_net_cls():
    import torch
    import torch.nn as nn

    class SlotGatedNet(nn.Module):
        """Shared per-slot MLP; the declared context block gates the last hidden layer multiplicatively."""

        def __init__(self, slots: _Slots, out_dim: int, hidden, dtype, gen):
            super().__init__()
            h1, h2 = (int(h) for h in hidden)
            self.p, self.k, self.dg, self.out_dim = slots.p, slots.k, slots.dg, int(out_dim)
            du = slots.dm + slots.dg
            self.l1 = nn.Linear(du, h1, dtype=dtype)
            self.l2 = nn.Linear(h1, h2, dtype=dtype)
            self.l3 = nn.Linear(h2, slots.k, dtype=dtype)
            self.gate = nn.Linear(slots.dg, h2, dtype=dtype) if slots.dg else None
            # plain python attributes (NOT buffers): the layout is config, not persistent state
            self._unit = torch.as_tensor(slots.unit)
            self._ctx = torch.as_tensor(slots.ctx)
            self._inv = torch.as_tensor(slots.inv)
            self.sizes = [du, h1, h2, slots.k]
            self.reset_parameters(gen)

        @torch.no_grad()
        def reset_parameters(self, gen=None) -> None:
            g = math.sqrt(2.0)                               # relu gain, Kaiming-uniform bound as clr.neural_base.MLP
            for L, gain in ((self.l1, g), (self.l2, g), (self.l3, 1.0)):
                b = gain * math.sqrt(3.0 / L.in_features)
                L.weight.copy_(torch.empty_like(L.weight).uniform_(-b, b, generator=gen))
                L.bias.zero_()
            if self.gate is not None:
                self.gate.weight.zero_()
                self.gate.bias.fill_(1.0)

        def forward(self, X):
            n = X.shape[0]
            U = X[:, self._unit]                             # (n, p, du)
            h = torch.relu(self.l2(torch.relu(self.l1(U))))
            if self.gate is not None:
                h = h * self.gate(X[:, self._ctx])           # (n, p, h2) * (n, p, h2)
            o = self.l3(h).reshape(n, self.p * self.k)
            return o[:, self._inv]

        def macs(self) -> int:
            du, h1, h2, k = self.sizes
            return int(self.p * (du * h1 + h1 * h2 + self.dg * h2 + h2 * k))

    return SlotGatedNet


def _replay_cls():
    from clr.neural_replay import Replay

    class SlotReplay(Replay):
        """clr.neural_replay.Replay with the shared, context-gated slot network (training loop unchanged)."""

        def __init__(self, in_dim, out_dim, kind="regression", x_layout: Optional[str] = None, name=None, **kw):
            if kind != "regression":
                raise ValueError("replayL: regression only (E-B3 / E-B4)")
            self.x_layout = x_layout
            self.lay = parse_layout(x_layout, int(in_dim), int(out_dim))
            self.S_ = _Slots(self.lay, int(out_dim))
            super().__init__(in_dim, out_dim, kind, name=name or f"replayL[M={kw.get('budget', 200)}]", **kw)

        def _build_net(self):
            return _slot_net_cls()(self.S_, self.out_dim, self.hidden, self.dtype, self.gen)

        def config(self) -> dict:
            return {**super().config(), "arm": "replayL", "x_layout": self.x_layout}

        def notes(self) -> str:
            return (f"layout-given replay (B-RP-L): shared {self.S_.p}-slot MLP, context-gated last hidden layer; "
                    f"stores up to {self.budget} raw rows (reservoir)")

    return SlotReplay


# =====================================================================================================================
# knnL
# =====================================================================================================================
class SlotKNN:
    """clr.baselines.memory.KNN over slot samples [mech_j, ctx_j] -> y_j, one store shared by all slots."""

    uses_retrieval_at_inference = True

    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", x_layout: Optional[str] = None,
                 capacity: int = 1000, k: int = 1, seed: int = 0, name: Optional[str] = None):
        from clr.baselines.memory import KNN
        if kind != "regression":
            raise ValueError("knnL: regression only (E-B4)")
        self.in_dim, self.out_dim, self.kind, self.x_layout = int(in_dim), int(out_dim), kind, x_layout
        self.lay = parse_layout(x_layout, self.in_dim, self.out_dim)
        self.S_ = _Slots(self.lay, self.out_dim)
        self.inner = KNN(self.S_.dm + self.S_.dg, self.S_.k, "regression", capacity=int(capacity), k=int(k),
                         seed=int(seed))
        self.capacity, self.k, self.seed = int(capacity), int(k), int(seed)
        self.train_flops = 0.0
        self.n_observed = 0
        self.name = name or f"knnL[k={self.k},cap={self.capacity}]"

    def observe(self, x, y, task_id=None) -> None:
        n = len(np.asarray(x).reshape(len(x), -1))
        self.inner.observe(self.S_.stack(x, self.S_.unit), self.S_.targets(y))
        self.n_observed += n

    def predict(self, x, task_id=None) -> np.ndarray:
        n = len(np.asarray(x).reshape(len(x), -1))
        return self.S_.unstack(self.inner.predict(self.S_.stack(x, self.S_.unit)), n)

    def end_task(self, task_id=None) -> None:
        return None

    def state_dict(self) -> dict:
        return {"inner": self.inner.state_dict(), "n_observed": int(self.n_observed),
                "config": json.dumps({"arm": "knnL", "x_layout": self.x_layout, "capacity": self.capacity,
                                      "k": self.k, "seed": self.seed}, sort_keys=True)}

    def load_state_dict(self, sd: dict) -> None:
        self.inner.load_state_dict(sd["inner"])
        self.n_observed = int(sd["n_observed"])

    def resources(self) -> dict:
        r = dict(self.inner.resources())
        r["notes"] = f"layout-given kNN over {self.S_.p}-slot samples (capacity {self.capacity} slot samples)"
        return r


# =====================================================================================================================
# factory
# =====================================================================================================================
def build(public_spec: dict, arm: str, seed: int = 0, x_layout: Optional[str] = None, **kw: Any):
    """Learner-process factory: build(public_spec, arm=..., x_layout=<public string>, seed=..., **knobs)."""
    in_dim, out_dim, kind = int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"]
    kw = dict(kw)
    if arm == "ridgeL":
        return SlotTensorRidge(in_dim, out_dim, kind, x_layout=x_layout, seed=seed, **kw)
    if arm == "knnL":
        return SlotKNN(in_dim, out_dim, kind, x_layout=x_layout, seed=seed, **kw)
    if arm == "replayL":
        from clr.neural_base import set_threads
        set_threads(1)
        if "hidden" in kw:
            kw["hidden"] = tuple(int(h) for h in kw["hidden"])
        return _replay_cls()(in_dim, out_dim, kind, x_layout=x_layout, seed=seed, **kw)
    raise KeyError(f"unknown layout-given arm {arm!r}; known: {ARMS}")


__all__ = ["ARMS", "build", "parse_layout", "SlotTensorRidge", "SlotKNN"]
