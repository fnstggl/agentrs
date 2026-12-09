"""R7-EB4 layout-given learners (coordinator; Round 7 = the E-B4 follow-up, reviews/R7/PLAN.md). Lives OUTSIDE src/
next to R6's r6lb.py and is imported by the evalx learner child through experiments/R7-PLAN/drive7.py, which appends
experiments/R6-PLAN/learners and experiments/R7-PLAN/learners to the child's PYTHONPATH (as R6's D-R6-DEV-2).
Factory ``r7lb:build`` with kwargs {"arm": "routeL" | "pooledL" | "derppL", "x_layout": <the episode's PUBLIC
public_info["x_layout"] string, copied verbatim into the manifest>, ...}. replayL / knnL stay in r6lb (pinned).

Every arm receives exactly the declared layout information RES-E's ``mech-layout`` receives (typed slots; slot j =
mechanism input x_j, context block cue_j, output y_j; one model shared by all slots) and nothing else: no mechanism
count, no assignment, no task ids or boundaries (``end_task`` is a no-op).

Arms
  routeL   cue-routed exact ridge, a layout-given mixture of exact linear experts. ROUTES are discovered online from
           the public context block alone: sequential DP-means on cue_j (a slot sample opens a new route iff its
           distance to every current route centroid exceeds ``tau`` and fewer than ``max_routes`` routes exist; else
           it joins the nearest centroid; centroids are running means). Each route keeps EXACT cumulative ridge
           statistics (S_r, B_r; gamma = 1, nothing discounted or overwritten) on [relu-RF_D(x_j), 1] of the slot
           samples assigned to it at insertion. Prediction: responsibilities over routes from an isotropic Gaussian
           cue model (route centroids, pooled within-route variance, log count prior), y_j = sum_r w_r W_r^T phi(x_j).
           Assignments are never revisited (no merge / split / re-fit), the raw stream is not stored.
  pooledL  the SAME learner with routing switched off (one route, the cue is ignored): identical feature map, width
           and lam. routeL - pooledL isolates "separate (versioned) statistics per discovered route" from everything
           else (R7 PLAN.md §2: the "two-version routed ridge" contrast).
  derppL   clr.neural_replay.DERpp (training loop, reservoir storing (x, y, z), persistence unchanged) whose network
           is r6lb's shared context-gated slot MLP (exactly replayL's network).
Statistics are preallocated for ``max_routes`` routes, so the measured state is constant over the stream and the
R5 byte rule sizes D exactly (experiments/R7-PLAN/r7sizing.py).
"""
from __future__ import annotations

import json
from typing import Any, Optional

import numpy as np
import scipy.linalg as sla

import r6lb

ARMS = ("routeL", "pooledL", "derppL")


class SlotRoutedRidge:
    """Cue-routed exact RF ridge over typed slots (routeL); ``routed=False`` gives the one-route control (pooledL)."""

    uses_retrieval_at_inference = False

    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", x_layout: Optional[str] = None,
                 width: int = 64, lam: float = 1.0, scale: float = 1.0, tau: float = 0.7, max_routes: int = 16,
                 routed: bool = True, var_floor: float = 1e-4, seed: int = 0, name: Optional[str] = None):
        from clr.analytic import FeatureMap
        if kind != "regression":
            raise ValueError("routeL / pooledL: regression only (E-B4)")
        self.in_dim, self.out_dim, self.kind = int(in_dim), int(out_dim), kind
        self.x_layout, self.width, self.lam, self.scale = x_layout, int(width), float(lam), float(scale)
        self.tau, self.routed, self.var_floor, self.seed = float(tau), bool(routed), float(var_floor), int(seed)
        self.lay = r6lb.parse_layout(x_layout, self.in_dim, self.out_dim)
        self.S_ = r6lb._Slots(self.lay, self.out_dim)
        if self.routed and self.S_.dg == 0:
            raise ValueError("routeL needs a declared context block")
        self.R = int(max_routes) if self.routed else 1
        self.fmap = FeatureMap("relu", self.S_.dm, self.width, seed=self.seed, scale=self.scale, bias=True)
        F, k, dg = self.fmap.dim, self.S_.k, max(self.S_.dg, 1)
        self.F = F
        self.S = np.zeros((self.R, F, F))
        self.B = np.zeros((self.R, F, k))
        self.cnt = np.zeros(self.R)
        self.c1 = np.zeros((self.R, dg))
        self.c2 = np.zeros(self.R)
        self.n_routes = 0 if self.routed else 1
        self.n_observed = 0
        self.train_flops = 0.0
        self._W: list = [None] * self.R
        arm = "routeL" if self.routed else "pooledL"
        self.name = name or f"{arm}[D={self.width},R={self.R},tau={self.tau},lam={self.lam}]"

    # ----------------------------------------------------------------------------------------------------- routing
    def _assign(self, G: np.ndarray) -> np.ndarray:
        """Sequential DP-means in stream order (row-major, slot order); updates centroid statistics."""
        out = np.empty(len(G), np.int64)
        t2 = self.tau * self.tau
        for i in range(len(G)):
            g = G[i]
            nr = self.n_routes
            if nr == 0:
                j = 0
                self.n_routes = 1
            else:
                mu = self.c1[:nr] / self.cnt[:nr, None]
                d2 = ((mu - g) ** 2).sum(1)
                j = int(np.argmin(d2))
                if d2[j] > t2 and nr < self.R:
                    j = nr
                    self.n_routes = nr + 1
            self.c1[j] += g
            self.c2[j] += float(g @ g)
            self.cnt[j] += 1.0
            out[i] = j
        return out

    def _resp(self, G: np.ndarray) -> np.ndarray:
        nr = self.n_routes
        n = self.cnt[:nr]
        mu = self.c1[:nr] / n[:, None]
        within = float((self.c2[:nr] - n * (mu * mu).sum(1)).sum())
        var = max(within / (self.S_.dg * n.sum()), self.var_floor)
        d2 = ((G[:, None, :] - mu[None]) ** 2).sum(2)
        logw = np.log(n)[None] - d2 / (2.0 * var)
        logw -= logw.max(1, keepdims=True)
        w = np.exp(logw)
        return w / w.sum(1, keepdims=True)

    def _Wr(self, r: int) -> np.ndarray:
        if self._W[r] is None:
            A = self.S[r] + self.lam * np.eye(self.F)
            self._W[r] = sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False), self.B[r],
                                       check_finite=False)
        return self._W[r]

    # ---------------------------------------------------------------------------------------------------- contract
    def observe(self, x, y, task_id=None) -> None:
        X = np.asarray(x, np.float64).reshape(len(x), -1)
        Z = self.fmap(self.S_.stack(X, self.S_.mech))
        T = self.S_.targets(y)
        if self.routed:
            r = self._assign(self.S_.stack(X, self.S_.ctx))
        else:
            r = np.zeros(len(Z), np.int64)
            self.cnt[0] += len(Z)
        for j in np.unique(r):
            idx = r == j
            Zj = Z[idx]
            self.S[j] += Zj.T @ Zj
            self.B[j] += Zj.T @ T[idx]
            self._W[j] = None
        self.train_flops += 2.0 * len(Z) * self.F * (self.F + self.S_.k)
        self.n_observed += len(X)

    def predict(self, x, task_id=None) -> np.ndarray:
        X = np.asarray(x, np.float64).reshape(len(x), -1)
        n = len(X)
        Z = self.fmap(self.S_.stack(X, self.S_.mech))
        if self.n_routes == 0 or self.cnt[:max(self.n_routes, 1)].sum() == 0:
            return np.zeros((n, self.out_dim))
        if not self.routed or self.n_routes == 1:
            P = Z @ self._Wr(0)
        else:
            w = self._resp(self.S_.stack(X, self.S_.ctx))
            P = np.zeros((len(Z), self.S_.k))
            for r in range(self.n_routes):
                P += w[:, r:r + 1] * (Z @ self._Wr(r))
        return self.S_.unstack(P, n)

    def end_task(self, task_id=None) -> None:
        return None

    def diagnostics(self) -> dict:
        nr = self.n_routes
        return {"n_modules": int(nr), "route_counts": [int(c) for c in self.cnt[:nr]],
                "routes_ge_1pct": int((self.cnt[:nr] >= 0.01 * max(self.cnt.sum(), 1.0)).sum())}

    def config(self) -> dict:
        return {"arm": "routeL" if self.routed else "pooledL", "x_layout": self.x_layout, "width": self.width,
                "lam": self.lam, "scale": self.scale, "tau": self.tau, "max_routes": self.R, "routed": self.routed,
                "var_floor": self.var_floor, "seed": self.seed, "F": self.F}

    def state_dict(self) -> dict:
        return {"fmap": self.fmap.config(), "S": self.S, "B": self.B, "cnt": self.cnt, "c1": self.c1, "c2": self.c2,
                "n_routes": int(self.n_routes), "n_observed": int(self.n_observed),
                "train_flops": float(self.train_flops), "config": json.dumps(self.config(), sort_keys=True)}

    def load_state_dict(self, sd: dict) -> None:
        from clr.analytic import FeatureMap
        fm = FeatureMap.from_config(sd["fmap"])
        if fm.content_hash() != self.fmap.content_hash():
            raise RuntimeError("routeL: feature map differs from the configured one")
        if json.loads(sd["config"]) != json.loads(json.dumps(self.config(), sort_keys=True)):
            raise RuntimeError("routeL: configuration differs from the saved one")
        self.fmap = fm
        self.S, self.B = np.array(sd["S"], np.float64), np.array(sd["B"], np.float64)
        self.cnt, self.c1, self.c2 = (np.array(sd[k], np.float64) for k in ("cnt", "c1", "c2"))
        self.n_routes, self.n_observed = int(sd["n_routes"]), int(sd["n_observed"])
        self.train_flops = float(sd["train_flops"])
        self._W = [None] * self.R

    def resources(self) -> dict:
        pb = sum(int(a.nbytes) for a in (self.S, self.B, self.cnt, self.c1, self.c2))
        return {"n_params_total": int(self.R * self.F * self.S_.k), "n_params_active": int(self.R * self.F * self.S_.k),
                "persistent_bytes": pb, "regenerable_bytes": int(self.fmap.W.nbytes + self.fmap.b.nbytes),
                "stored_samples": 0, "train_flops": float(self.train_flops),
                "notes": (f"layout-given cue-routed exact RF ridge: {self.n_routes}/{self.R} routes, F = {self.F}"
                          if self.routed else f"layout-given pooled exact RF ridge (one route), F = {self.F}")}


def _derpp_cls():
    from clr.neural_replay import DERpp

    class SlotDERpp(DERpp):
        """clr.neural_replay.DERpp with r6lb's shared, context-gated slot network (training loop unchanged)."""

        def __init__(self, in_dim, out_dim, kind="regression", x_layout: Optional[str] = None, name=None, **kw):
            if kind != "regression":
                raise ValueError("derppL: regression only (E-B4)")
            self.x_layout = x_layout
            self.lay = r6lb.parse_layout(x_layout, int(in_dim), int(out_dim))
            self.S_ = r6lb._Slots(self.lay, int(out_dim))
            super().__init__(in_dim, out_dim, kind, name=name or f"derppL[M={kw.get('budget', 200)}]", **kw)

        def _build_net(self):
            return r6lb._slot_net_cls()(self.S_, self.out_dim, self.hidden, self.dtype, self.gen)

        def config(self) -> dict:
            return {**super().config(), "arm": "derppL", "x_layout": self.x_layout}

        def notes(self) -> str:
            return (f"layout-given DER++: shared {self.S_.p}-slot MLP, context-gated last hidden layer; stores up to "
                    f"{self.budget} raw rows + outputs at insertion (reservoir)")

    return SlotDERpp


def build(public_spec: dict, arm: str, seed: int = 0, x_layout: Optional[str] = None, **kw: Any):
    """Learner-process factory: build(public_spec, arm=..., x_layout=<public string>, seed=..., **knobs)."""
    in_dim, out_dim, kind = int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"]
    kw = dict(kw)
    if arm in ("routeL", "pooledL"):
        return SlotRoutedRidge(in_dim, out_dim, kind, x_layout=x_layout, seed=seed, routed=(arm == "routeL"), **kw)
    if arm == "derppL":
        from clr.neural_base import set_threads
        set_threads(1)
        if "hidden" in kw:
            kw["hidden"] = tuple(int(h) for h in kw["hidden"])
        return _derpp_cls()(in_dim, out_dim, kind, x_layout=x_layout, seed=seed, **kw)
    raise KeyError(f"unknown R7 layout-given arm {arm!r}; known: {ARMS}")


__all__ = ["ARMS", "build", "SlotRoutedRidge"]
