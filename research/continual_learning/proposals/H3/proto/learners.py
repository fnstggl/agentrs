"""clr.core.Learner wrappers for the H3 families.

H3Learner covers (by configuration):
  ft          plain fine-tuning (protect="none", keys none)
  fresh       re-initialised at every boundary (plasticity reference)
  replay      fine-tuning + reservoir replay at a given sample budget
  nsp-*       exact layer-wise null-space projection of the committed displacement (protect exact | gpm | slot)
  psp-*       context-keyed superposition (binary keys on every layer input), no projection
  kns-*       keyed superposition + exact null-space projection (combination of A and B)
Context ids are the learner's own boundary counter (never the stream's task id) except with router="oracle" at test,
which is only run under the ORACLE setting and only reported as oracle.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from clr.analytic import FeatureMap, RidgeStats  # noqa: E402
from clr.core import BaseLearner, nbytes_of  # noqa: E402

from nsp import Net, Opt, Protector, loss_fn  # noqa: E402


class H3Learner(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, classification: bool, name: str, hidden=(256, 256), act="relu",
                 kwta: int = 0, seed: int = 0, opt: str = "adam", lr: float = 1e-3, wd: float = 0.0,
                 proj: str = "disp", protect: str = "none", protect_set="all", eps_th: float = 0.97,
                 key_kind: str = "none", router: str = "none", steps: int = 1, n_ctx_max: int = 256,
                 audit_n: int = 20, fresh: bool = False, replay_budget: int = 0, router_dim: int = 1024,
                 router_lam: float = 1.0, protect_max: int = 400):
        super().__init__()
        self.cfg = dict(in_dim=in_dim, out_dim=out_dim, classification=classification, hidden=tuple(hidden), act=act,
                        kwta=kwta, seed=seed, opt=opt, lr=lr, wd=wd, proj=proj, protect=protect,
                        protect_set=protect_set, eps_th=eps_th, key_kind=key_kind, router=router, steps=steps,
                        n_ctx_max=n_ctx_max, fresh=fresh, replay_budget=replay_budget, router_dim=router_dim,
                        protect_max=protect_max)
        self.name = name
        self.classification = classification
        self.rng = np.random.default_rng(seed + 17)
        self.seed = seed
        self._build(seed)
        self.cur_ctx = 0
        self.buf_x: list[np.ndarray] = []
        self.buf_y: list[np.ndarray] = []
        self.audit: list[tuple] = []          # (X, ctx, out_ref) — evaluator-only, not persistent learner memory
        self.log: list[dict] = []
        self.audit_n = audit_n
        # router (task-agnostic context inference): exact cumulative ridge on fixed random ReLU features
        self.router = None
        self._router_seen: set = set()
        if key_kind != "none" and router == "ridge":
            self.rfmap = FeatureMap("relu", in_dim, router_dim, seed=seed + 999, scale=1.0, bias=True)
            self.router = RidgeStats(self.rfmap.dim, n_ctx_max, lam=router_lam)
        # replay
        self.rep_x: list[np.ndarray] = []
        self.rep_y: list[np.ndarray] = []
        self.rep_c: list[int] = []
        self.rep_seen = 0

    # ---------------------------------------------------------------------------------------------------------------
    def _build(self, seed: int) -> None:
        c = self.cfg
        self.net = Net(c["in_dim"], c["out_dim"], c["hidden"], c["act"], seed=seed, kwta=c["kwta"],
                       key_kind=c["key_kind"], n_ctx=c["n_ctx_max"])
        self.prot = Protector(self.net.dims_in, c["protect"], c["eps_th"]) if c["protect"] != "none" else None
        self.opt = Opt(self.net.W, c["opt"], c["lr"], wd=c["wd"], proj=c["proj"])

    def _ctx_train(self) -> Optional[int]:
        return self.cur_ctx if self.cfg["key_kind"] != "none" else None

    # ---------------------------------------------------------------------------------------------------------------
    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64)
        self.buf_x.append(x)
        self.buf_y.append(np.asarray(y))
        if self.router is not None:   # each DISTINCT sample of the task enters the router's ridge statistics once
            keep = []
            for i in range(len(x)):
                h = x[i].tobytes()
                if h not in self._router_seen:
                    self._router_seen.add(h)
                    keep.append(i)
            if keep:
                xr = x[keep]
                Y = np.zeros((len(xr), self.cfg["n_ctx_max"]))
                Y[:, self.cur_ctx] = 1.0
                self.router.update(self.rfmap(xr), Y)
        xb, yb = x, np.asarray(y)
        ctx = self._ctx_train()
        cb = None
        if self.cfg["replay_budget"] and self.rep_x:
            k = min(len(x), len(self.rep_x))
            idx = self.rng.choice(len(self.rep_x), k, replace=False)
            xb = np.concatenate([x, np.stack([self.rep_x[i] for i in idx])])
            yb = np.concatenate([yb, np.stack([self.rep_y[i] for i in idx])])
            if ctx is not None:
                cb = np.concatenate([np.full(len(x), ctx), np.array([self.rep_c[i] for i in idx])])
        for _ in range(self.cfg["steps"]):
            out = self.net.forward(xb, ctx if cb is None else cb)
            loss = loss_fn(out, yb, self.classification)
            loss.backward()
            self.opt.step(self.prot)
        self.train_flops += 6.0 * self.cfg["steps"] * len(xb) * self.net.n_params()
        self.n_observed += len(x)
        if self.cfg["replay_budget"]:
            for i in range(len(x)):
                self.rep_seen += 1
                if len(self.rep_x) < self.cfg["replay_budget"]:
                    self.rep_x.append(x[i]); self.rep_y.append(np.asarray(y)[i]); self.rep_c.append(ctx or 0)
                else:
                    j = self.rng.integers(self.rep_seen)
                    if j < self.cfg["replay_budget"]:
                        self.rep_x[j] = x[i]; self.rep_y[j] = np.asarray(y)[i]; self.rep_c[j] = ctx or 0

    def end_task(self, task_id=None):
        X = np.concatenate(self.buf_x) if self.buf_x else np.zeros((0, self.cfg["in_dim"]))
        if len(X):
            X = np.unique(X, axis=0)       # multi-epoch streams revisit samples: protect DISTINCT task inputs only
        ctx = self._ctx_train()
        rec = {"ctx": self.cur_ctx}
        if len(X):
            ps = self.cfg["protect_set"]
            if ps == "all":
                idx = np.arange(len(X))
                if len(idx) > self.cfg["protect_max"]:
                    idx = self.rng.choice(len(X), self.cfg["protect_max"], replace=False)
            else:
                idx = self.rng.choice(len(X), min(int(ps), len(X)), replace=False)
            P = X[idx]
            with torch.no_grad():
                out, ins = self.net.forward(P, ctx, return_inputs=True)
            if self.prot is not None:
                rec["resid_frac_before"] = [self.prot.residual_fraction(l, h) for l, h in enumerate(ins)]
                rec["added"] = self.prot.add(ins)
                rec["rank"] = self.prot.rank()
                rec["nullity"] = self.prot.nullity()
            na = min(self.audit_n, len(P))
            self.audit.append((P[:na].copy(), ctx, out[:na].detach().numpy().copy()))
        self.log.append(rec)
        if self.cfg["fresh"]:
            self._build(self.seed + 1000 * (self.cur_ctx + 1))
        else:
            self.opt.reset()
        self.cur_ctx += 1
        self.buf_x, self.buf_y = [], []
        self._router_seen = set()

    # ---------------------------------------------------------------------------------------------------------------
    def route(self, x) -> np.ndarray:
        n_seen = min(self.cur_ctx + (1 if self.buf_x else 0), self.cfg["n_ctx_max"])
        n_seen = max(n_seen, 1)
        if self.cfg["router"] == "ridge":
            s = self.router.predict(self.rfmap(x))[:, :n_seen]
            return s.argmax(1)
        if self.cfg["router"] == "conf":
            best = np.full(len(x), -np.inf)
            arg = np.zeros(len(x), int)
            with torch.no_grad():
                for c in range(n_seen):
                    o = self.net.forward(x, c)
                    conf = (torch.softmax(o, 1).max(1).values if self.classification else -o.abs().sum(1)).numpy()
                    upd = conf > best
                    best[upd] = conf[upd]
                    arg[upd] = c
            return arg
        raise ValueError(self.cfg["router"])

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64)
        with torch.no_grad():
            if self.cfg["key_kind"] == "none":
                return self.net.forward(x).numpy()
            if self.cfg["router"] == "oracle":
                if task_id is None:
                    raise RuntimeError("oracle router used without task id")
                return self.net.forward(x, int(task_id)).numpy()
            ctx = self.route(x)
            return self.net.forward(x, ctx).numpy()

    # ---------------------------------------------------------------------------------------------------------------
    def audit_report(self) -> dict:
        """Exactness of the stored computation on protected/audited samples (context given = stored computation)."""
        if not self.audit:
            return {}
        max_abs, max_rel, bit, flips, n = 0.0, 0.0, 0, 0, 0
        per_task_max = []
        with torch.no_grad():
            for P, ctx, ref in self.audit:
                now = self.net.forward(P, ctx).numpy()
                dev = np.abs(now - ref)
                scale = max(np.abs(ref).max(), 1e-12)
                max_abs = max(max_abs, float(dev.max()))
                max_rel = max(max_rel, float(dev.max() / scale))
                per_task_max.append(float(dev.max() / scale))
                bit += int((now == ref).all(axis=1).sum())
                if self.classification:
                    flips += int((now.argmax(1) != ref.argmax(1)).sum())
                n += len(P)
        return {"audit_n": n, "audit_max_abs": max_abs, "audit_max_rel": max_rel, "audit_bitwise_frac": bit / max(n, 1),
                "audit_argmax_flips": flips, "audit_per_task_max_rel": per_task_max}

    def routing_accuracy(self, tasks) -> float:
        if self.router is None and self.cfg["router"] != "conf":
            return float("nan")
        acc = []
        for i, t in enumerate(tasks):
            acc.append(float((self.route(t.x_test) == i).mean()))
        return float(np.mean(acc))

    # ---------------------------------------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        sd = {"cfg": self.cfg, "W": self.net.state(), "cur_ctx": self.cur_ctx, "name": self.name}
        if self.prot is not None:
            sd["Q"] = [q.numpy().copy() for q in self.prot.Q]
            sd["frozen"] = [f.numpy().copy() for f in self.prot.frozen]
        if self.router is not None:
            sd["router"] = self.router.state_dict()
            sd["rfmap"] = self.rfmap.config()
        if self.cfg["replay_budget"]:
            sd["rep_x"] = np.array(self.rep_x); sd["rep_y"] = np.array(self.rep_y); sd["rep_c"] = np.array(self.rep_c)
        return sd

    def load_state_dict(self, sd: dict) -> None:
        self.net.load(sd["W"])
        self.cur_ctx = sd["cur_ctx"]
        if self.prot is not None:
            self.prot.Q = [torch.as_tensor(q) for q in sd["Q"]]
            self.prot.frozen = [torch.as_tensor(f) for f in sd["frozen"]]
        if self.router is not None:
            self.rfmap = FeatureMap.from_config(sd["rfmap"])
            self.router.load_state_dict(sd["router"])

    def resources(self) -> dict:
        n = self.net.n_params()
        pb = sum(w.numel() * 8 for w in self.net.W)
        prot_b = self.prot.nbytes() if self.prot is not None else 0
        router_b = self.router.persistent_bytes() if self.router is not None else 0
        rep_b = len(self.rep_x) * 8 * (self.cfg["in_dim"] + (1 if self.classification else self.cfg["out_dim"]))
        active = n
        if self.cfg["router"] == "conf":
            active = n * max(self.cur_ctx, 1)
        if self.router is not None:
            active += self.rfmap.dim * (self.cfg["in_dim"] + self.cfg["n_ctx_max"])
        return {"n_params_total": n, "n_params_active": active,
                "persistent_bytes": pb + prot_b + router_b + rep_b, "weights_bytes": pb, "protector_bytes": prot_b,
                "router_bytes": router_b, "replay_bytes": rep_b, "stored_samples": len(self.rep_x),
                "train_flops": self.train_flops,
                "rank": self.prot.rank() if self.prot is not None else None,
                "nullity": self.prot.nullity() if self.prot is not None else None}


class RoutedNSPLearner(BaseLearner):
    """Sparse addressing + exact NSP: a FIXED (parameter-free) random-hyperplane router (LSH, r planes -> 2^r experts)
    sends each input to one expert MLP; each expert has its own Protector fed only by the probes routed to it.
    Exactness: routes of protected inputs cannot change (router has no parameters) and each expert annihilates its own
    probes (Thm A1 per expert). Capacity prediction (Thm A4'): freeze point ~ sum_e (w_e + 1) instead of max_l (d_l+1).
    """

    def __init__(self, in_dim, out_dim, classification, name, n_planes=4, hidden=(64,), seed=0, lr=1e-3,
                 protect_set="all", steps=1, act="relu"):
        super().__init__()
        self.name, self.classification, self.steps = name, classification, steps
        g = np.random.default_rng(seed + 4242)
        self.planes = g.standard_normal((in_dim, n_planes))
        self.E = 2 ** n_planes
        self.nets = [Net(in_dim, out_dim, hidden, act, seed=seed * 1000 + e) for e in range(self.E)]
        self.prots = [Protector(n.dims_in, "exact") for n in self.nets]
        self.opts = [Opt(n.W, "adam", lr, proj="disp") for n in self.nets]
        self.protect_set = protect_set
        self.rng = np.random.default_rng(seed + 17)
        self.buf: list[np.ndarray] = []
        self.audit: list[tuple] = []
        self.log: list[dict] = []
        self.cfg = {"router": "lsh", "key_kind": "none"}
        self.prot = None

    def _route(self, x):
        bits = (np.asarray(x, np.float64) @ self.planes > 0).astype(int)
        return (bits * (2 ** np.arange(bits.shape[1]))).sum(1)

    def observe(self, x, y, task_id=None):
        x = np.asarray(x, np.float64)
        y = np.asarray(y)
        self.buf.append(x)
        r = self._route(x)
        for e in np.unique(r):
            m = r == e
            for _ in range(self.steps):
                out = self.nets[e].forward(x[m])
                loss = loss_fn(out, y[m], self.classification) * (m.sum() / len(x))
                loss.backward()
                self.opts[e].step(self.prots[e])
        self.n_observed += len(x)

    def end_task(self, task_id=None):
        X = np.unique(np.concatenate(self.buf), axis=0)
        if self.protect_set != "all":
            X = X[self.rng.choice(len(X), min(int(self.protect_set), len(X)), replace=False)]
        r = self._route(X)
        outs = np.zeros((len(X), self.nets[0].dims_out[-1]))
        for e in np.unique(r):
            m = r == e
            with torch.no_grad():
                o, ins = self.nets[e].forward(X[m], return_inputs=True)
            self.prots[e].add(ins)
            outs[m] = o.numpy()
            self.opts[e].reset()
        self.audit.append((X[:20].copy(), None, outs[:20].copy()))
        self.log.append({"rank_sum_last_layer": int(sum(p.rank()[-1] for p in self.prots)),
                         "nullity_min_last_layer": int(min(p.nullity()[-1] for p in self.prots))})
        self.buf = []

    def predict(self, x, task_id=None):
        x = np.asarray(x, np.float64)
        r = self._route(x)
        out = np.zeros((len(x), self.nets[0].dims_out[-1]))
        with torch.no_grad():
            for e in np.unique(r):
                m = r == e
                out[m] = self.nets[e].forward(x[m]).numpy()
        return out

    def audit_report(self) -> dict:
        mx = 0.0
        for P, _, ref in self.audit:
            now = self.predict(P)
            mx = max(mx, float(np.abs(now - ref).max() / max(np.abs(ref).max(), 1e-12)))
        return {"audit_max_rel": mx, "audit_n": sum(len(a[0]) for a in self.audit)}

    def state_dict(self):
        return {"W": [n.state() for n in self.nets], "planes": self.planes}

    def load_state_dict(self, sd):
        for n, w in zip(self.nets, sd["W"]):
            n.load(w)

    def resources(self):
        n = sum(net.n_params() for net in self.nets)
        return {"n_params_total": n, "n_params_active": n // self.E, "persistent_bytes": n * 8 +
                sum(p.nbytes() for p in self.prots), "stored_samples": 0, "train_flops": self.train_flops}
