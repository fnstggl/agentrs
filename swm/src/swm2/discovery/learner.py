"""The learner L: discover a world. Reads only a ``Lab``. Its program (genome) is typed data; trained weights live beside it.

Loop: predict every hypothesis -> choose a probe -> observe -> score the predictions made before -> revise -> drop, split or invent.
"""
from __future__ import annotations

import copy

import numpy as np

from . import dsl
from .core import Ledger
from .model import Space, available
from .updaters import LAM0, Rule, scalar_eval

# ---- the seed program (engineered) ---------------------------------------------------------------------------------------------------
_T = [("y", "one"), ("y", "recv"), (["mul", "ay", "y"], "one"), ("u", "one"), ("u", "recv"), ("ub", "one"), ("gm", "one"), ("c0", "recv"), ("c1", "one"),
      (["mul", ["rbf", "s1", 0.3, 0.3], "q1"], "one"), (["mul", ["rbf", "s1", 0.9, 0.35], "q1"], "one"), (["mul", ["rbf", "s1", 1.6, 0.45], "q1"], "one"),
      (["mul", ["rbf", "s1", 2.6, 0.6], "q1"], "one"), (["mul", ["inv", "s1", 0.6], "q1"], "src"), (["mul", ["inv", ["sq", "s1"], 0.4], "q1"], "pair"),
      ("q1", "pair"), ("q2", "one"), (["ema", "u", 4.0], "one"), (["ema", "y", 6.0], "one")]


def feature(term, share, origin="E", fid=None):
    return {"id": fid or dsl.key(term) + "/" + share, "term": term, "share": share, "origin": origin}


def seed_genome() -> dict:
    f = [feature(t, s) for t, s in _T]
    ids = [x["id"] for x in f]
    mem = [x["id"] for x in f if dsl.ops(x["term"]) & dsl.STATEFUL]
    ent = [x["id"] for x in f if x["share"] in ("pair", "src")]
    return {
        "features": f,
        "hyps": [{"id": "visible+uniform", "without": mem + ent}, {"id": "visible+individual", "without": mem}, {"id": "memory+uniform", "without": ent},
                 {"id": "memory+individual", "without": []}],
        "update": {"kind": "net", "lam": float(LAM0), "prog": None, "forget": 0.0, "split": False},
        "belief": {"temp": 6.0, "decay": 0.8},
        "select": {"kind": "net", "prog": None, "n": 14},
        "invent": {"on": True, "thr": 0.3, "n": 40, "after": 3, "accept": 0.06, "max": 2},
        "credit": {"late": 0.0, "loss": "log", "horizon": 2},
        "memory": {"library": True, "retrieve": 0},
        "grammar": dict(dsl.GRAMMAR0),
    }


def validate_genome(L: dict) -> None:
    for f in L["features"]:
        if not dsl.valid(f["term"]) or f["share"] not in dsl.SHARES[dsl.typ(f["term"])]:
            raise dsl.TypeErr(f["id"])
    if not 1 <= len(L["features"]) <= 45 or not 1 <= len(L["hyps"]) <= 7:
        raise dsl.TypeErr("program size")
    if not 1 <= L["select"]["n"] <= 32 or not 0 <= L["invent"]["n"] <= 120:
        raise dsl.TypeErr("search size")


N_SUM = 15                                                                     # inputs of the value network; row 15 of the summaries is the fixed score it starts from
SUMMARY = ["hyp_disagree", "param_disagree", "late_share", "memory_disagree", "response", "leverage", "lev_memory", "lev_entity", "novelty", "free_time",
           "reversal", "price", "budget_left", "unexplained", "surprise"]


class Agent:
    """Temporary state inside one world."""

    def __init__(self, L: dict, weights: dict, lab, rng, library=(), ledger: Ledger | None = None, select=None, update=None, trace=False, memory=None):
        self.L, self.lab, self.rng, self.led = L, lab, rng, ledger or Ledger()
        self.weights = weights
        for w in weights.get("nets", []):                                      # trained relational functions travel with the weights
            dsl.register_net(w)
        self.spec = lab.spec
        self.av = available(self.spec)
        self.select = select or L["select"]["kind"]
        self.update_kind = update or L["update"]["kind"]
        self.feats = copy.deepcopy(L["features"])
        have = {f["id"] for f in self.feats}
        self.lib_ids = []
        if L["memory"]["library"]:
            for f in library:                                                  # persistent abstractions enter as ordinary terms of the richest hypotheses
                if f["id"] not in have:
                    self.feats.append(copy.deepcopy(f))
                    self.lib_ids.append(f["id"])
        self.hyps = copy.deepcopy(L["hyps"])
        if self.lib_ids:
            for h in self.hyps[:-1]:
                h["without"] = h["without"] + self.lib_ids
        self.trials, self.grams, self.actions = [], [], []
        self.trace = [] if trace else None
        self.invented = []
        self.score = {h["id"]: 0.0 for h in self.hyps}
        self.memory = memory
        self._build()
        self.last_preq = 1.0

    # ---- model bookkeeping ----
    def _build(self):
        self.space = Space(self.feats, self.spec)
        self.rules = {h["id"]: self._rule(h) for h in self.hyps}

    def _rule(self, h):
        u = self.L["update"]
        m = np.array([f["id"] not in set(h["without"]) and on for f, on in zip(self.feats, self.space.on)])
        kind = self.update_kind
        r = Rule(kind if kind in ("net", "plastic", "eb") else "ridge", self.feats, self.space.group, m,
                 self.weights.get("U2" if kind == "plastic" else "U"), u["prog"], u["lam"], u["forget"])
        r.start = h.get("start", 0)
        return r

    def beliefs(self):
        s = np.array([self.score[h["id"]] for h in self.hyps])
        p = np.exp(s - s.max())
        return p / p.sum()

    def coef(self):
        """[P, m] coefficients of all hypotheses and their weights."""
        p = self.beliefs()
        W = np.stack([self.rules[h["id"]].full(self.space.P) for h in self.hyps], 1)
        keep = p > 0.02
        return W[:, keep], p[keep] / p[keep].sum()

    def freeze(self) -> dict:
        W, p = self.coef()
        return {"feats": list(self.feats), "W": W, "p": p, "space": self.space}

    # ---- probe choice ----
    def summaries(self, acts):
        """Dimensionless description of each candidate probe, computed from the learner's own models only."""
        from .worlds import canon
        sp, T = self.spec, self.spec["T"]
        nC = len(acts)
        c = canon(sp, acts, T)
        if self.lab.start is not None:
            c["y0"][0] = self.lab.start()[:, None]
        ids = [h["id"] for h in self.hyps]
        p = self.beliefs()
        order = np.argsort(-p)[:4]
        W = [self.rules[ids[i]].full(self.space.P) for i in order]
        q = p[order] / p[order].sum()
        top = self.rules[ids[order[0]]]
        S = top.covariance() if self.trials else None
        nm = len(W)
        if S is not None:
            yy = np.mean([g["yy"] / g["n"] for g in self.grams])
            C = np.linalg.cholesky(S * max(top.resid, 1e-4) * yy + 1e-12 * np.eye(len(S)))
            for _ in range(2):
                w = W[0].copy()
                w[top.sel] += C @ self.rng.normal(0, 1, len(S))
                W.append(w)
        m = len(W)
        X, Y = self.space.rollout(np.tile(np.stack(W, 1), (1, nC)), c, T)
        self.led.add("model_rollouts", nC * m)
        Y = Y.reshape(Y.shape[:-1] + (nC, m))
        n = sp["score_nodes"]
        Yn = Y[:, :, n]
        sy = max(self._yscale(), 1e-6)
        mu = (Yn[..., :nm] * q).sum(-1)
        dh = np.sqrt((((Yn[..., :nm] - mu[..., None]) ** 2 * q).sum(-1)).mean((1, 2))) / sy          # [T+1, nC]
        dp = np.sqrt(((Yn[..., nm:] - Yn[..., :1]) ** 2).mean((1, 2, -1))) / sy if m > nm else np.zeros((T + 1, nC))
        st = np.array([bool({f["id"] for f in self.feats if dsl.ops(f["term"]) & dsl.STATEFUL} - set(self.hyps[i]["without"])) for i in order])
        if st.any() and (~st).any():
            a, b = int(np.flatnonzero(st)[0]), int(np.flatnonzero(~st)[0])
            dm = np.sqrt(((Yn[..., a] - Yn[..., b]) ** 2).mean((0, 1, 2))) / sy
        else:
            dm = np.zeros(nC)
        resp = np.sqrt(((mu - mu[:1]) ** 2).mean((0, 1, 2))) / sy
        lev = np.zeros((3, nC))
        if S is not None:
            tr = dict(c, y=mu_full(Y, nm, q), x=None if X is None else mu_full(X.reshape(X.shape[:-1] + (nC, m)), nm, q))
            D, _, _ = self.space.design(tr)
            D = D[top.sel].reshape(len(top.sel), -1, nC)
            Z = np.einsum("pq,qrc->prc", S, D, optimize=True)
            pr = D * Z
            lev[0] = pr.sum(0).mean(0)
            fs = np.array([bool(dsl.ops(f["term"]) & dsl.STATEFUL) for f in self.feats])[top.group]
            fe = np.array([f["share"] != "one" for f in self.feats])[top.group]
            lev[1], lev[2] = np.abs(pr[fs].sum(0)).mean(0), np.abs(pr[fe].sum(0)).mean(0)
        L = T // 3
        u = c["u"]
        drive = np.abs(u).sum((1, 2, 3))                                       # [T, nC]
        nov = np.ones(nC)
        if self.trials:
            past = np.stack([t["u"][..., 0].ravel() for t in self.trials])
            cur = u.reshape(-1, nC).T
            nov = np.sqrt(((cur[:, None] - past[None]) ** 2).mean(-1)).min(1) * 3
        last_on = np.array([np.flatnonzero(drive[:, i] > 1e-9).max() + 1 if (drive[:, i] > 1e-9).any() else 0 for i in range(nC)])
        h = T // 2
        a, b = u[:h].sum(0).reshape(-1, nC), u[h:].sum(0).reshape(-1, nC)
        rev = -(a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-9)
        tot = dh + dp
        price = np.array([a_["price"] for a_ in acts])
        f = lambda z: np.log(z + 0.01) / 3 + 1
        O = np.stack([f(dh.mean(0)), f(dp.mean(0)), tot[-L:].sum(0) / (tot.sum(0) + 1e-9), f(dm), f(resp), f(lev[0]), f(lev[1]), f(lev[2]), np.minimum(nov, 3),
                      1 - last_on / T, rev, price, np.full(nC, 1 - self.lab.spent() / sp["budget"]), np.full(nC, np.sqrt(min(top.resid, 2.0))),
                      np.full(nC, np.sqrt(min(self.last_preq, 4.0)))])
        self._raw = {"dis": dh.mean(0) + dp.mean(0), "lev": np.log1p(lev[0]) if S is not None else np.zeros(nC), "price": price, "resp": resp,
                     "pred": Y, "order": [ids[i] for i in order]}
        return np.concatenate([np.clip(O, -3, 4), np.log(self._raw["dis"] / price + 1e-3)[None] / 3])

    def _yscale(self):
        if not self.trials:
            return 1.0
        return float(np.sqrt(np.mean([((t["y"] - t["y"][:1]) ** 2).mean() for t in self.trials])))

    def choose(self):
        k = self.select
        left = self.spec["budget"] - self.lab.spent()
        if k == "fixed":
            a = designed(self.spec, len(self.trials), self.rng)
            return a if a["price"] <= left else None
        acts = [a for a in self.lab.sample(self.rng, self.L["select"]["n"] if k != "random" else 1) if a["price"] <= left]
        if not acts:
            acts = [a for a in self.lab.sample(self.rng, 12) if a["price"] <= left][:1]
            if not acts:
                return None
        if k == "random" or len(acts) == 1 or (not self.trials and k != "prog"):
            return acts[0]
        with self.led.time("select"):
            O = self.summaries(acts)
            r = self._raw
            if k == "disagree":
                s = r["dis"] / r["price"]
            elif k == "eig":
                s = r["lev"] / r["price"]
            elif k == "prog":
                s = scalar_eval(self.L["select"]["prog"], O)
            else:
                s = value_net(self.weights["S"], O)
                if self.L["select"]["prog"] is not None:
                    s = s + 0.3 * np.clip(scalar_eval(self.L["select"]["prog"], O), -3, 3)
        i = int(np.argmax(s))
        if self.trace is not None:
            self._cand = {"scores": np.round(s, 3).tolist(), "chosen": i, "summary": dict(zip(SUMMARY + ["fixed_score"], np.round(O[:, i], 3).tolist()))}
        return acts[i]

    # ---- learning ----
    def step(self, action=None) -> bool:
        a = action if action is not None else self.choose()
        if a is None:
            return False
        with self.led.time("experiment"):
            tr = self.lab.run(a)
        self.absorb(a, tr)
        return True

    def absorb(self, a, tr):
        with self.led.time("update"):
            g = self.space.gram(tr)
            before = self.beliefs()
            es = {}
            b = self.L["belief"]
            for h in self.hyps:
                es[h["id"]] = e = self.rules[h["id"]].predict_error(g)
                self.score[h["id"]] = b["decay"] * self.score[h["id"]] - b["temp"] * 0.5 * np.log(e + 0.003)
            self.last_preq = min(es.values()) if self.trials else 1.0
            self.trials.append(tr)
            self.grams.append(g)
            self.actions.append(a)
            if len(self.trials) == 1 and self.L["memory"]["retrieve"] and self.memory:
                self._retrieve(g)
            for h in self.hyps:
                self.rules[h["id"]].update(g)
            ev = {}
            if self.L["update"]["split"]:
                ev = self._maybe_split(es)
        inv = self._maybe_invent()
        if self.trace is not None:
            self.trace.append({"action": {k: v for k, v in a.items()}, "spent": tr["spent"], "unexplained_before": {k: round(v, 4) for k, v in es.items()},
                               "belief_before": dict(zip([h["id"] for h in self.hyps][:len(before)], np.round(before, 3).tolist())),
                               "belief_after": dict(zip([h["id"] for h in self.hyps], np.round(self.beliefs(), 3).tolist())),
                               "candidates": getattr(self, "_cand", None), "invented": inv, "split": ev})
            self._cand = None

    def remember(self) -> dict:
        """Compressed predictive state of this world: the coefficients of the shared terms of the best hypothesis."""
        h = self.hyps[int(np.argmax(self.beliefs()))]
        w = self.rules[h["id"]].full(self.space.P)
        d = {}
        for g, f in enumerate(self.feats):
            if f["share"] == "one" and self.space.on[g]:
                d[f["id"]] = [float(w[p]) for p, _ in self.space.cols[g]]
        return {"kind": self.spec["kind"], "M": self.spec["M"], "w": d}

    def _retrieve(self, g):
        """Selective retrieval: the remembered state that predicts the first run best becomes the centre of shrinkage, if it predicts at all."""
        best, be = None, 0.9
        for rec in self.memory:
            if rec["kind"] != self.spec["kind"] or rec["M"] != self.spec["M"]:
                continue
            w = np.zeros(self.space.P)
            for i, f in enumerate(self.feats):
                if f["id"] in rec["w"] and self.space.on[i]:
                    for (p, _), v in zip(self.space.cols[i], rec["w"][f["id"]]):
                        w[p] = v
            e = (g["yy"] - 2 * g["b"] @ w + w @ g["G"] @ w) / max(g["yy"], 1e-12)
            if e < be:
                best, be = w, e
        if best is not None:
            for r in self.rules.values():
                r.w0 = best[r.sel]
        self.retrieved = None if best is None else round(float(be), 3)

    def _maybe_split(self, es):
        """Change point: when the best explanation suddenly fails, add a copy of it that trusts only what came since."""
        i = len(self.trials) - 1
        best = min(es, key=es.get)
        r = self.rules[best]
        if i < 2 or len(self.hyps) >= 7 or es[best] < 0.15 or es[best] < 6 * getattr(r, "calm", 1.0):
            r.calm = min(getattr(r, "calm", 1.0), max(np.median(r.preq[-3:]), 0.01))
            return {}
        h = copy.deepcopy(next(h for h in self.hyps if h["id"] == best))
        h.update(id=f"{best}|since{i}", start=i)
        self.hyps.append(h)
        self.rules[h["id"]] = self._rule(h)
        self.rules[h["id"]].update(self.grams[-1])
        self.score[h["id"]] = self.score[best]
        return {"new": h["id"], "error": round(es[best], 3)}

    def _maybe_invent(self):
        """All explanations fail: search for a new term (often a new hidden state) in what the best one leaves unexplained."""
        v = self.L["invent"]
        k = len(self.trials)
        if not v["on"] or k < v["after"] or len(self.invented) >= v["max"] or len(self.hyps) >= 7:
            return None
        p = self.beliefs()
        best = self.hyps[int(np.argmax(p))]
        r = self.rules[best["id"]]
        if np.mean(r.preq[-2:]) < v["thr"] or r.ev is None or "G" not in r.ev:
            return None
        with self.led.time("invent"):
            c = self.search_terms(best, v["n"])
            self.led.add("invention_searches")
            if c is None or c["gain"] < v["accept"]:
                return None
            f = feature(c["term"], "one", "L")
            if f["id"] in {x["id"] for x in self.feats}:
                return None
            self.add_feature(f, best, k)
        self.invented.append({"id": f["id"], "term": f["term"], "share": "one", "gain": round(c["gain"], 4), "trial": k, "from": best["id"]})
        return self.invented[-1]

    def add_feature(self, f, parent, k):
        for h in self.hyps:
            h["without"] = h["without"] + [f["id"]]
        self.feats.append(f)
        h = copy.deepcopy(parent)
        h["without"] = [i for i in h["without"] if i != f["id"]]
        h["id"] = f"{parent['id']}+new{len(self.invented) + 1}"
        self.hyps.append(h)
        self.space = Space(self.feats, self.spec)
        self.grams = [self.space.gram(t) for t in self.trials]
        old = self.rules
        self.rules = {}
        for q in self.hyps:                                                    # beliefs are replayed on the same evidence in the enlarged space
            r = self._rule(q)
            s = 0.0
            for i, g in enumerate(self.grams):
                if i >= q.get("start", 0):
                    s = self.L["belief"]["decay"] * s - self.L["belief"]["temp"] * 0.5 * np.log(r.predict_error(g) + 0.003)
                    r.update(g)
            self.rules[q["id"]] = r
            if q["id"] not in self.score:
                self.score[q["id"]] = s
        del old

    def rows(self, space=None):
        """Raw rows of all runs so far, for searches."""
        sp = space or self.space
        T = {k: (None if self.trials[0][k] is None else np.concatenate([t[k] for t in self.trials], -1)) for k in ("y", "x", "u", "clamp_on", "clamp", "adj", "pres")}
        X, r, w = sp.design(T)
        K = len(self.trials)
        return X.reshape(sp.P, -1, K), r.reshape(-1, K), w.reshape(-1, K)

    def search_terms(self, best, n, macros=()):
        """Random terms, each tested by how much of the newest run's residual it explains after being fitted on the earlier runs."""
        g = self.L["grammar"]
        cand, seen = [], {f["id"] for f in self.feats}
        for _ in range(n):
            e, _ = dsl.propose_term(self.rng, g, self.av, macros)
            if dsl.key(e) not in seen:
                seen.add(dsl.key(e))
                cand.append(e)
        if not cand:
            return None
        F, r, w = self.rows()
        r0 = self.rules[best["id"]]
        F = F[r0.sel]
        sp = Space([{"term": e, "share": "one"} for e in cand], self.spec)
        Z, _, _ = self.rows(sp)
        self.led.add("terms_tested", len(cand))
        return residual_test(F, r, w, Z, sp, cand, np.exp(r0.loglam)[r0.group])


def mu_full(Y, nm, q):
    return (Y[..., :nm] * q).sum(-1)


def residual_test(F, r, w, Z, sp, cand, lam):
    """Partial regression with the newest experiment held out. Returns the best candidate and its held-out gain."""
    sw = np.sqrt(w)
    F, Z, r = F * sw, Z * sw, r * sw
    tr = slice(0, -1)
    f = lambda A: A[..., tr].reshape(A.shape[0], -1)
    d = np.sqrt((F ** 2).mean((1, 2))) + 1e-9
    F = F / d[:, None, None]
    Ft, Zt, rt = f(F), f(Z), r[..., tr].ravel()
    A = np.linalg.inv(Ft @ Ft.T + np.diag(lam))
    wt = A @ (Ft @ rt)
    B = A @ (Ft @ Zt.T)
    Zp, rp = Zt - B.T @ Ft, rt - wt @ Ft
    nz = (Zp ** 2).sum(1)
    c = Zp @ rp / (nz + 0.02 * (Zt ** 2).sum(1) + 1e-9)
    Fv, Zv, rv = F[..., -1], Z[..., -1], r[..., -1]
    rv = rv - wt @ Fv
    Zv = Zv - B.T @ Fv
    base = (rv ** 2).sum() + 1e-12
    gain = 1 - ((rv[None] - c[:, None] * Zv) ** 2).sum(1) / base
    gin = 1 - ((rp[None] - c[:, None] * Zp) ** 2).sum(1) / ((rp ** 2).sum() + 1e-12)
    s = np.minimum(gain, 2 * gin)
    s = np.where(np.isfinite(s), s, -1)
    grp = sp.group                                                             # columns -> candidates (terms with several control channels have several)
    j = int(np.argmax(s))
    return {"term": cand[int(grp[j])], "gain": float(s[j]), "insample": float(gin[j]), "all": s, "group": grp}


def value_net(th, O):
    """Fixed score (log disagreement per price) plus a trained correction; the output layer starts at zero, so untrained = the fixed rule."""
    h = np.tanh(th["A1"].T @ O[:N_SUM] + th["a1"][:, None])
    h = np.tanh(th["A2"].T @ h + th["a2"][:, None])
    return (th["A3"].T @ h + th["a3"][:, None])[0] + th["base"] * O[N_SUM]


def init_value(seed: int) -> dict:
    r = np.random.default_rng([seed, 77])
    k = 24
    return {"A1": r.normal(0, 1 / np.sqrt(N_SUM), (N_SUM, k)), "a1": np.zeros(k), "A2": r.normal(0, 1 / np.sqrt(k), (k, k)), "a2": np.zeros(k),
            "A3": np.zeros((k, 1)), "a3": np.zeros(1), "base": np.array(1.0)}


def designed(spec, k, rng):
    """The strong fixed experimental design: one entity (or setting) after another, full push, release, then the reversal."""
    from .worlds import action_price, sample_action
    a = sample_action(spec, rng, spec["T"], "generic")
    T, N = spec["T"], spec["N"]
    if spec["engine_face"] == "C":
        u = np.zeros((2, 5))
        j = [0, 0, 1, 3, 2, 0][k % 6]
        s = [1, -1, 1, 1, 1, 1][k % 6] * (1.0 if k < 6 else 0.5)
        u[0, j] = s if j != 2 else abs(s)
        u[1, j] = -u[0, j] if j != 2 and k % 6 == 5 else 0
        h = T // 2
        a = {"segs": [[0, h] + u[0].tolist(), [h, T] + u[1].tolist()], "stream": a["stream"]}
    else:
        i = k % N
        um = spec["umax"] * 0.9
        a.update(segs=[], remove=[], block=[], clamp=[])
        an = k * 2.4
        d = np.array([np.cos(an), np.sin(an)]) if spec["C"] == 2 else np.array([1.0])
        h = T // 3
        a["segs"].append([i, 0, h] + (um * d).tolist())
        if k % 2:
            a["segs"].append([i, h + 3, min(T, 2 * h + 3)] + (-um * d).tolist())
        if spec["C"] == 1:
            a["segs"][0][2] = h + 2
    a["price"] = action_price(spec, a, T)
    return a
