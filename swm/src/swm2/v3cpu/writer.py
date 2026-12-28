"""The trained writer of V45 (``investigation.investigator``) as a persistent learner for ``v3/fork.py``.

``start`` lets the writer read eight raw rows once: coordinates, K children, beliefs, learning rule, slots of the core. From then on everything lives in the state. How the state takes in later rows
is what the variants differ in:

beliefs   "fixed": as written, before any prediction failed (this is V45); "exact": log w + tau * sum of log p of the revealed labels, repeated rows count once
weights   "carry": the generated rule goes on over all rows seen, moments kept; "reset": the same with fresh moments; "none"
revise    None: the learner of V45 cannot change its hypotheses; "rewrite": where structure may change, the writer reads all rows seen again and its most believed child replaces the least believed one
coords    "frozen": of the first eight rows; "refit": of all rows seen, weights and moments moved along; "given": the rows come in finished coordinates

The children of this learner always have one hidden layer of 48 units. No variant changes their topology, and none is reported as doing so."""
import numpy as np
import torch

from ..investigation import child as CH
from ..investigation import episodes as E
from ..investigation import investigator as I
from . import coords as CO
from . import state as ST


def logsumexp(a, axis):
    m = a.max(axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)


def mix(lp, logw):
    """log probabilities [K, n, C] and beliefs [K] -> mixture [n, C]"""
    return logsumexp(lp + logw[:, None, None], 0)


class Writer:
    def __init__(self, model, k, d, work, beliefs="fixed", weights="carry", revise=None, coords="frozen", steps=8, tau=1.0, budget=10 ** 7):
        self.m, self.k, self.d, self.work = model, int(k), int(d), work
        self.beliefs, self.weights, self.revise, self.coords, self.steps, self.tau, self.budget = beliefs, weights, revise, coords, int(steps), float(tau), int(budget)
        self.K, self.n_t = model.K, model.n_tensors

    def see(self, s, X):
        """Raw rows in the coordinates of the state"""
        return CO.apply(X, s["mu"], s["sd"], E.D, np.inf if self.coords == "given" else CO.CLIP)

    # ---- the writer and its children, on one problem
    def _ep(self, X, y):
        return {"X": torch.as_tensor(X)[None], "y": torch.as_tensor(y)[None], "d": torch.tensor([self.d]), "k": torch.tensor([self.k])}

    def write(self, X, y):
        with torch.no_grad():
            z, _ = self.m.think(self._ep(X, y))
            P, w, r = self.m.decode(z)
        return [p.numpy() for p in P], w[0].double().numpy(), r[0].numpy(), z[0].numpy()

    def study(self, P, m, v, t, r, X, y, steps):
        """``steps`` further updates by the generated rule; the schedule is laid out up to their end"""
        t_ = lambda L: [torch.as_tensor(a) for a in L]
        ep, K = self._ep(X, y), self.K
        P, _, (m, v) = CH.unroll(t_(P), I.rep(torch.as_tensor(r)[None], K), I.rep(ep["X"], K), I.rep(ep["y"], K), steps, I.rep(I.classes(ep), K), None, exact=False, trace=True, state=(t_(m), t_(v)), start=t,
                                 T=t + steps)
        f = lambda L: [a.detach().numpy() for a in L]
        return f(P), f(m), f(v)

    def forecast(self, P, X):
        ep = self._ep(X, np.zeros(len(X), np.int64))
        with torch.no_grad():
            return I.logp([torch.as_tensor(p) for p in P], ep["X"], ep, self.K)[0].double().numpy()

    # ---- state
    def _pack(self, s):
        d = {k: s[k] for k in ("mu", "sd", "raw", "y", "first", "logw", "rule", "slots", "t", "left", "rng", "changes", "library", "layers")}
        for i in range(self.n_t):
            d |= {f"P{i}": s["P"][i], f"m{i}": s["m"][i], f"v{i}": s["v"][i]}
        return ST.pack(d)

    def _open(self, b):
        s = ST.unpack(b)
        for q in "Pmv":
            s[q] = [s.pop(f"{q}{i}") for i in range(self.n_t)]
        return s

    @staticmethod
    def _rows(xy):
        return np.stack([np.asarray(x, float) for x, _ in xy]), np.array([int(y) for _, y in xy], np.int64)

    # ---- the four calls of v3/fork.py
    def start(self, xy, seed):
        X, y = self._rows(xy)
        mu, sd = CO.given(self.d) if self.coords == "given" else CO.fit(X)
        Z = self.see(dict(mu=mu, sd=sd), X)
        P, w, r, slots = self.write(Z, y)
        zero = [np.zeros_like(p) for p in P]
        cost = self.work.of("write", len(y)) + self.work.of("study", len(y), self.steps)
        P, m, v = self.study(P, zero, zero, 0, r, Z, y, self.steps)
        s = dict(mu=mu, sd=sd, raw=X, y=y, first=self._first(X, y, 0), logw=w, rule=r, slots=slots, t=np.int64(self.steps), left=np.int64(self.budget - cost), rng=np.array([seed, 0], np.int64), changes=np.int64(0),
                 library=np.zeros((0, 1), np.float32), layers=np.array([p.shape[1:] for p in P], np.int64), P=P, m=m, v=v)
        return self._pack(s), cost

    @staticmethod
    def _first(X, y, old):
        """Which rows are met for the first time (a repeated row is not a new observation)"""
        seen, out = set(), []
        for x, c in zip(X, y):
            q = np.nan_to_num(np.append(x, c), nan=-9.87e30).tobytes()
            out.append(q not in seen)
            seen.add(q)
        return np.array(out)

    def predict(self, b, xs):
        """-> per child log probabilities before the labels are shown, with the beliefs held at this moment"""
        s = self._open(b)
        lp = self.forecast(s["P"], self.see(s, np.stack([np.asarray(x, float) for x in xs])))
        return ST.pack({"lp": lp[:, :, :self.k], "logw": s["logw"]}), self.work.of("predict", len(xs))

    def believe(self, s, f, y, new):
        own = np.take_along_axis(f["lp"], y[None, :, None], 2)[..., 0]                         # [K, n] log probability each child gave to what happened
        w = s["logw"] + self.tau * (own * new[None]).sum(1)
        return w - logsumexp(w, 0)

    def update(self, b, forecast, xy, allow_structure):
        s, f = self._open(b), ST.unpack(forecast)
        X, y = self._rows(xy)
        n0 = len(s["y"])
        s["raw"], s["y"] = np.concatenate([s["raw"], X]), np.concatenate([s["y"], y])
        s["first"] = self._first(s["raw"], s["y"], n0)
        cost = 1
        if self.beliefs == "exact":
            s["logw"] = self.believe(s, f, y, s["first"][n0:])
            cost += self.work.of("believe", len(y))
        if self.coords == "refit":
            new = CO.fit(s["raw"][s["first"]])
            s["P"], s["m"], s["v"] = CO.carry(s["P"], s["m"], s["v"], (s["mu"], s["sd"]), new)
            s["mu"], s["sd"] = new
        Z = self.see(s, s["raw"])
        if self.revise == "rewrite" and allow_structure:
            u = s["first"]
            P, w, r, slots = self.write(Z[u], s["y"][u])
            zero = [np.zeros_like(p) for p in P]
            P, m, v = self.study(P, zero, zero, 0, r, Z[u], s["y"][u], int(s["t"]))            # as many updates as the others have had
            i, j = int(s["logw"].argmin()), int(w.argmax())
            for q, a in (("P", P), ("m", m), ("v", v)):
                for h in range(self.n_t):
                    s[q][h][i] = a[h][j]
            s["logw"][i] = np.delete(s["logw"], i).mean()                                      # no forecast of the newcomer has been tested yet
            s["logw"] = s["logw"] - logsumexp(s["logw"], 0)
            s["slots"], s["changes"] = slots, s["changes"] + 1
            cost += self.work.of("write", int(u.sum())) + self.work.of("study", int(u.sum()), int(s["t"]))
        if self.weights != "none":
            cost += self._learn(s, Z, self.steps)
        s["left"] = np.int64(s["left"] - cost)
        s["rng"][1] += 1
        return self._pack(s), cost

    def _learn(self, s, Z, steps):
        if self.weights == "reset":
            zero, t = [np.zeros_like(p) for p in s["P"]], 0
            s["P"], s["m"], s["v"] = self.study(s["P"], zero, zero, t, s["rule"], Z, s["y"], steps)
        else:
            s["P"], s["m"], s["v"] = self.study(s["P"], s["m"], s["v"], int(s["t"]), s["rule"], Z, s["y"], steps)
        s["t"] = np.int64(s["t"] + steps)
        return self.work.of("study", len(s["y"]), steps)

    def compute(self, b, steps):
        """More updates on what is already known: no row, no forecast, no change of belief"""
        s = self._open(b)
        cost = self._learn(s, self.see(s, s["raw"]), steps)
        s["left"] = np.int64(s["left"] - cost)
        return self._pack(s), cost
