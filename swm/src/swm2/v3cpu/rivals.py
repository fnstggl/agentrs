"""What conventional learning can carry from one problem of an origin to the next: the mixture of all conventional learners (chosen on practice problems, V45) on

  alone       the 32 rows of the problem, nothing remembered
  inputs      only those inputs whose forest importance, averaged over all earlier problems, is at least that of an average input (two at least)
  directions  the directions of sliced inverse regression averaged over all earlier problems, those with at least average weight (two at least)
  programs    four quantities computed from the inputs, chosen by forest importance averaged over all earlier problems: among all programs of one operation, then among all that add an operation to the ten best of
              them; the same operations and the same frame of the origin as the learner's own library
  all         the average of the four forecasts"""
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from ..investigation import classic as CL
from ..investigation import episodes as E
from . import origins as OR
from . import programs as PG
from .panel import chosen


def importance(X, y):
    """Up to 20 columns the forest of the mixtures; for hundreds of quantities extremely random trees, which place the true ones as well in half the time"""
    f = (RandomForestClassifier(200, min_samples_leaf=1, max_features=0.6, random_state=0, n_jobs=1) if X.shape[1] <= 20 else ExtraTreesClassifier(200, max_features=0.3, random_state=0, n_jobs=1)).fit(X, y)
    return f.feature_importances_


def top(w, live, least=2):
    """Places of the entries at or above the average of the living ones"""
    w = np.where(live, w, -1.0)
    many = max(least, int((w >= w[live].mean()).sum()))
    return np.argsort(-w, kind="stable")[:min(many, int(live.sum()))]


def forecast(X, y, k, Xq, members):
    pad = lambda z: np.concatenate([z, np.zeros((len(z), E.D - z.shape[1]), z.dtype)], 1)
    ep = {"X": torch.as_tensor(pad(X))[None], "y": torch.as_tensor(y)[None], "d": torch.tensor([X.shape[1]]), "k": torch.tensor([int(k)])}
    p = sum(w * CL._member(m, a, ep)(0, pad(Xq)) for m, a, w in members)
    p = np.clip(p, 1e-4, 1)
    return p / p.sum(1, keepdims=True)


class Engineer:
    """Quantities chosen by pooled forest importance"""

    def __init__(self, beam=10, most=4):
        self.raw, self.beam, self.most, self.sum = [], beam, most, {}

    def see(self, X, y, live):
        self.raw.append((X, y))
        self.inputs = [int(i) for i in np.flatnonzero(live)]

    def choose(self):
        Z = np.concatenate([x for x, _ in self.raw])
        s = Z.std(0)
        self.frame = Z.mean(0), np.where(s > 1e-9, s, 1.0)
        V = [(PG.Library.view(self, x), y) for x, y in self.raw]

        def pooled(P):
            w = np.zeros(len(P))
            for x, y in V:
                w += importance(np.stack([PG.standard(PG.run(p, x)) for p in P], 1), y)
            return w / len(V)
        P = self.inputs + [PG.tidy(p) for p in PG.one_step(self.inputs)]
        w = pooled(P)
        best = [P[i] for i in np.argsort(-w, kind="stable")[:2 * self.beam]]
        Q = best + sorted({PG.tidy(q) for p in best if PG.size(p) == 1 for i in self.inputs for o in PG.BINARY for q in ((o, p, i), (o, i, p))} - set(best), key=repr)
        w = pooled(Q)
        return [Q[i] for i in np.argsort(-w, kind="stable")[:self.most]]

    def quantities(self, X, kept):
        return np.stack([PG.standard(PG.run(p, PG.Library.view(self, X))) for p in kept], 1).astype(np.float32)


def life(probs, b, origin, at, n=32):
    """Life ``b``: losses of the five rivals in the problems ``at``. -> {rival: {t: loss}}"""
    members, out = chosen(origin, n)[0], {a: {} for a in ("alone", "inputs", "directions", "programs", "all")}
    imp, G, maker = 0.0, None, Engineer()
    for t, ep in enumerate(probs):
        sd = ep["sd"][b].numpy()
        live = sd > 0
        X, y, Xq, yq, k = ep["X"][b].numpy()[:, live], ep["y"][b].numpy(), ep["Xq"][b].numpy()[:, live], ep["yq"][b].numpy(), int(ep["k"][b])
        if t in at:
            P = {"alone": forecast(X, y, k, Xq, members)}
            if t:
                i = top(imp[live], np.ones(live.sum(), bool))
                P["inputs"] = forecast(X[:, i], y, k, Xq[:, i], members)
                l, V = np.linalg.eigh((G.numpy() * sd[:, None] * sd[None])[np.ix_(live, live)].astype(float))
                j = top(l, np.ones(len(l), bool))
                V = V[:, j].astype(np.float32)
                P["directions"] = forecast(X @ V, y, k, Xq @ V, members)
                kept = maker.choose()
                Z = maker.quantities(np.concatenate([ep["raw"][b], ep["rawq"][b]]), kept)
                P["programs"] = forecast(Z[:n], y, k, Z[n:], members)
            else:
                P["inputs"] = P["directions"] = P["programs"] = P["alone"]
            P["all"] = (P["alone"] + P["inputs"] + P["directions"] + P["programs"]) / 4
            for a, p in P.items():
                out[a][t] = float(-np.log(p[np.arange(len(yq)), yq]).mean())
        maker.see(ep["raw"][b], y, live)
        w = np.zeros(E.D)
        w[live] = importance(X, y)
        imp = imp + w
        x = OR.inverse_regression({q: ep[q][[b]] for q in ("X", "y", "sd")})[0]
        G = x if G is None else (G * t + x) / (t + 1)
    return out


def on_quantities(probs, written, b, origin, at, n=32):
    """The conventional mixture on the quantities the learner's own library kept (is it the library or the sequential learner that helps?) -> {t: loss}"""
    members, out = chosen(origin, n)[0], {}
    for t in at:
        if t:
            ep, k = probs[t], max(1, len(written[t]["kept"][b]))
            Z, y, yq = written[t]["own"][b].numpy()[:, :k], probs[t]["y"][b].numpy(), ep["yq"][b].numpy()
            p = forecast(Z[:n], y, int(ep["k"][b]), Z[n:], members)
            out[t] = float(-np.log(p[np.arange(len(yq)), yq]).mean())
    return out
