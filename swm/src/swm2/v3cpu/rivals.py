"""What conventional learning can carry from one problem of an origin to the next: the mixture of all conventional learners (chosen on practice problems, V45) on

  alone       the 32 rows of the problem, nothing remembered
  inputs      only those inputs whose forest importance, averaged over all earlier problems, is at least that of an average input (two at least)
  directions  the directions of sliced inverse regression averaged over all earlier problems, those with at least average weight (two at least)
  all         the average of the three forecasts"""
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from ..investigation import classic as CL
from ..investigation import episodes as E
from . import origins as OR
from .panel import chosen


def importance(X, y):
    f = RandomForestClassifier(200, min_samples_leaf=1, max_features=0.6, random_state=0, n_jobs=1).fit(X, y)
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


def life(probs, b, origin, at, n=32):
    """Life ``b``: losses of the four rivals in the problems ``at``. -> {rival: {t: loss}}"""
    members, out = chosen(origin, n)[0], {a: {} for a in ("alone", "inputs", "directions", "all")}
    imp, G = 0.0, None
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
            else:
                P["inputs"] = P["directions"] = P["alone"]
            P["all"] = (P["alone"] + P["inputs"] + P["directions"]) / 3
            for a, p in P.items():
                out[a][t] = float(-np.log(p[np.arange(len(yq)), yq]).mean())
        w = np.zeros(E.D)
        w[live] = importance(X, y)
        imp = imp + w
        x = OR.inverse_regression({q: ep[q][[b]] for q in ("X", "y", "sd")})[0]
        G = x if G is None else (G * t + x) / (t + 1)
    return out
