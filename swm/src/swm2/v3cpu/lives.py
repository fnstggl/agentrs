"""Lives in domains: a sequence of problems that share something and never the answer. In a domain the same few inputs matter, the inputs have the same dependences and the functions come from the same
kind, but every problem has a new function, new rows and new names of classes. What helps the next problem is knowledge ABOUT problems of this origin, not remembered answers.

``foreign``: chance that a problem of the life comes from another domain (with the same number of inputs): a memory has to notice that it does not apply."""
import numpy as np
import torch

from ..investigation import episodes as E
from ..investigation import sources as S
from . import coords as CO


def domain(key, fams, d=None, turned=False):
    """``turned``: what is observed are hidden quantities after a rotation of this domain: no single input matters, a few directions do"""
    r = S.rng("v3 domain", *key)
    d = d or int(r.integers(8, E.D + 1))
    m = int(r.integers(2, 5))
    M = (r.normal(0, 1, (d, d)) * (r.random((d, d)) < 0.2) + np.eye(d)) if r.random() < 0.5 else np.eye(d)
    return dict(d=d, active=np.sort(r.permutation(d)[:m]), mix=M, few=r.random(d) < 0.25, fam=str(fams[int(r.integers(len(fams)))]), k=int(r.integers(2, E.C + 1)),
                turn=np.linalg.qr(r.normal(size=(d, d)))[0] if turned else np.eye(d))


def problem(dom, key, n, q):
    r = S.rng("v3 problem", *key)
    N = n + q + E.REF
    for _ in range(200):
        X = r.normal(0, 1, (N, dom["d"])) @ dom["mix"]
        X[:, dom["few"]] = np.round(X[:, dom["few"]] * 1.2)
        X = X / (X[-E.REF:].std(0) + 1e-6)
        s = E._score(dom["fam"], r, X[:, dom["active"]])
        s = (s - s[-E.REF:].mean()) / (s[-E.REF:].std() + 1e-9) + r.choice([0, 0.1, 0.3]) * r.normal(0, 1, N)
        y = r.permutation(dom["k"])[np.searchsorted(np.quantile(s[-E.REF:], np.linspace(0, 1, dom["k"] + 1)[1:-1]), s)]
        if np.bincount(y[:n], minlength=dom["k"]).max() <= 0.86 * n and len(np.unique(y[:8])) >= 2:
            return X[:n + q] @ dom["turn"], y[:n + q]
    raise RuntimeError(dom["fam"])


def life(key, B, T, n=32, q=48, fams=E.TRAIN_FAM, foreign=0.0, turned=False):
    """-> [T problems, each a batch over B domains], tags; ``home`` [B, T] tells the evaluator which problems belong to the domain"""
    doms = [domain((*key, b), fams, turned=turned if isinstance(turned, bool) else b % turned == 0) for b in range(B)]
    home, out = np.ones((B, T), bool), []
    for t in range(T):
        X, y, Xq, yq, k = np.zeros((B, n, E.D), np.float32), np.zeros((B, n), np.int64), np.zeros((B, q, E.D), np.float32), np.zeros((B, q), np.int64), []
        scale = np.zeros((B, E.D), np.float32)
        for b in range(B):
            r, dom = S.rng("v3 foreign", *key, b, t), doms[b]
            if t and r.random() < foreign:
                dom, home[b, t] = domain((*key, b, t, "foreign"), fams, dom["d"], not np.array_equal(dom["turn"], np.eye(dom["d"]))), False
            x, c = problem(dom, (*key, b, t), n, q)
            mu, sd = CO.fit(x[:8])
            z, scale[b, :len(sd)] = CO.apply(x, mu, sd, E.D), sd
            X[b], y[b], Xq[b], yq[b] = z[:n], c[:n], z[n:], c[n:]
            k.append(dom["k"])
        out.append({"X": torch.as_tensor(X), "y": torch.as_tensor(y), "Xq": torch.as_tensor(Xq), "yq": torch.as_tensor(yq), "k": torch.tensor(k), "sd": torch.as_tensor(scale)})
    return out, doms, home
