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


def life(key, B, T, n=32, q=48, fams=E.TRAIN_FAM, foreign=0.0, turned=False, order=None):
    """-> [T problems, each a batch over B domains], tags; ``home`` [B, T] tells the evaluator which problems belong to the domain. ``order``: number of the origin of every problem, 0 the domain of the tags, others
    further domains of their own with as many inputs"""
    doms = [domain((*key, b), fams, turned=turned if isinstance(turned, bool) else b % turned == 0) for b in range(B)]
    home, out = np.ones((B, T), bool), []
    for t in range(T):
        X, y, Xq, yq, k = np.zeros((B, n, E.D), np.float32), np.zeros((B, n), np.int64), np.zeros((B, q, E.D), np.float32), np.zeros((B, q), np.int64), []
        scale = np.zeros((B, E.D), np.float32)
        for b in range(B):
            r, dom = S.rng("v3 foreign", *key, b, t), doms[b]
            if t and r.random() < foreign:
                dom, home[b, t] = domain((*key, b, t, "foreign"), fams, dom["d"], not np.array_equal(dom["turn"], np.eye(dom["d"]))), False
            if order is not None and order[t]:
                dom, home[b, t] = domain((*key, b, "origin", order[t]), fams, dom["d"], not np.array_equal(dom["turn"], np.eye(dom["d"]))), False
            x, c = problem(dom, (*key, b, t), n, q)
            mu, sd = CO.fit(x[:8])
            z, scale[b, :len(sd)] = CO.apply(x, mu, sd, E.D), sd
            X[b], y[b], Xq[b], yq[b] = z[:n], c[:n], z[n:], c[n:]
            k.append(dom["k"])
        out.append({"X": torch.as_tensor(X), "y": torch.as_tensor(y), "Xq": torch.as_tensor(Xq), "yq": torch.as_tensor(yq), "k": torch.tensor(k), "sd": torch.as_tensor(scale)})
    return out, doms, home


_TABS = {}


def tables(split):
    if split not in _TABS:
        _TABS[split] = E.Bank(split)
    return _TABS[split].tabs


def features(t, r):
    """Inputs of a life in one table, fixed without looking at any label: numbers as they are, names as yes or no for their (at most five) most frequent values. -> [(column, value or None)], at most D"""
    out = []
    for i in r.permutation(len(t["cols"])):
        kd, u = t["cols"][i]
        if kd == "num":
            if np.nanstd(u) > 1e-9:
                out.append((int(i), None))
        else:
            top, m = np.unique(u[u >= 0], return_counts=True)
            if len(top) > 1:
                out += [(int(i), x) for x in top[np.argsort(-m, kind="stable")][:5 if len(top) != 2 else 1]]
    return out[:E.D]


def real_life(key, B, T, split="train", n=32, q=48, same=None):
    """Lives in real tables. Every problem of a life has new rows (none is ever used twice in a life) and new names and limits of classes. ``same`` True: always the same column is asked for;
    False: another column every time, the asked column is then missing among the inputs; None: every second life. -> as ``life``; tags: table and kind"""
    tabs, out, lives = tables(split), [], []
    for b in range(B):
        for a in range(200):
            r = S.rng("v3 real life", *key, b, a)
            i = b % len(tabs) if split == "held" else int(r.integers(len(tabs)))
            t, one = tabs[i], bool(b // len(tabs) % 2) if same is None and split == "held" else bool(r.integers(2)) if same is None else same
            feats, rows, ps = features(t, r), r.permutation(len(t["block"])), []
            if len({i for i, _ in feats}) < 3 or len(rows) < T * (n + q):
                continue
            ask, at = r.permutation(len(t["cols"])), 0
            for u in range(T):
                for z in range(40):
                    j = int(ask[a % len(ask)]) if one else int(ask[(u + z) % len(ask)])
                    kind, v = t["cols"][j]
                    there = np.isfinite(v) if kind == "num" else v >= 0
                    pool = rows[at:]
                    pool = pool[there[pool]]
                    if z:
                        pool = pool[r.permutation(len(pool))]
                    apart = pool[~np.isin(t["block"][pool], t["block"][pool[:n]])]           # questions about other persons or groups than those learned from
                    if len(apart) < q:
                        break
                    ix = np.concatenate([pool[:n], apart[:q]])
                    f = E._question(kind, v[ix[:n]], int(r.integers(2, E.C + 1)))
                    if f is None:
                        if one:
                            break
                        continue
                    y, k = f(v[ix]), f.k
                    if len(np.unique(y[:n])) >= 2 and np.bincount(y[:n], minlength=k).max() <= 0.86 * n and len(np.unique(y[:8])) >= 2:
                        X = np.stack([np.zeros(n + q) if i == j else t["cols"][i][1][ix] if x is None else (t["cols"][i][1][ix] == x).astype(float) for i, x in feats], 1)
                        ps.append((X, r.permutation(k)[y], k))
                        used = np.isin(rows, ix)
                        rows, at = np.concatenate([rows[used], rows[~used]]), at + n + q      # used rows in front, whatever is behind ``at`` is new
                        break
                if len(ps) <= u:
                    break
            if len(ps) == T:
                lives.append((ps, dict(table=t["name"], same=one, d=len(feats))))
                break
        else:
            raise RuntimeError("no life found")
    for u in range(T):
        X, y, Xq, yq, sc = np.zeros((B, n, E.D), np.float32), np.zeros((B, n), np.int64), np.zeros((B, q, E.D), np.float32), np.zeros((B, q), np.int64), np.zeros((B, E.D), np.float32)
        for b, (ps, _) in enumerate(lives):
            x, c, _ = ps[u]
            mu, sd = CO.fit(x[:8])
            z = CO.apply(x, mu, sd, E.D)
            sc[b, :len(sd)], X[b], y[b], Xq[b], yq[b] = sd, z[:n], c[:n], z[n:], c[n:]
        out.append({"X": torch.as_tensor(X), "y": torch.as_tensor(y), "Xq": torch.as_tensor(Xq), "yq": torch.as_tensor(yq), "k": torch.tensor([ps[u][2] for ps, _ in lives]), "sd": torch.as_tensor(sc)})
    return out, [i for _, i in lives], np.ones((B, T), bool)
