"""Finding the place of a word: a wider search, all labels, an average over explanations, and a trained learner as judge of the evidence (results/swm3/v3cpu/DESIGN_RECOGNISE.md)"""
import itertools

import numpy as np
import torch

from . import bank as BK, ripen as RI, roles as RO


def units(word):
    """Mean and spread of a word under standard normal inputs: fixed, whatever rows were seen"""
    a, b = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")
    with torch.no_grad():
        v = word(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32)).numpy() if isinstance(word, torch.nn.Module) else np.nan_to_num(np.asarray(word(a.ravel(), b.ravel()), float)).reshape(a.shape)
    return BK.units(v)


def columns(word, X, pairs, unit=None):
    """[pairs, rows]: a word on ordered pairs of inputs in its own units; no row has a say in the value of another (R000058/F106)"""
    m, s = unit or units(word)
    x = np.stack([X[:, list(p)] for p in pairs])
    with torch.no_grad():
        v = word(torch.as_tensor(x, dtype=torch.float32)) if isinstance(word, torch.nn.Module) else torch.as_tensor(np.nan_to_num(word(x[..., 0].ravel(), x[..., 1].ravel())).reshape(x.shape[:2]), dtype=torch.float32)
    return ((v - m) / s).float()


def score(words, q, X, y, k):
    """Mean loss of one explanation on all these labels, each left out: the same for every candidate, the true place included"""
    Z = torch.stack([columns(words[m], X, [p])[0] for m, p in q], -1)[None]
    return float(RI.losses(Z, torch.as_tensor(np.asarray(y)).long(), k)[0])


def candidates(words, X, y, k, rows=192, best=12, keep=24, places=None):
    """The ``keep`` best pairs of quantities, judged by the mean loss with every label left out: the ``best`` single quantities, each with every second one (first ``rows`` labels), then all labels for those kept. ``places``: only these
    two pairs of inputs, one for each quantity -> [((word, pair), (word, pair))], losses [candidates] on all labels, their columns [candidates, rows, 2]"""
    pairs = list(itertools.permutations(range(X.shape[1]), 2)) if places is None else [o for p in places for o in (tuple(p), tuple(p)[::-1])]
    names = [(n, p) for n in words for p in pairs]
    V = torch.cat([columns(w, X, pairs) for w in words.values()])
    m, t = min(rows, len(y)), torch.as_tensor(np.asarray(y)).long()
    one = RI.losses(V[:, :m, None], t[:m], k)
    found = {}
    for i in one.argsort()[:best if places is None else len(names)].tolist():
        ok = [j for j, (_, p) in enumerate(names) if (set(p) != set(names[i][1]) if places is None else j // 2 % 2 != i // 2 % 2)]     # told: the other quantity, also where both sit on the same two inputs
        two = RI.losses(torch.stack([V[i, :m][None].expand(len(ok), -1), V[ok][:, :m]], -1), t[:m], k)
        for j, l in zip(ok, two.tolist()):
            found.setdefault((min(i, j), max(i, j)), l)
    top = sorted(found, key=found.get)[:keep]
    Z = torch.stack([torch.stack([V[i], V[j]], -1) for i, j in top])
    l = RI.losses(Z[:, :len(y)], t, k, chunk=8) if len(y) > m else torch.tensor([found[q] for q in top])
    o = l.argsort().tolist()
    return [(names[top[i][0]], names[top[i][1]]) for i in o], l[o].numpy(), Z[o].numpy()


@torch.no_grad()
def judged(model, Z, y, k, rows=64, rounds=4):
    """Mean loss of the trained sequential learner on the labels of the first ``rows`` rows, each left out of its solve, with a candidate's two quantities as its only inputs -> [candidates]"""
    from ..investigation import episodes as E
    m, C = min(rows, len(y)), len(Z)
    X = torch.zeros(C, m, E.D)
    X[..., :2] = torch.as_tensor(np.clip(Z[:, :m], -4, 4), dtype=torch.float32)
    t = torch.as_tensor(np.asarray(y[:m])).long()[None].expand(C, -1)
    R, f = model.rows(X, t, torch.full((C,), int(k))), model.start(C)
    for i in range(rounds):
        f = model.revise(f, R, False, None, i)
    lp = model.left_out(f, R)
    lp = lp[0] if isinstance(lp, tuple) else lp
    s = torch.gather(lp, 3, t[:, None, :, None].expand(-1, lp.shape[1], -1, 1))[..., 0]       # [candidates, hypotheses, rows]
    return -torch.logsumexp(s + f["logw"][:, :, None], 1).mean(1).numpy()


def weights(loss, n, most=8):
    """Shares of the best explanations by their evidence, ``n`` labels"""
    o = np.argsort(loss)[:most]
    e = -(loss[o] - loss[o[0]]) * n
    w = np.exp(e)
    w = np.where(w / w.sum() > 1e-3, w, 0)
    return o, w / w.sum()
