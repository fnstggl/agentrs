"""One graph out of a belief (review R000098, F147): lock one stored computation with its places at a few labels, renew only its reading later, cut its learned part out, put it back"""
import itertools

import numpy as np
import torch

from . import book as BK, edits as ED, readers as RE, sharp as SP


def reading(R, name, a, U, y, A, at):
    """Hypothesis (name, a) of the recall R, its borders, names and blur from the first n labels for n in ``at`` -> [labels, rows, k]"""
    v = R.number(R.items[name][0], [a], torch.cat([torch.as_tensor(U, dtype=torch.float32), torch.as_tensor(A, dtype=torch.float32)]))[0]
    return np.stack([RE.Heard(y[:n], R.k, R.blur).tell(v[:n], v[len(U):])[0].numpy() for n in at])


def lock(R, H, pool, most=24):
    """The hypothesis whose forecasts on unlabelled rows lose least if the whole belief is right -> (name, a). H: hypotheses, best first"""
    w = np.exp([h[0] - H[0][0] for h in H[:most]])
    P = np.stack([R.heard.tell(R.number(R.items[n][0], [a], R.X)[0], R.number(R.items[n][0], [a], torch.as_tensor(pool, dtype=torch.float32))[0])[0].numpy() for _, n, a, _ in H[:most]])
    belief = np.einsum("h,hrk->rk", w / w.sum(), P)
    return H[int(np.einsum("rk,hrk->h", belief, np.log(np.maximum(P, 1e-4))).argmax())][1:3]


def cut(R, name, a, nets=41, orders=120):
    """The learned part exchanged for the best of as many untaught nets on the same columns by the same labels; joined column and share stay; every order of the columns, a random 120 where there are more -> (recall over untaught nets, name, a)"""
    m = R.items[name][1]
    T = SP.Sharp({f"net {i}": BK.blank(m, 500 + i) for i in range(nets)}, R.X.numpy(), R.y, R.k, blur=R.blur)
    p = [*dict.fromkeys(itertools.permutations(a[:-2]))]
    B = [(*p[i], *a[-2:]) for i in np.random.default_rng(0).permutation(len(p))[:orders]]
    got = [(float(l), q, b) for q in T.items for b, l in zip(B, T.heard.evidence(T.number(T.items[q][0], B, T.X)))]
    return T, *max(got, key=lambda g: g[0])[1:]


def recall(items, U, y, k, seed, blur=None, habit=None):
    """-> the recall at the labels given and its hypotheses, best first"""
    R = SP.Sharp(items, U, y, k, seed=seed, blur=blur, habit=habit)
    return R, ED.merged(R.search())
