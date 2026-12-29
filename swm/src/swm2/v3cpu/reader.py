"""Strong ordinary readers for any set of quantities, and the factor of rows between two learning curves (results/swm3/v3cpu/DESIGN_READER.md)"""
import math

import numpy as np
import torch


@torch.enable_grad()
def networks(X, y, k, A, members=12, width=32, steps=500, lr=1e-2, seed=0):
    """Twelve small networks, each with its own tenth of the rows kept back to choose when to stop, averaged -> probabilities [rows of A, k]"""
    n, g = len(y), torch.Generator().manual_seed(int(seed))
    m, s = X.mean(0), X.std(0) + 1e-4
    x, a = (torch.as_tensor(np.clip((v - m) / s, -8, 8), dtype=torch.float32) for v in (X, A))
    t, d = torch.as_tensor(np.asarray(y)).long(), X.shape[1]
    back = max(n // 10, 4)
    order = torch.stack([torch.randperm(n, generator=g) for _ in range(members)])
    kept, use = order[:, :back], order[:, back:]
    shapes = [(d, width), (width, width), (width, k)]
    W = [(torch.randn(members, i, o, generator=g) * math.sqrt((2 if j < 2 else .1) / i)).requires_grad_(True) for j, (i, o) in enumerate(shapes)]
    B = [torch.zeros(members, 1, o, requires_grad=True) for _, o in shapes]

    def out(z):                                                                              # [members, rows, inputs]
        for j in range(3):
            z = z @ W[j] + B[j]
            z = torch.nn.functional.gelu(z) if j < 2 else z
        return z
    ce = lambda f, l: torch.nn.functional.cross_entropy(f.reshape(-1, k), l.reshape(-1), reduction="none").reshape(members, -1).mean(1)
    o = torch.optim.AdamW(W + B, lr=lr, weight_decay=.03)
    best, state = torch.full((members,), float("inf")), [p.detach().clone() for p in W + B]
    for i in range(steps):
        for q in o.param_groups:
            q["lr"] = lr * min(1, (i + 1) / 20) * (.02 + .98 * .5 * (1 + math.cos(math.pi * i / steps)))
        b = use if use.shape[1] <= 256 else use.gather(1, torch.randint(use.shape[1], (members, 256), generator=g))
        l = ce(out(x[b]), t[b]).sum()
        o.zero_grad()
        l.backward()
        o.step()
        if i % 10 == 9:
            with torch.no_grad():
                e = ce(out(x[kept]), t[kept])
                won = e < best
                best = torch.where(won, e, best)
                for p, c in zip(W + B, state):
                    c[won] = p.detach()[won]
    with torch.no_grad():
        for p, c in zip(W + B, state):
            p.copy_(c)
        return torch.softmax(out(a[None].expand(members, -1, -1)), -1).mean(0).numpy().astype(float) * .98 + .02 / k


def boosted(X, y, k, A):
    from sklearn.ensemble import HistGradientBoostingClassifier
    have, p, small = np.unique(y), np.zeros((len(A), k)), len(y) < 200
    if len(have) < 2:
        return p + 1 / k
    m = HistGradientBoostingClassifier(max_iter=60 if small else 200, learning_rate=.1 if small else .06, max_leaf_nodes=7 if small else 15, min_samples_leaf=3 if small else 10, l2_regularization=1., random_state=0).fit(X, y)
    p[:, have] = m.predict_proba(A)
    return .97 * p + .03 / k


def factor(rows, curve, loss):
    """How many rows the learner with this falling curve needs for ``loss``: linear in log rows between measured sizes; inf if the largest is not enough, the smallest if it is enough"""
    c = np.minimum.accumulate(np.asarray(curve, float))
    if loss >= c[0]:
        return float(rows[0])
    if loss < c[-1]:
        return float("inf")
    j = int(np.argmax(c <= loss))
    u = (c[j - 1] - loss) / max(c[j - 1] - c[j], 1e-12)
    return float(np.exp((1 - u) * np.log(rows[j - 1]) + u * np.log(rows[j])))
