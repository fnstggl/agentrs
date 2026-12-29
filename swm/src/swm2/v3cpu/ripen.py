"""Words that ripen in use: the learner itself finds which of its words, on which inputs, explains a problem, and moves all words together by the evidence of all problems so far (results/swm3/v3cpu/DESIGN_RIPEN.md)"""
import copy
import itertools
import math

import numpy as np
import torch

from . import sharpen as SH


def columns(word, X, pairs):
    """[pairs, rows]: a word on many ordered pairs of inputs at once"""
    with torch.no_grad():
        x = np.stack([X[:, list(p)] for p in pairs])                                         # [pairs, rows, 2]
        if isinstance(word, torch.nn.Module):
            v = word(torch.as_tensor(x, dtype=torch.float32))
        else:
            v = torch.as_tensor(np.nan_to_num(word(x[..., 0].ravel(), x[..., 1].ravel())).reshape(x.shape[:2]), dtype=torch.float32)
        return (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-4)


@torch.no_grad()
def losses(V, y, k, chunk=64):
    """Mean loss with every row left out, for many sets of quantities. V [sets, rows, quantities] -> [sets]"""
    n, Y, out, eye = V.shape[1], torch.nn.functional.one_hot(y, k).float() - 1 / k, [], SH.NOISE * torch.eye(V.shape[1])
    for v in V.split(chunk):
        d, L = torch.cdist(v, v) ** 2, []
        for w in SH.WIDTHS if n > 32 else SH.WIDTHS[1:]:
            A = torch.linalg.inv(torch.exp(-d / (2 * w * w)) + eye)
            f = Y - (A @ Y) / torch.diagonal(A, dim1=1, dim2=2)[..., None]
            L += [torch.log_softmax(f * t, -1)[:, torch.arange(n), y].sum(1) for t in SH.SHARP]
        out.append((math.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n)
    return torch.cat(out)


def explain(words, X, y, k, rows=192, best=3):
    """Which two quantities, each a word on an ordered pair of inputs, foretell the labels? The best single ones, each completed by the best second -> [(word, pair), (word, pair)], mean loss"""
    X, y = X[:rows], torch.as_tensor(y[:rows]).long()
    pairs = list(itertools.permutations(range(X.shape[1]), 2))
    names = [(n, p) for n in words for p in pairs]
    V = torch.cat([columns(w, X, pairs) for w in words.values()])                            # [words x pairs, rows]
    one = losses(V[..., None], y, k)
    found = (float("inf"), None)
    for i in one.argsort()[:best].tolist():
        two = losses(torch.stack([V[i][None].expand_as(V), V], -1), y, k)
        two[[j for j, (_, p) in enumerate(names) if set(p) == set(names[i][1])]] = float("inf")    # another pair of inputs
        j = int(two.argmin())
        if float(two[j]) < found[0]:
            found = (float(two[j]), [names[i], names[j]])
    return found[1], found[0]


@torch.enable_grad()
def ripen(words, kin, steps=400, lr=2e-3, rows=256, seed=0, every=100):
    """All words move together. ``kin``: [(inputs, labels, classes, [(word, pair), (word, pair)])]. The state is the one that foretells the rows kept back best, the start among them -> new words, mean loss on rows kept back at every look"""
    W = {n: copy.deepcopy(w).requires_grad_(True) for n, w in words.items()}
    cut = SH.ROWS - max(SH.ROWS // 10, 96)
    P = [(torch.as_tensor(np.stack([X[:SH.ROWS][:, list(p)] for _, p in q], 1), dtype=torch.float32), torch.as_tensor(y[:SH.ROWS]).long(), k, [n for n, _ in q]) for X, y, k, q in kin]
    see = lambda x, names, i: torch.stack([W[n](x[i][:, j]) for j, n in enumerate(names)], -1)
    g = torch.Generator().manual_seed(seed)

    def held():
        with torch.no_grad():
            return float(np.mean([SH._foretell(see(x, n, slice(0, 384)), y[:384], see(x, n, slice(cut, SH.ROWS)), y[cut:], k) for x, y, k, n in P]))
    keep = lambda: {n: copy.deepcopy(w.state_dict()) for n, w in W.items()}
    best, state = held(), keep()
    log, o = [round(best, 4)], torch.optim.Adam([p for w in W.values() for p in w.parameters()], lr=lr)
    for i in range(steps):
        for q in o.param_groups:
            q["lr"] = lr * min(1, (i + 1) / 20) * (.52 + .48 * math.cos(math.pi * i / steps))
        x, y, k, n = P[int(torch.randint(len(P), (1,), generator=g))]
        at = torch.randperm(cut, generator=g)[:rows]
        l = SH.left_out(see(x, n, at), y[at], k)
        o.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_([p for w in W.values() for p in w.parameters()], 1.)
        o.step()
        if (i + 1) % every == 0:
            e = held()
            log.append(round(e, 4))
            if e < best:
                best, state = e, keep()
    for n, w in W.items():
        w.load_state_dict(state[n])
        w.requires_grad_(False)
    return W, log


def problem(key, op, fams, n=SH.ROWS, q=SH.ASKED):
    """An origin of its own with one problem, nothing said -> (inputs [rows, d], labels, classes), and for the host the two programs"""
    from . import lives as LI
    dom = LI.made(key, fams, 1, True, (op,))
    X, y = LI.problem(dom, (*key, "rich"), n, q)
    return (np.clip((X - X[:n].mean(0)) / X[:n].std(0), -8, 8).astype(np.float32), np.asarray(y), int(dom["k"])), [tuple(p[1:]) for p in dom["made"]]
