"""What the ``Pilots`` decisions lead to, measured with real learning: a frozen investigator makes a specialist for every affordable set of input groups.

One problem: 32 learning rows, 24 pilot rows, 128 judging rows, inputs split at random into ``G`` groups.
 loss[mask]  log loss on the judging rows of the specialist made from the learning rows with the groups in ``mask`` (after ``steps`` updates of its own)
 now[mask]   what the investigator can measure itself: 4-fold loss on its learning rows, minus that of the class shares
 pilot[j]    a trial of group j alone on the pilot rows, 4-fold: gain over class shares, mean confidence, disagreement of the hypotheses
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from . import child as CH
from . import episodes as E
from . import exam as X
from . import investigator as I
from . import meta as M

G, NL, NP, Q = 6, 32, 24, 128
MASKS = [m for m in range(1 << G) if bin(m).count("1") <= 3]


def _pack(x, y, k, xq, yq):
    """Rows of one sub-problem (inputs already chosen) -> arrays; scales from the learning rows."""
    it = {"X": np.concatenate([x, xq]), "y": np.concatenate([y, yq]), "k": k, "tag": ""}
    return it


@torch.no_grad()
def _run(m, subs, n, steps, size=256):
    """subs: list of items with n learning rows and the same number of judged rows -> (loss, confidence, disagreement) per item."""
    out = []
    for a in range(0, len(subs), size):
        ep = I.tensors(E.pack(subs[a:a + size], n))
        P, w, z = m(ep)
        P = I.study(P, z, ep, steps, m.K, exact=False)
        lp = I.logp(P, ep["Xq"], ep, m.K)
        p = torch.logsumexp(lp + w[:, :, None, None], 1)
        l = -torch.gather(p, 2, ep["yq"][..., None])[..., 0].mean(1)
        conf = p.exp().max(-1).values.mean(1)
        dis = (lp.exp() - p.exp()[:, None]).abs().sum(-1).mean((1, 2))
        out.append(torch.stack([l, conf, dis], 1))
    return torch.cat(out).numpy()


def _shares(y, k, yq):
    f = (np.bincount(y, minlength=k) + 1) / (len(y) + k)
    return -np.log(f[yq]).mean()


def table(m, items, r, steps=0):
    """items: E.items(..., n=NL+NP, q=Q, least=8)."""
    B = len(items)
    grp = []
    for it in items:
        d = it["X"].shape[1]
        g = np.concatenate([np.arange(G), r.integers(0, G, d - G)])
        grp.append(r.permutation(g))
    cols = np.stack([np.bincount(g, minlength=G) for g in grp])
    L, P = slice(0, NL), slice(NL, NL + NP)
    out = {"loss": np.zeros((B, 1 << G)), "now": np.zeros((B, 1 << G)), "pilot": np.zeros((B, G, 3)), "cols": cols, "tag": [t["tag"] for t in items]}
    base = np.array([_shares(t["y"][L], t["k"], t["y"][NL + NP:]) for t in items])
    folds = [np.arange(NL) % 4 == f for f in range(4)]
    pf = [np.arange(NP) % 4 == f for f in range(4)]
    cvb = lambda t, sl, F: np.mean([_shares(t["y"][sl][~f], t["k"], t["y"][sl][f]) for f in F])
    bl, bp = np.array([cvb(t, L, folds) for t in items]), np.array([cvb(t, P, pf) for t in items])
    out["loss"][:, 0] = base
    todo, key = [], []
    for i, t in enumerate(items):
        for mk in MASKS[1:]:
            c = (mk >> grp[i]) & 1 == 1
            todo.append(_pack(t["X"][L][:, c], t["y"][L], t["k"], t["X"][NL + NP:][:, c], t["y"][NL + NP:]))
            key.append((i, mk))
    key = np.array(key)
    out["loss"][key[:, 0], key[:, 1]] = _run(m, todo, NL, steps)[:, 0]
    todo, key = [], []
    for i, t in enumerate(items):
        for mk in MASKS[1:]:
            c = (mk >> grp[i]) & 1 == 1
            for f in folds:
                todo.append(_pack(t["X"][L][~f][:, c], t["y"][L][~f], t["k"], t["X"][L][f][:, c], t["y"][L][f]))
                key.append((i, mk))
    key = np.array(key)
    v = _run(m, todo, NL - NL // 4, steps)[:, 0]
    np.add.at(out["now"], (key[:, 0], key[:, 1]), v / 4)
    for mk in MASKS[1:]:
        out["now"][:, mk] -= bl
    todo, key = [], []
    for i, t in enumerate(items):
        for j in range(G):
            c = grp[i] == j
            for f in pf:
                todo.append(_pack(t["X"][P][~f][:, c], t["y"][P][~f], t["k"], t["X"][P][f][:, c], t["y"][P][f]))
                key.append((i, j))
    key = np.array(key)
    v = _run(m, todo, NP - NP // 4, steps)
    np.add.at(out["pilot"], (key[:, 0], key[:, 1]), v / 4)
    out["pilot"][:, :, 0] -= bp[:, None]
    ent = np.array([_shares(t["y"][L], t["k"], t["y"][L]) for t in items])
    out["card"] = np.stack([np.array([t["k"] for t in items]) / 5, ent, np.zeros(B), np.zeros(B)], 1)
    return out


def join(ts):
    return {k: (sum((list(t[k]) for t in ts), []) if k == "tag" else np.concatenate([t[k] for t in ts])) for k in ts[0]}


def make(name, part, count, steps=0, salt=0, chunk=16):
    """Measure ``count`` problems with investigator ``name`` and keep them. part: 'train' (practice tables and mechanisms, half each), or an exam kind."""
    p = os.path.join(M.ART, f"pilots_{name}_{part}_{steps}_{salt}.npz")
    m, t0, c0 = M.load(name), time.time(), time.process_time()
    split, prt, mix, fams = ("train", 0, 0.5, E.TRAIN_FAM) if part == "train" else X.KINDS[part]
    if part == "final":
        raise RuntimeError("final problems are opened by exam.Exam only")
    bank, ts = E.Bank(split) if mix else None, []
    for c in range(0, count, chunk):
        it = E.items(("pilots", part, salt, c), chunk, NL + NP, Q, mix, bank, prt, fams, least=8)
        ts.append(table(m, it, np.random.default_rng([salt, c, 5]), steps))
    t = join(ts)
    np.savez_compressed(p, **{k: np.array(v) for k, v in t.items()})
    M.save(f"pilots_{name}_{part}_{steps}_{salt}", {"count": len(t["tag"]), "cpu_s": round(time.process_time() - c0, 1), "specialists": len(t["tag"]) * (41 * 5 + 24), "mean_loss_by_groups": {b: round(float(np.mean([t["loss"][:, m].mean() for m in MASKS if bin(m).count("1") == b])), 4) for b in range(4)},
                                              "best_of_3": round(float(t["loss"][:, MASKS].min(1).mean()), 4), "pilot_vs_worth": round(float(np.mean([np.corrcoef(t["pilot"][i, :, 0], t["loss"][i, [1 << j for j in range(G)]])[0, 1] for i in range(len(t["tag"]))])), 3)})
    print(part, len(t["tag"]), round(time.time() - t0), "s", flush=True)


def digest(t):
    """Of a table of measured outcomes: names, types, shapes and values, so that a changed input cannot pass for the old one (R000012/F36)."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(t):
        a = np.ascontiguousarray(t[k])
        h.update(f"{k} {a.dtype.str} {a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load(name, part, steps=0, salt=0):
    z = np.load(os.path.join(M.ART, f"pilots_{name}_{part}_{steps}_{salt}.npz"))
    return {k: z[k] for k in z.files}
