"""What a trained neural learner does with evidence: raw per-world curves under right, wrong and missing evidence, state resets and parameter resets."""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch

from . import neural as N
from . import records as R

CONDITIONS = ("correct", "outcomes", "other_world", "negated")


def ckpt(tag):
    return pickle.load(open(os.path.join(R.ART, f"N_{tag}.pkl"), "rb"))


def data(tag):
    """Stored episodes. Large sets live in a folder of memory-mapped arrays that all processes share."""
    d = os.path.join(R.ART, f"ep_{tag}")
    if not os.path.isdir(d):
        return pickle.load(open(d + ".pkl", "rb"))
    out = {}
    for name, meta in pickle.load(open(os.path.join(d, "meta.pkl"), "rb")).items():
        out[name] = dict(meta, **{f[:-4].split("__")[1]: np.load(os.path.join(d, f), mmap_mode="r") for f in sorted(os.listdir(d)) if f.startswith(f"{name[0]}{name[1]}__")})
    return out


def generate(tag, split, families, count, first=0, salt="dev", K=10, Q=4, opt=None, block=440):
    """``count`` worlds, taking the families in turn, so any prefix is balanced. Written block by block to keep memory small."""
    from . import episodes as EP, pool
    d = os.path.join(R.ART, f"ep_{tag}")
    os.makedirs(d, exist_ok=True)
    jobs = [((split, families[i % len(families)], first + i // len(families), salt, 0), K, Q, "mix", 0, opt) for i in range(count)]
    size, files, meta, cost = {}, {}, {}, []
    for a in range(0, count, block):
        res = pool.pmap(EP.episode, jobs[a:a + block], chunk=8)
        if not all(r[0] for r in res):
            raise RuntimeError([r[1] for r in res if not r[0]][0])
        cost += [r[1][1] for r in res]
        for name, g in EP.groups([r[1][0] for r in res if r[1][0] is not None]).items():
            m = meta.setdefault(name, {"kind": g["kind"], "M": g["M"], "key": [], "n": [], "dt": [], "sigma": [], "family": [], "after": [], "spent": []})
            for k in m:
                if k not in ("kind", "M"):
                    m[k] += list(g[k])
            for k, v in g.items():
                if isinstance(v, np.ndarray) and k not in m:
                    p = os.path.join(d, f"{name[0]}{name[1]}__{k}.npy")
                    if p not in files:                                                       # header for the largest possible length, corrected at the end
                        files[p] = open(p, "wb")
                        size[p] = [0, v.shape[1:], v.dtype]
                        files[p].write(b"\0" * 128)
                    files[p].write(np.ascontiguousarray(v).tobytes())
                    size[p][0] += len(v)
    for p, f in files.items():
        n, sh, ty = size[p]
        h = ("{'descr': %r, 'fortran_order': False, 'shape': %r, }" % (np.lib.format.dtype_to_descr(ty), (n,) + sh)).encode()
        f.seek(0)
        f.write(b"\x93NUMPY\x01\x00" + (118).to_bytes(2, "little") + h + b" " * (117 - len(h)) + b"\n")
        f.close()
    for m in meta.values():
        for k in ("n", "dt", "sigma", "family", "after", "spent"):
            m[k] = np.array(m[k])
    pickle.dump(meta, open(os.path.join(d, "meta.pkl"), "wb"))
    return {k: len(m["n"]) for k, m in meta.items()}


def _score(c):
    return np.log(c + 0.01)


@torch.no_grad()
def last_only(model, G, bs=20):
    """Temporary state reset before the last run: the belief holds one run although ten were made."""
    out = []
    for g in G.values():
        order = np.argsort(g["n"], kind="stable")
        for i in range(0, len(order), bs):
            _, c = model.loss(N.batch(g, order[i:i + bs], [g["y"].shape[1] - 1]))
            out.append(c.numpy()[:, -1])
    return np.concatenate(out)[np.argsort(N.stored(G))]


@torch.no_grad()
def changes(model, G, bs=20):
    """Relative change of the belief's coefficients caused by every run."""
    out = []
    for g in G.values():
        b = N.batch(g, np.arange(min(bs, len(g["n"]))))
        t = [c * s.view(-1, 1, 1, 1) for c, s, _ in model.adapt(b["runs"], b["dt"])]
        out.append(torch.stack([(y - x).flatten(1).norm(dim=1) / (y.flatten(1).norm(dim=1) + 1e-9) for x, y in zip(t[:-1], t[1:])], 1).numpy())
    return np.concatenate(out)


def evidence(tag, dataset="dev"):
    """Raw curves [world][runs 0..K] of the unexplained share of future queries."""
    m, G = N.load(ckpt(tag)["model"]), data(dataset)
    out = {"tag": tag, "kind": m.kind, "dataset": dataset, "curves": {}}
    for c in CONDITIONS:
        f, cur = N.curves(m, G, scramble=None if c == "correct" else c)
        out["curves"][c] = np.round(cur, 5).tolist()
    out["family"] = f.tolist()
    out["state_reset"] = np.round(last_only(m, G), 5).tolist()
    out["parameters_reset"] = np.round(N.curves(N.Learner(**dict(m.cfg, seed=m.cfg["seed"] + 977)), G)[1], 5).tolist()
    out["belief_change"] = np.round(changes(m, G), 5).tolist()
    return out


def summary(r):
    f = lambda c: round(float(_score(np.asarray(c))[:, -1].mean()), 3)
    return {**{k: f(v) for k, v in r["curves"].items()}, "none": round(float(_score(np.asarray(r["curves"]["correct"]))[:, 0].mean()), 3),
            "state_reset": round(float(_score(np.asarray(r["state_reset"])).mean()), 3), "parameters_reset": f(r["parameters_reset"]), "min_belief_change": float(np.min(r["belief_change"]))}
