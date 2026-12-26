"""Training jobs for the neural learners. Checkpoint -> artifacts/N_<tag>.pkl, raw per-world curves and the training log -> runs/N.train.<tag>.json."""
from __future__ import annotations

import os
import pickle

import numpy as np

from . import neural as N
from . import records as R
from .neural_eval import data


def subset(G, n):
    """The first n worlds, spread evenly over families: smaller budgets are contained in larger ones."""
    out = {}
    fams = sorted({f for g in G.values() for f in np.unique(g["family"])})
    for k, g in G.items():
        ix = []
        for j, f in enumerate(fams):
            w = np.flatnonzero(g["family"] == f)
            ix += w[:n // len(fams) + (j < n % len(fams))].tolist()
        out[k] = np.array(ix, int)
    return {k: v for k, v in out.items() if len(v)}


def constants(G, V, names, families=None):
    """True law constants of stored worlds, for two sets of groups, scaled by the spread among the practised worlds of ``G`` (the same scale in both sets). A world without the constant gets 0.
    Privileged: for finding out what a learner lacks, never for a learner that is evaluated."""
    from . import worlds as W
    raw = lambda g: np.array([[float(np.ravel(W.World(*k).p.get(n, np.nan))[0]) for n in names] for k in g["key"]], np.float64)
    A, B = ({k: raw(g) for k, g in H.items()} for H in (G, V))
    z = np.concatenate([A[k][np.isin(g["family"], families)] if families else A[k] for k, g in G.items()])
    m, s = np.nanmean(z, 0), np.nanstd(z, 0) + 1e-6
    return [{k: np.nan_to_num((v - m) / s).clip(-4, 4).astype(np.float32) for k, v in H.items()} for H in (A, B)]


def train(tag, kind, steps=1500, lr=2e-3, worlds=2200, seed=0, dataset="train", valid="dev", init=None, freeze=(), families=None, K=(4, 8), bs=12, units=0.0, frame=0.0, horizon=0, weight=1.0, rel=0.0, hint=0.0, often=(), times=4, also=None, plan=None, told=(), floor=0.01, turn=0.0, only=None, **cfg):
    G, V = data(dataset), data(valid)
    if told:                                                                                 # privileged diagnosis only: true constants of the world bend the activations
        cg, cv = constants(G, V, told, families)
        G, V = {k: dict(g, code=cg[k]) for k, g in G.items()}, {k: dict(g, code=cv[k]) for k, g in V.items()}
        cfg = dict(cfg, code=len(told))
    if families:
        G = {k: {a: (v[np.isin(g["family"], families)] if isinstance(v, np.ndarray) else v) for a, v in g.items()} for k, g in G.items()}
        G = {k: g for k, g in G.items() if len(g["n"])}
    if only:                                                                                 # (job, j): the worlds that ``library.kinds`` or ``library.again`` gave to member j
        at = R.load(only[0])[only[0]]["result"]["member"]
        ix = {k: np.flatnonzero(np.array(at[str(k)]) == only[1]) for k in G if str(k) in at}
        ix = {k: v for k, v in ix.items() if len(v)}
    else:
        ix = subset(G, worlds)
    G = {k: G[k] for k in ix}
    if often:                                                                                # some laws are practised ``times`` as often
        ix = {k: np.concatenate([v] + [v[np.isin(G[k]["family"][v], often)]] * (times - 1)) for k, v in ix.items()}
    m = N.Learner(kind, seed=seed, **cfg)
    first = pickle.load(open(os.path.join(R.ART, f"N_{init}.pkl"), "rb"))["model"] if init else None
    if init and any(cfg.get(k, first["cfg"][k]) != first["cfg"][k] for k in ("B", "mem", "width")):      # a larger or smaller network that keeps what the first one had learned
        from .rsi import transplant
        m = transplant(first, {**m.cfg, "kind": kind}, seed)
        took = ["transplanted"]
    else:
        took = N.adopt(m, first, tuple(freeze)) if init else []
    if also:                                                                                 # parts that only the second checkpoint has
        rec = pickle.load(open(os.path.join(R.ART, f"N_{also}.pkl"), "rb"))["model"]
        took += N.adopt(m, dict(rec, state={k: v for k, v in rec["state"].items() if k not in took}), tuple(freeze))
    p0 = {k: v.clone() for k, v in m.state_dict().items()}
    few = {k: {a: (v[:20] if isinstance(v, (np.ndarray, list)) else v) for a, v in g.items()} for k, g in V.items()}
    middle, P = [], None
    if plan:                                                                                 # a curriculum; the score half way shows what is forgotten afterwards
        from .curriculum import Plan
        P = Plan(plan, sorted({str(f) for k in ix for f in np.unique(G[k]["family"][ix[k]])}))
    hist, diag = N.train(m, G, steps, batch_size=bs, lr=lr, K=K, seed=seed, every=max(steps // 8, 25), valid=few, worlds=ix, units=units, frame=frame, horizon=horizon, weight=weight, rel=rel, hint=hint, floor=floor, turn=turn,
                         plan=P, half=(lambda q: middle.append(N.curves(q, V)[1])) if plan else None)
    fam, cur = N.curves(m, V)
    _, fut = N.futures(m, V)
    some = {k: ix[k][np.unique(np.linspace(0, len(ix[k]) - 1, 60).astype(int))] for k in G}
    tr = {k: {a: (v[some[k]] if isinstance(v, np.ndarray) else v) for a, v in g.items()} for k, g in G.items()}
    ftr, ctr = N.curves(m, tr)
    pickle.dump({"model": N.save(m), "tag": tag}, open(os.path.join(R.ART, f"N_{tag}.pkl"), "wb"))
    move = {k: float((v - p0[k]).norm() / (p0[k].norm() + 1e-9)) for k, v in m.state_dict().items()}
    return {"tag": tag, "kind": kind, "cfg": m.cfg, "steps": steps, "lr": lr, "families": families, "often": list(often), "worlds": int(sum(len(np.unique(v)) for v in ix.values())), "seed": seed, "parameters": sum(p.numel() for p in m.parameters()),
            "valid": valid, "order": "stored", "family": fam.tolist(), "curve": np.round(cur, 5).tolist(), "futures_after": [1, 3, 6, 10], "futures": np.round(fut, 5).tolist(), "horizon": horizon, "rel": rel, "hint": hint, "floor": floor, "turn": turn, "train_family": ftr.tolist(), "train_curve": np.round(ctr, 5).tolist(), "log": diag,
            "init": init, "only": only and list(only), "also": also, "told": list(told), "plan": plan, "practised": P and P.seen, "middle": np.round(middle[0], 5).tolist() if middle else None, "adopted": took, "frozen": list(freeze), "loss": np.round(np.array(hist)[:: max(1, len(hist) // 200)], 4).tolist(), "relative_parameter_change": move}


def score(curve):
    """Mean log unexplained share over the learning curve, per world (lower is better). 0.01 keeps single perfect worlds from dominating."""
    return np.log(np.asarray(curve)[:, 1:] + 0.01).mean(1)


def reference(name, kind, weights=None, dataset="dev"):
    """The engineered learner on exactly the same evidence and queries (raw per-world curves)."""
    from . import learner as LL
    from . import reference as RF
    th = None if weights is None else pickle.load(open(os.path.join(R.ART, weights), "rb"))["th"]
    fam, c = RF.curves(data(dataset), LL.seed_genome()["features"], kind, th)
    return {"name": name, "kind": kind, "weights": weights, "dataset": dataset, "family": fam.tolist(), "curve": np.round(c, 5).tolist()}
