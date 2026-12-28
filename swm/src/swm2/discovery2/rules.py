"""E7, second half: update rules that the improver built (E8, target ``training``) in real training of networks, against optimizers tuned with the same effort.

race    every rule at eight step sizes on real problems, two starts; same data order, same clipping contract, same goal as in ``transfer.problem``
league  for every rule the best list of step sizes is made on practice problems only; the rule itself is chosen there too; then cost until the goal on new problems, in runs and in multiplications
"""
from __future__ import annotations

import pickle

import numpy as np

from . import ml as M
from . import targets as T
from .rec import art, result
from .transfer import CAP, LEVELS, TL, hit

PLAIN = {"sgd": ("sgd", 0.0, M.CENTER["momentum"]), "momentum": ("momentum", 0.9, M.CENTER["momentum"]), "adamw": ("adamw", 0.9, M.CENTER["adamw"]),
         "momentum cosine": ("momentum", 0.9, M.CENTER["momentum"]), "adamw cosine": ("adamw", 0.9, M.CENTER["adamw"])}             # a found rule may let its steps fall, so the usual ones may too


def tup(p):
    return tuple(tup(q) for q in p) if isinstance(p, list) else p


def found(jobs):
    """Rules from finished searches: every replicate counts, also those that changed nothing."""
    out = {}
    for j in jobs:
        for r in result(j)["rows"]:
            out[f"{j.split('.trial.')[1]}#{r['rep']}"] = {k: tup(v) for k, v in r["raw"].items()}
    return out


def race(name, problems, jobs, seeds=(1, 2), limit=None):
    """``problems``: names of ``e7_*`` files (goals are taken from there). Stores validation curves [rules, step sizes, blocks] and the price of a run per rule."""
    F = {"plain gradient": dict(T.Training.start)} | found(jobs)
    names, rows, mult = list(PLAIN) + list(F), [], 0.0
    P = [p for n in problems for p in pickle.load(open(art(f"e7_{n}.pkl"), "rb")) if p["learnable"]][:limit]
    steps = TL * M.MLWorld.K
    for p in P:
        t = M.Task(p["split"], p["index"], "goal", width=p["width"])
        for s in seeds:
            Y, c = [], []
            for n in PLAIN:
                kind, mom, ctr = PLAIN[n]
                R = M.Rule(t, 8, kind, lr=ctr * 10 ** (1.25 * LEVELS) * ((1 - mom) if kind == "momentum" else 1), mom=mom)
                _, rec = M.train(t, R, steps, s, schedule=(lambda k: 0.5 + 0.5 * np.cos(np.pi * k / steps)) if n.endswith("cosine") else None, every=M.MLWorld.K)
                Y.append(rec["val"].T), c.append(rec["cost"])
            f = np.arange(steps) / steps
            pace = np.stack([np.clip(T.run(q["pace"], [f, np.arange(steps) / 100.0], f.shape), 0, 100) for q in F.values()], 1).repeat(8, 1)
            R = M.Rule(t, 8 * len(F), "program", [q["update"] for q in F.values() for _ in range(8)], lr=np.tile(0.03 * 10 ** (1.25 * LEVELS), len(F)))
            _, rec = M.train(t, R, steps, s, schedule=lambda k: pace[k], every=M.MLWorld.K)
            Y += list(rec["val"].T.reshape(len(F), 8, -1))
            c += [rec["cost"]] * len(F)
            mult += 8 * float(sum(c))
            rows.append({"problem": p["index"], "family": p["family"], "start": s, "goal": p["goal"], "Y": np.log(np.stack(Y) + 1e-9).astype(np.float32), "cost": np.array(c), "final": [float(v) for v in np.stack(Y)[:, :, -1].min(1) / p["floor"]]})
    pickle.dump({"names": names, "rows": rows}, open(art(f"e7_{name}.pkl"), "wb"), 4)
    return {"rules": names, "problems": len(P), "multiplications": mult, "programs": {k: {a: M.G.show(b) for a, b in v.items()} for k, v in F.items()}}


def _hits(D):
    return np.array([[[(hit(y, np.log(r["goal"])) + 1) / TL if hit(y, np.log(r["goal"])) is not None else np.inf for y in Y] for Y in r["Y"]] for r in D["rows"]])          # [cases, rules, step sizes], in runs


def order(H):
    """Greedy list of step sizes for one rule on practice cases [cases, step sizes]."""
    out, need, F, ok = [], np.ones(len(H)), np.where(np.isfinite(H), H, 3.0), list(range(H.shape[1]))
    while ok:
        k = min(ok, key=lambda q: float(need @ F[:, q]))
        out.append(k), ok.remove(k)
        need = np.where(np.isfinite(H[:, k]), 0.1 * need, need)
    return out


def spend(h, o):
    """Runs of the list until the goal; every failed run is paid in full."""
    c = 0.0
    for k in o:
        if np.isfinite(h[k]):
            return min(c + h[k], CAP)
        c += 1.0
    return CAP


def league(train, test):
    A, B = ({"names": None, "rows": []} for _ in range(2))
    for D, names in ((A, train), (B, test)):
        for n in names:
            d = pickle.load(open(art(f"e7_{n}.pkl"), "rb"))
            assert D["names"] in (None, d["names"])
            D["names"] = d["names"]
            D["rows"] += d["rows"]
    Ha, Hb, n = _hits(A), _hits(B), A["names"]
    O = [order(Ha[:, i]) for i in range(len(n))]
    practice = [float(np.mean([np.log(spend(h[i], O[i])) for h in Ha])) for i in range(len(n))]
    own = [i for i in range(len(n)) if n[i] not in PLAIN and n[i] != "plain gradient"]
    group = {"found (improver)": ("improver", "search_learn", "search_taught", "search_long"), "found (improver, nothing learned)": ("search_fixed",), "found (random search)": ("uniform", "search_uniform")}
    pick = {k: [i for i in own if n[i].startswith(v)] for k, v in group.items()}
    pick = {k: min(v, key=lambda i: practice[i]) for k, v in pick.items() if v}
    rows = []
    for r, h in zip(B["rows"], Hb):
        w = r["cost"] / r["cost"][n.index("sgd")]                                            # a dearer rule pays more per run
        rows.append({"problem": r["problem"], "family": r["family"], "start": r["start"], **{x: float(spend(h[i], O[i]) * w[i]) for i, x in enumerate(n)}, **{k: float(spend(h[i], O[i]) * w[i]) for k, i in pick.items()}, "final": {x: r["final"][i] for i, x in enumerate(n)}})
    return {"rows": rows, "chosen on practice": {k: n[i] for k, i in pick.items()}, "practice": dict(zip(n, np.round(practice, 3).tolist())), "step sizes": {x: [float(LEVELS[k]) for k in O[i][:3]] for i, x in enumerate(n)}}
