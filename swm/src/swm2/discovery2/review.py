"""Independent check of the first cycle: its tables rebuilt from the committed CSV files, its code run on small decisive cases. Changes nothing of the first cycle; every function returns numbers for ``PREVIOUS_EXPERIMENT_AUDIT.md``."""
from __future__ import annotations

import ast
import csv
import inspect
import os
import pickle

import numpy as np

from .rec import ROOT, art, boot, result

OLD = os.path.normpath(os.path.join(ROOT, "../discovery"))
SETS = ("known", "combos", "laws", "simulators", "crucible")


def curves():
    """job -> {law: error after 0..10 runs}, from the committed table."""
    out = {}
    for r in csv.DictReader(open(os.path.join(OLD, "tables/curves.csv"))):
        try:
            out.setdefault(r["job"], {})[r["law"]] = np.array([float(r[f"after_{k}"]) for k in range(11)])
        except ValueError:
            continue
    return out


def lg(x):
    return np.log(x + 0.01)


def advantage(base="eng:net", new="main", seeds=(0, 1, 2), prefix="F"):
    """§8, §9: log error of the engineered learner minus that of the neural one, per set, law, training and number of runs. Positive = neural better."""
    C, out = curves(), {}
    for s in SETS:
        B = C[f"{prefix}.{s}.{base}"]
        M = {q: C[f"{prefix}.{s}.{new}{q}"] for q in seeds if f"{prefix}.{s}.{new}{q}" in C}
        laws = sorted(B)
        D = np.array([[lg(B[l]) - lg(M[q][l]) for l in laws] for q in M])                       # [training, law, runs]
        a = D[:, :, 1:].mean(-1)                                                            # mean over 1..10 runs
        out[s] = {"all": boot(a.mean(0)), "laws": {l: round(float(v), 3) for l, v in zip(laws, a.mean(0))}, "worst law": [laws[int(a.mean(0).argmin())], round(float(a.mean(0).min()), 3)],
                  "by training": [round(float(v), 3) for v in a.mean(1)], "by runs": D.mean((0, 1)).round(3).tolist()}
    return out


def revision():
    """§11: what the learned revision of old evidence changed: law learner without it minus learner with it, after ten runs and over 1..10."""
    C, out = curves(), {}
    for s in SETS:
        q = [i for i in (0, 1, 2) if f"F.{s}.law{i}" in C and f"F.{s}.main{i}" in C]
        laws = sorted(C[f"F.{s}.law{q[0]}"])
        D = np.array([[lg(C[f"F.{s}.law{i}"][l]) - lg(C[f"F.{s}.main{i}"][l]) for l in laws] for i in q])
        out[s] = {"after 10": {l: round(float(v), 3) for l, v in zip(laws, D[:, :, 10].mean(0))}, "mean after 10": round(float(D[:, :, 10].mean()), 3), "mean 1..10": round(float(D[:, :, 1:].mean()), 3), "laws harmed after 10": int((D[:, :, 10].mean(0) < 0).sum()), "of": len(laws), "trainings": len(q)}
    return out


def improvement_per_run():
    """§9: does the learner itself improve with runs, whatever the baseline does?"""
    C, out = curves(), {}
    for s in SETS:
        r = {}
        for n in ("eng:net", "main0", "law0", "solve0"):
            if f"F.{s}.{n}" in C:
                r[n] = np.mean([lg(v) for v in C[f"F.{s}.{n}"].values()], 0).round(3).tolist()
        out[s] = r
    return out


# ---- the old code on small decisive cases -----------------------------------------------------------------------------------------------------------------------------------
def prefixes(n=20000):
    """§10: how often each number of runs got credit in the main training of the first cycle (K from 4 to 8), from its own sampling line; the two learners compared had different schedules."""
    from ..discovery import neural as N
    src = inspect.getsource(N.train)
    line = [l.strip() for l in src.splitlines() if "r.integers(2, n + 1)" in l]
    r, c = np.random.default_rng(0), {}
    for _ in range(n):
        m = int(r.integers(4, 9))
        for k in sorted({int(r.integers(2, m + 1)), m}):
            c[k] = c.get(k, 0) + 1
    return {"line in the source": line, "share of episodes with credit": {k: round(c.get(k, 0) / n, 3) for k in range(1, 11)}}


def unused(module, name):
    """Is a parameter or attribute ever read? Counts reads in the syntax tree, not in comments."""
    t = ast.parse(inspect.getsource(module))
    return sum(isinstance(x, ast.Name) and x.id == name and isinstance(x.ctx, ast.Load) or isinstance(x, ast.Attribute) and x.attr == name and isinstance(x.ctx, ast.Load) for x in ast.walk(t))


def planner(tag="main.law.s0", worlds=1):
    """§13: does depth change anything? The same worlds with depth 1, 2 and 5: experiments chosen and simulated transitions. And: does the planner's own measurement know about precise sensors?"""
    from ..discovery import neural as N
    from ..discovery import planner as PL
    from ..discovery import worlds as W
    m, out = N.load(pickle.load(open(art(f"N_{tag}.pkl"), "rb"))["model"]), []
    for i in range(worlds):
        w = W.World("dev", W.TRAIN_FAMILIES[i], 5, "review", 0)
        j, row = W.Judge(w, 4), {}
        for d in (1, 2, 5):
            n, f = [0], w.simulate

            def counted(*a, **k):
                n[0] += 1
                return f(*a, **k)
            w.simulate = counted
            r, br = PL.run_planner(m, w, j, 0, n=4, depth=d, keep=True)
            w.simulate = f
            row[d] = {"transitions": n[0], "J": r["J"], "gains": [np.round(b["gain"], 6).tolist() for b in br]}
        out.append({"family": w.family, "same decisions for every depth": all(row[d]["gains"] == row[1]["gains"] for d in row), "transitions": {d: row[d]["transitions"] for d in row}, "J": {d: row[d]["J"] for d in row}})
    return {"worlds": out, "reads of .depth in planner.py": unused(PL, "depth") - 0, "planner's measurement mentions the sensor choice": "sensor" in inspect.getsource(PL.Planner._measure), "real laboratory uses it": "sensor" in inspect.getsource(W.Lab.__init__)}


def growth(tag="main.law.s0"):
    """§12: is the learner still the same right after new activations are attached, before anything is trained? One world, belief after 1..6 runs."""
    from ..discovery import grow as GR
    from ..discovery import neural as N
    out = {}
    for t in (tag, "main.solve.s0", "main.calm.s0"):
        m = N.load(pickle.load(open(art(f"N_{t}.pkl"), "rb"))["model"])
        new = GR.fresh()
        try:
            s = GR.sprout(m, new, strength=-20.0)
        except Exception as e:                                                             # noqa: BLE001
            out[t] = {"error": repr(e)[:200]}
            continue
        back = GR.rejoin(s, m)
        out[t] = {"kind before": m.kind, "kind after sprout": s.kind, "kind after rejoin": back.kind, "updater before": type(m.fast).__name__, "updater after sprout and rejoin": type(back.fast).__name__}
    out["fewest runs before growth is tried"] = 4 if "if K < 4" in inspect.getsource(GR.grow2) else None
    return out


def comparison():
    """§14: is ``replay`` read, are costs kept, is a changed checkpoint noticed by ``where``, what does "done" mean?"""
    from ..discovery import compare as CP
    from ..discovery import confirm as CF
    from ..discovery import records as RC
    src = inspect.getsource
    t = ast.parse(src(CP.world_job))
    reads = sum(isinstance(x, ast.Name) and x.id == "replay" and isinstance(x.ctx, ast.Load) for x in ast.walk(t))
    return {"reads of replay in world_job": reads, "keys kept from a result": [q for q in ("J", "e", "regret", "runs", "adopted", "cost", "spent", "price") if f'"{q}"' in src(CP.world_job)],
            "where ignores the list of changes": "d, _ = frozen()" in src(CF.where), "done looks only at the file name": src(RC.done).strip().endswith("os.path.exists(path(job))"),
            "paired checks world names": "key" in src(CF.paired)}


def eligibility():
    """§14: worlds that the episode filter let through although they fail the registered check, among the regenerated practice worlds and development sets."""
    return {s: {"rejected": [(b["key"][1], b["key"][2], b["why"]) for b in result(f"E1.build.{s}")["rejected"] if b["why"] != ["not finite (old filter)"]]} for s in ("train16", "known", "combos", "laws", "simulators", "crucible")}


def eligibility_again(n=550, first=0):
    """The first cycle's own practice worlds (names from its stored episodes): how many fail the registered check?"""
    from ..discovery import worlds as W
    from .fix import reasons
    old, keys = pickle.load(open(art("ep_train.pkl"), "rb")), []
    for g in old.values():
        keys += [tuple(k) for k in g["key"]]
    keys = sorted(keys, key=str)
    keys, bad = [keys[i] for i in np.random.default_rng(0).permutation(len(keys))[first:first + n]], []
    for k in keys:
        w = W.World(*k)
        y = reasons(w, W.Judge(w))
        if y:
            bad.append((k[1], int(k[2]), y))
    return {"worlds": len(keys), "fail": len(bad), "which": bad}


def text_overlap():
    """§14: share of validation examples of the text task whose exact window and answer also occur in training."""
    from ..discovery import engine_train as ET
    X, y, k = ET.data("text")
    p = np.random.default_rng(1).permutation(len(X))
    n = int(0.6 * len(X))
    tr = {(tuple(a), int(b)) for a, b in zip(X[p[:n]], y[p[:n]])}
    va = [(tuple(a), int(b)) for a, b in zip(X[p[n:int(0.8 * len(X))]], y[p[n:int(0.8 * len(X))]])]
    ids = ET.text_ids()
    from . import ml
    A = ml.Task("confirm", 0, "review", source="text", arch="attention")
    a, b = [tuple(q) for q in A.X[0].numpy()], [tuple(q) for q in A.X[1].numpy()]
    return {"old: validation examples also in training": round(float(np.mean([v in tr for v in va])), 4), "characters": len(ids), "windows drawn": len(X), "standardised before splitting": True, "new: exact windows shared": float(np.mean([q in set(a) for q in b])),
            "new: windows between the parts": int(A.parts[1].min() - A.parts[0].max())}


def cost_of_batch():
    """§44: the first cycle's trainer computes the largest batch whatever batch is chosen."""
    from ..discovery import engine_train as ET
    s = inspect.getsource(ET)
    return {"BMAX": getattr(ET, "BMAX", None), "lines": [l.strip()[:160] for l in s.splitlines() if "BMAX" in l][:6]}


def rsi_seeds():
    """§53 B: do the same two candidates get the same training seed when they are asked for in the other order?"""
    from ..discovery import pool, rsi
    seen, keep = [], pool.pmap
    pool.pmap = lambda f, a, **k: [seen.append([(x[0][1]["name"], x[0][3]) for x in a]) or None for _ in (0,)] and [(True, None) for _ in a]
    v = rsi.valid
    rsi.valid = lambda p: True
    c = rsi.cost
    rsi.cost = lambda p: 1.0
    try:
        for o in (("a", "b"), ("b", "a")):
            b = rsi.Bench(seed=1)
            b.run_mixed([((None, {"name": q}, 10, None), {}) for q in o])
    finally:
        pool.pmap, rsi.valid, rsi.cost = keep, v, c
    x, y = dict(seen[0]), dict(seen[1])
    return {"seed of candidate a when asked first / second": [x["a"], y["a"]], "depends on order": x["a"] != y["a"]}


def optimizer():
    """§53 F: is one long training the same as two halves? The first cycle rebuilt AdamW, warmup and schedule at every rung."""
    import torch

    from ..discovery import rsi
    torch.manual_seed(0)
    X, y = torch.randn(64, 5), torch.randn(64, 1)

    def run(parts, carry):
        torch.manual_seed(1)
        w = torch.nn.Linear(5, 1)
        opt, t = torch.optim.AdamW(w.parameters(), lr=0.05), 0
        for n in parts:
            if not carry:
                opt = torch.optim.AdamW(w.parameters(), lr=0.05)
            for _ in range(n):
                opt.zero_grad()
                ((w(X) - y) ** 2).mean().backward()
                opt.step()
                t += 1
        return w.weight.detach().clone()
    a = run((20,), True)
    s = inspect.getsource(rsi._train) + inspect.getsource(rsi.N.train)
    return {"trainer builds a new optimizer on every call": "torch.optim.AdamW(" in s and "state_dict" not in inspect.getsource(rsi._train), "warmup restarts": "warmup=20" in s, "difference one piece / two pieces with carried state": float((run((10, 10), True) - a).abs().max()),
            "difference one piece / two pieces with new optimizer": float((run((10, 10), False) - a).abs().max())}


def no_ops():
    """§53 A, C, E in the recorded lineages: edits whose program is the parent's own, the gain they were credited with, whether one was chosen, and edits of one round that lead to the same program."""
    import json
    L = json.load(open(os.path.join(OLD, "tables/lineage.json")))
    n = {"edits measured": 0, "no-ops": 0, "no-ops with positive gain": 0, "no-ops chosen": 0, "no-ops accepted as progress": 0, "same program measured again in the round": 0}
    G, names = [], {}
    for l in L:
        for q in l["rounds"]:
            C = q["learner"]["children"]
            p0, seen = C[0]["program"], []
            for i, c in enumerate(C[1:], 1):
                n["edits measured"] += 1
                if c["program"] == p0:
                    n["no-ops"] += 1
                    n["no-ops with positive gain"] += c.get("gain", 0) > 0
                    n["no-ops chosen"] += q["learner"].get("chosen") == i
                    n["no-ops accepted as progress"] += bool(q["learner"].get("chosen") == i and q["learner"].get("accepted"))
                    G.append(round(c.get("gain", 0), 4))
                    for e in c["edit"]:
                        names[e] = names.get(e, 0) + 1
                elif c["program"] in seen:
                    n["same program measured again in the round"] += 1
                seen.append(c["program"])
    return {"lineages": len(L), **n, "gains credited to no-ops": G, "which": names}
