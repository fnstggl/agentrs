"""E4 (part): research decisions on recorded training runs (LCBench). Frozen protocol: results/swm3/efficiency/PROTOCOL.md.

    python e4_lcbench.py train                 # learned policies on nested prefixes of training datasets (3 orders), both splits
    python e4_lcbench.py select                # strongest fixed method on training datasets (leave-one-dataset-out portfolios)
    python e4_lcbench.py run --split datasets  # every method on the 15 evaluation datasets
    python e4_lcbench.py run --split configs   # the same with configurations held out as well
    python e4_lcbench.py report

On a dataset the learner may start a recorded configuration (trains to epoch 1), continue a started one to the next rung (1, 3, 9, 27, 51) or stop.
It sees training and validation measurements only up to the epoch reached; test values and later epochs stay hidden. It is charged the
recorded runtime of every block. The selected model is the (configuration, epoch) with the best observed validation accuracy; it is scored by its
hidden test accuracy at that epoch. LCBench: Zimmer et al. 2021 (figshare project 74151). Raw data stays under /home/user/carc/lcbench.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import effcommon as C                                                                       # noqa: F401

import numpy as np

from effcommon import RAW, RES, boot, run_jobs

LC, OUT = Path("/home/user/carc/lcbench/npz"), RAW / "e4"
RUNGS, UNITS, ORDERS, PREFIXES, REPS = (1, 3, 9, 27, 51), (0.25, 0.5, 1, 2, 4, 8, 16), 3, (1, 4, 8, 16), 5
FIXED = ("portfolio", "halving", "portfolio+halving")
FEATS = ("curves", "curves+grad", "curves+shuffled grad", "curves+masked grad")
_G: dict = {}


def data():
    if "names" not in _G:
        names = sorted(p.stem for p in LC.glob("*.npz"))
        for nm in names:
            a = np.load(LC / f"{nm}.npz")
            M = list(a["metrics"])
            c = a["curves"]
            col = lambda k: c[:, :, M.index(k)].astype(np.float64)
            g = {"val": col("Train/val_accuracy"), "test": col("Train/test_result"), "time": col("time"), "tr": col("Train/train_accuracy"),
                 "vce": col("Train/val_cross_entropy"), "tce": col("Train/train_cross_entropy"), "loss": col("Train/loss")}
            G = np.stack([col(f"Train/gradient_{s}") for s in ("norm", "mean", "std", "max", "q10", "q90")]
                         + [col(f"Train/layer_wise_gradient_std_layer_{l}") for l in range(4)], 2)
            g["grad"] = np.log10(np.abs(np.nan_to_num(G)) + 1e-10)
            g["grad_shuf"] = g["grad"][np.random.default_rng([3, len(nm)]).permutation(2000)]       # control: summaries of other configurations
            g["U"] = float(np.median(g["time"][:, 51]))
            _G[nm] = g
        hp = np.load(LC / f"{names[0]}.npz")["hp"]
        f = np.stack([np.log2(hp[:, 0]), np.log10(hp[:, 1]), hp[:, 2], np.log10(hp[:, 3]), hp[:, 4], np.log2(hp[:, 5]), hp[:, 6]], 1)
        _G["hpf"] = (f - f.mean(0)) / f.std(0)
        perm = np.random.default_rng(2026122501).permutation(len(names))
        _G["training"], _G["evaluation"] = [names[i] for i in perm[:20]], [names[i] for i in perm[20:]]
        cp = np.random.default_rng(2026122502).permutation(2000)
        _G["cfg_train"], _G["cfg_test"] = np.sort(cp[:1000]), np.sort(cp[1000:])
        _G["names"] = names
    return _G


def order_of(o: int) -> list:
    tr = data()["training"]
    return [tr[i] for i in np.random.default_rng([2026122503, o]).permutation(len(tr))]


def allowed(split: str, role: str) -> np.ndarray:
    d = data()
    if split == "configs":
        return d["cfg_train"] if role == "train" else d["cfg_test"]
    return np.arange(2000)


# ------------------------------------------------------------------------------------------------ portfolio (existing knowledge)


def portfolio_scores(pri: list, split: str) -> np.ndarray:
    """Mean percentile rank of final validation accuracy on the prior datasets; with held-out configurations, a ridge model of hyperparameters
    fitted on the training half predicts it for configurations never seen."""
    if not pri:
        return np.zeros(2000)
    key = ("pf", tuple(sorted(pri)), split)
    if key not in _G:
        d = data()
        R = []
        for p in pri:
            f = d[p]["val"][:, 51]
            R.append(np.argsort(np.argsort(f)) / 1999.0)
        m = np.mean(R, 0)
        if split == "configs":
            tr = d["cfg_train"]
            X = np.concatenate([d["hpf"], d["hpf"] ** 2, np.ones((2000, 1))], 1)
            w = np.linalg.solve(X[tr].T @ X[tr] + 1.0 * np.eye(X.shape[1]), X[tr].T @ m[tr])
            m = X @ w
        _G[key] = m
    return _G[key]


# ------------------------------------------------------------------------------------------------ an episode


class Ep:
    def __init__(self, name: str, split: str):
        self.name, self.g = name, data()[name]
        self.cfgs = allowed(split, "test")
        self.best_test = float(self.g["test"][self.cfgs, 51].max())
        self.at, self.cost, self.sel, self.log, self.first = {}, 0.0, None, [], None
        self.cap = UNITS[-1] * self.g["U"]

    def train(self, c: int, e: int):
        """Train c from where it stands to epoch e; every epoch is revealed (and selectable) as it completes."""
        c = int(c)
        e0 = self.at.get(c, 0)
        if e <= e0:
            return
        if self.first is None:
            self.first = c
        for t in range(e0 + 1, e + 1):
            self.cost += self.g["time"][c, t] - self.g["time"][c, t - 1]
            v = self.g["val"][c, t]
            if self.sel is None or v > self.g["val"][self.sel[0], self.sel[1]]:
                self.sel = (c, t)
            self.log.append((self.cost, self.sel))
        self.at[c] = e

    def done(self) -> bool:
        return self.cost >= self.cap

    def result(self) -> dict:
        g, out = self.g, []
        for u in UNITS:
            s = None
            for cost, sel in self.log:
                if cost <= u * g["U"]:
                    s = sel
            if s is None:                                                      # nothing observed yet: the first configuration, untrained
                s = (self.first if self.first is not None else int(self.cfgs[0]), 0)
                out.append({"test regret": round(self.best_test - float(g["test"][s]), 3), "val regret": None})
            else:
                out.append({"test regret": round(self.best_test - float(g["test"][s]), 3),
                            "val regret": round(float(g["val"][self.cfgs, 51].max() - g["val"][s]), 3)})
        return {"at": out, "area": round(float(np.mean([o["test regret"] for o in out])), 4), "blocks": len(self.log)}


def next_rung(e: int) -> int:
    return next(r for r in RUNGS if r > e)


def run_fixed(ep: Ep, method: str, order: np.ndarray, rng):
    it = iter(order)
    if method == "portfolio":
        while not ep.done():
            ep.train(next(it), 51)
        return
    while not ep.done():                                                      # successive halving, 81 configurations per bracket, keep a third
        live = [int(c) for c, _ in zip(it, range(81))]
        if not live:
            return
        for i, r in enumerate(RUNGS):
            for c in live:
                ep.train(c, r)
                if ep.done():
                    return
            if i == len(RUNGS) - 1:
                break
            v = ep.g["val"][live, r]
            live = [live[j] for j in np.argsort(-v, kind="stable")[:max(1, len(live) // 3)]]


# ------------------------------------------------------------------------------------------------ learned policy


def act_features(g: dict, c: int, e: int, best: float, prior: float, fs: str) -> np.ndarray:
    """Features of the block that takes configuration c from epoch e to the next rung (e = 0: start it)."""
    if e == 0:
        base = [1.0, prior, 0, 0, 0, 0, 0, 0, best / 100]
        gf = [0.0] * 10
    else:
        prev = max([r for r in RUNGS if r < e] + [0])
        v = g["val"][c]
        base = [0.0, prior, v[e] / 100, (v[e] - v[prev]) / 100, (best - v[e]) / 100, np.log(e), (g["tr"][c, e] - v[e]) / 100,
                np.log10(g["vce"][c, e] + 1e-6), best / 100]
        if fs == "curves+grad":
            gf = list(g["grad"][c, e])
        elif fs == "curves+shuffled grad":
            gf = list(g["grad_shuf"][c, e])
        else:
            gf = [0.0] * 10
    return np.array(base + (gf if fs != "curves" else []), float)


def _poly(F):
    i, j = np.triu_indices(F.shape[1])
    return np.concatenate([F, F[:, i] * F[:, j]], 1)


class Policy:
    def __init__(self, w=None, mu=None, sd=None, fs="curves"):
        self.w, self.mu, self.sd, self.fs = w, mu, sd, fs

    def benefit(self, F: np.ndarray) -> np.ndarray:
        if self.w is None:                                                     # untrained default: continue the best started configuration
            return np.where(F[:, 0] > 0, 0.0, F[:, 2] + 1.0)
        return ((_poly(F) - self.mu) / self.sd) @ self.w


PREV = {1: 0, 3: 1, 9: 3, 27: 9, 51: 27}
NEXT = {0: 1, 1: 3, 3: 9, 9: 27, 27: 51}


def batch_features(g: dict, C: np.ndarray, Ep_: np.ndarray, best: float, pf: np.ndarray, fs: str) -> np.ndarray:
    """act_features for many started configurations at once (same definitions)."""
    v = g["val"]
    pv = np.array([PREV[e] for e in Ep_])
    ve = v[C, Ep_]
    base = np.stack([np.zeros(len(C)), pf[C], ve / 100, (ve - v[C, pv]) / 100, (best - ve) / 100, np.log(Ep_), (g["tr"][C, Ep_] - ve) / 100,
                     np.log10(g["vce"][C, Ep_] + 1e-6), np.full(len(C), best / 100)], 1)
    if fs == "curves":
        return base
    if fs == "curves+grad":
        gf = g["grad"][C, Ep_]
    elif fs == "curves+shuffled grad":
        gf = g["grad_shuf"][C, Ep_]
    else:
        gf = np.zeros((len(C), 10))
    return np.concatenate([base, gf], 1)


def candidates(ep: Ep, nxt: int | None, pf: np.ndarray, fs: str):
    best = float(ep.g["val"][ep.sel]) if ep.sel else 0.0
    live = [(c, e) for c, e in ep.at.items() if e < 51]
    acts, F, dt = [], [], []
    if live:
        C = np.array([c for c, _ in live])
        E_ = np.array([e for _, e in live])
        R_ = np.array([NEXT[e] for e in E_])
        acts = [(int(c), int(r)) for c, r in zip(C, R_)]
        F = [batch_features(ep.g, C, E_, best, pf, fs)]
        dt = [ep.g["time"][C, R_] - ep.g["time"][C, E_]]
    if nxt is not None:
        acts.append((int(nxt), 1))
        F.append(act_features(ep.g, nxt, 0, best, pf[nxt], fs)[None])
        dt.append(np.array([ep.g["time"][nxt, 1] - ep.g["time"][nxt, 0]]))
    if not acts:
        return [], np.zeros((0, 1)), np.zeros(0), best
    return acts, np.concatenate(F), np.maximum(np.concatenate(dt), 1e-3), best


def run_policy(ep: Ep, pol: Policy, order: np.ndarray, pf: np.ndarray):
    it = iter(order)
    nxt = next(it, None)
    while not ep.done():
        acts, F, dt, _ = candidates(ep, nxt, pf, pol.fs)
        if not acts:
            return
        b = pol.benefit(F)
        i = int(np.argmax(b / dt)) if pol.w is not None else int(np.argmax(b))
        c, r = acts[i]
        ep.train(c, r)
        if nxt is not None and c == nxt:
            nxt = next(it, None)


def _train_rows(j):
    """Branch every candidate block from states reached by fixed methods on one training dataset; realised benefit = rise of the best
    observed validation accuracy from that block."""
    nm, split, fs, pri = j["name"], j["split"], j["feats"], j["pri"]
    pf = portfolio_scores(pri, split)
    cf = allowed(split, "train")
    rows, branches = [], 0
    for rep in range(12):
        rng = np.random.default_rng([rep, len(nm), 5])
        ep = Ep(nm, split)
        ep.cfgs = cf
        order = cf[np.argsort(-pf[cf], kind="stable")] if rep % 2 == 0 else rng.permutation(cf)
        stop_at = ep.cap * float(rng.choice([0.02, 0.1, 0.3, 1.0]))
        it = iter(order)
        nxt = next(it)
        while ep.cost < stop_at:
            acts, F, dt, best = candidates(ep, nxt, pf, fs)
            gains = [max(0.0, ep.g["val"][c, r] - best) / 100 for c, r in acts]
            branches += len(acts)
            k = rng.choice(len(acts), min(16, len(acts)), replace=False)
            rows += [(F[i], gains[i]) for i in k]
            i = int(rng.integers(len(acts))) if rng.random() < 0.3 else int(np.argmax([F[q][2] if F[q][0] == 0 else -1 for q in range(len(acts))]))
            c, r = acts[i]
            ep.train(c, r)
            if c == nxt:
                nxt = next(it, None)
                if nxt is None:
                    break
    return {"F": np.array([f for f, _ in rows]).round(5).tolist(), "g": [round(x, 6) for _, x in rows], "branches": branches}


def train(a):
    d = data()
    jobs = []
    for split in ("datasets", "configs"):
        for fs in FEATS:
            for k in PREFIXES + (20,):
                for o in range(ORDERS if k < 20 else 1):
                    pri = order_of(o)[:k]
                    for nm in pri:
                        jobs.append({"name": nm, "split": split, "feats": fs, "k": k, "order": o, "pri": [p for p in pri if p != nm]})
    R = run_jobs(OUT / "train_rows.jsonl", jobs, _train_rows, a.workers)
    pols, info = {}, {}
    by = {}
    for r in R:
        by.setdefault((r["split"], r["feats"], r["k"], r["order"]), []).append(r)
    for key, rs in sorted(by.items()):
        F = np.concatenate([np.array(r["F"]) for r in rs if r["F"]])
        g = np.concatenate([np.array(r["g"]) for r in rs if r["F"]])
        P = _poly(F)
        mu, sd = P.mean(0), P.std(0) + 1e-9
        Z = (P - mu) / sd
        w = np.linalg.solve(Z.T @ Z + 3.0 * np.eye(Z.shape[1]), Z.T @ (g - g.mean()))
        pols["|".join(map(str, key))] = {"w": w, "mu": mu, "sd": sd}
        info["|".join(map(str, key))] = {"rows": len(g), "branches": int(sum(r["branches"] for r in rs)), "fit correlation": round(float(np.corrcoef(Z @ w, g)[0, 1]), 3)}
    with (OUT / "policies.pkl").open("wb") as h:
        pickle.dump(pols, h)
    (RES / "e4_policies.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in list(info.items())[:8]}, indent=1))


def policy(split, fs, k, o) -> Policy:
    if k == 0:
        return Policy(fs=fs)
    if "pols" not in _G:
        with (OUT / "policies.pkl").open("rb") as h:
            _G["pols"] = pickle.load(h)
    p = _G["pols"][f"{split}|{fs}|{k}|{o}"]
    return Policy(p["w"], p["mu"], p["sd"], fs)


# ------------------------------------------------------------------------------------------------ runs


def episode(j: dict) -> dict:
    nm, split, m, k, o, rep = j["name"], j["split"], j["method"], j["k"], j["order"], j["rep"]
    pri = (order_of(o)[:k] if k < 20 else list(data()["training"])) if k else []
    pf = portfolio_scores(pri, split)
    ep = Ep(nm, split)
    rng = np.random.default_rng([rep, k, o, sum(map(ord, m)), sum(map(ord, nm))])
    cf = ep.cfgs
    order = cf[np.argsort(-pf[cf] + 1e-9 * rng.random(len(cf)), kind="stable")] if (pri and m != "halving") else rng.permutation(cf)
    t0 = time.process_time()
    if m in FIXED:
        run_fixed(ep, "portfolio" if m == "portfolio" else "halving", order, rng)
    else:
        run_policy(ep, policy(split, m.split(":", 1)[1], k, o), order, pf)
    r = ep.result()
    r["selector cpu"] = round(time.process_time() - t0, 3)
    return r


def _ep_loo(j):
    d = data()
    nm = j["name"]
    pri = [p for p in d["training"] if p != nm]
    pf = portfolio_scores(pri, "datasets")
    ep = Ep(nm, "datasets")
    rng = np.random.default_rng([j["rep"], sum(map(ord, j["method"])), sum(map(ord, nm))])
    order = np.argsort(-pf + 1e-9 * rng.random(2000), kind="stable") if j["method"] != "halving" else rng.permutation(2000)
    run_fixed(ep, "portfolio" if j["method"] == "portfolio" else "halving", order, rng)
    return ep.result()


def select(a):
    """Strongest fixed method on the 20 training datasets, portfolio from the other 19 (leave one dataset out)."""
    d = data()
    jobs = [{"name": nm, "split": "datasets", "method": m, "k": 19, "order": 0, "rep": r} for nm in d["training"] for m in FIXED for r in range(REPS)]

    R = run_jobs(OUT / "select.jsonl", jobs, _ep_loo, a.workers)
    res = {}
    for m in FIXED:
        v = {}
        for r in R:
            if r["method"] == m:
                v.setdefault(r["name"], []).append(r["area"])
        res[m] = boot({n: float(np.mean(x)) for n, x in v.items()}, {n: n for n in v})
    best = min(res, key=lambda m: res[m][0])
    out = {"rule": "lowest mean test-regret area on training datasets, leave-one-dataset-out portfolios", "areas": res, "strongest fixed method": best}
    print(json.dumps(out, indent=1))
    (RES / "e4_selection.json").write_text(json.dumps(out, indent=1))


def runs(a):
    d = data()
    jobs = []
    for nm in d["evaluation"]:
        for r in range(REPS):
            jobs.append({"name": nm, "split": a.split, "method": "halving", "k": 0, "order": 0, "rep": r})
            jobs += [{"name": nm, "split": a.split, "method": f"policy:{fs}", "k": 0, "order": 0, "rep": r} for fs in ("curves",)]
            for k in PREFIXES + (20,):
                for o in range(ORDERS if k < 20 else 1):
                    for m in ("portfolio", "portfolio+halving") + tuple(f"policy:{fs}" for fs in FEATS):
                        jobs.append({"name": nm, "split": a.split, "method": m, "k": k, "order": o, "rep": r})
    run_jobs(OUT / f"runs_{a.split}.jsonl", jobs, episode, a.workers)


def report(a):
    out = {}
    sel = json.loads((RES / "e4_selection.json").read_text())["strongest fixed method"]
    for split in ("datasets", "configs"):
        f = OUT / f"runs_{split}.jsonl"
        if not f.exists():
            continue
        R = [json.loads(l) for l in f.open()]
        by = {}
        for r in R:
            by.setdefault((r["method"], r["k"], r["order"]), {}).setdefault(r["name"], []).append(r)
        mean_area = lambda key: {n: float(np.mean([x["area"] for x in rs])) for n, rs in by.get(key, {}).items()}

        def over_orders(m, k):
            ks = [key for key in by if key[0] == m and key[1] == k]
            v = {}
            for key in ks:
                for n, x in mean_area(key).items():
                    v.setdefault(n, []).append(x)
            return {n: float(np.mean(x)) for n, x in v.items()}, ks

        def con(a_, b_):
            v = {n: a_[n] - b_[n] for n in a_ if n in b_}
            return boot(v, {n: n for n in v})
        res = {"datasets": len({r["name"] for r in R}), "areas": {}}
        for m in sorted({key[0] for key in by}):
            for k in sorted({key[1] for key in by if key[0] == m}):
                v, _ = over_orders(m, k)
                res["areas"][f"{m} k={k}"] = boot(v, {n: n for n in v})
        c = res["contrasts (test-regret area, accuracy points; negative = better)"] = {}
        hv, _ = over_orders("halving", 0)
        pfa, _ = over_orders("portfolio", 20)
        pfh, _ = over_orders("portfolio+halving", 20)
        c["L1 portfolio (k=all) - halving"] = con(pfa, hv)
        c["L1 portfolio with halving (k=all) - halving"] = con(pfh, hv)
        strongest = {"portfolio": pfa, "halving": hv, "portfolio+halving": pfh}[sel]
        for fs in FEATS:
            pv, _ = over_orders(f"policy:{fs}", 20)
            c[f"L2 learned policy ({fs}, k=all) - strongest fixed ({sel})"] = con(pv, strongest)
        cv, _ = over_orders("policy:curves", 20)
        for fs in FEATS[1:]:
            pv, _ = over_orders(f"policy:{fs}", 20)
            c[f"L3 {fs} - curves (k=all)"] = con(pv, cv)
        for k in PREFIXES:
            pv, ks = over_orders("policy:curves", k)
            c[f"L4 policy (curves) k=all - k={k} (mean of {len(ks)} orders)"] = con(cv, pv)
            c[f"L4 order spread k={k}"] = [boot(mean_area(key), {n: n for n in mean_area(key)})[0] for key in sorted(ks)]
            pk, _ = over_orders("portfolio", k)
            c[f"K portfolio k={k} - halving"] = con(pk, hv)
        p0, _ = over_orders("policy:curves", 0)
        c["L4 policy (curves) k=all - untrained default (k=0)"] = con(cv, p0)
        res["selector cpu seconds per episode"] = {m: round(float(np.mean([r["selector cpu"] for r in R if r["method"] == m])), 3) for m in sorted({r["method"] for r in R})}
        res["test regret by budget (U = median full run), k=all or k=0"] = {
            f"{m} k={k}": [round(float(np.mean([x["at"][i]["test regret"] for rs in by[(m, k, 0)].values() for x in rs])), 3) for i in range(len(UNITS))]
            for (m, k, o) in sorted(by) if o == 0 and k in (0, 20)}
        out[split] = res
    print(json.dumps(out, indent=1))
    (RES / "e4_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "select", "run", "report"))
    ap.add_argument("--split", default="datasets")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"train": train, "select": select, "run": runs, "report": report}[a.cmd](a)
