"""Numerical checks for THEOREMS.md H-T2 (immutable compositional libraries: error cascade and safe re-binding).

  taskset -c 49 /workspace/venvs/clr/bin/python dni/teams/H/cascade_check.py synth     # boolean DAG + injective chain
  taskset -c 49 ... cascade_check.py rebind    # re-binding: correction / compensation / archive refit / versioning
  taskset -c 49 ... cascade_check.py crl       # the bound on I2's CRL learner state (K = 64, world seed 0)

Pure numpy (+ I2's code, imported read-only, for `crl`)."""
from __future__ import annotations

import json
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs")


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote", name)


def idx_of(cols):
    i = np.zeros(len(cols[0]), np.int64)
    for c in cols:
        i = i * 2 + c.astype(np.int64)
    return i


def rand_table(k, rng):
    while True:
        t = rng.integers(0, 2, 2 ** k).astype(np.uint8)
        if 0 < t.sum() < 2 ** k and all(not np.array_equal(t[np.arange(2 ** k)], t[np.arange(2 ** k) ^ (1 << b)])
                                        for b in range(k)):
            return t


class World:
    """True boolean DAG: n_in raw bits, levels of units with fan-in 2-3 drawn from the previous two levels."""
    def __init__(self, n_in=24, levels=(8, 8, 8, 8, 8, 8), seed=0):
        rng = np.random.default_rng(seed)
        self.n_in, self.units, lv = n_in, [], [list(range(n_in))]
        for L, n in enumerate(levels, 1):
            cur = []
            pool = lv[-1] + (lv[-2] if len(lv) > 1 else [])
            for _ in range(n):
                k = 3 if rng.random() < 0.4 else 2
                par = tuple(int(p) for p in rng.choice(pool, k, replace=False))
                self.units.append({"par": par, "tab": rand_table(k, rng), "level": L})
                cur.append(n_in + len(self.units) - 1)
            lv.append(cur)

    def values(self, X, tabs=None):
        cols = [X[:, i] for i in range(self.n_in)]
        for j, u in enumerate(self.units):
            t = u["tab"] if tabs is None else tabs[j]
            cols.append(t[idx_of([cols[p] for p in u["par"]])])
        return cols

    def closure(self, j):
        seen, st = set(), [self.n_in + j]
        while st:
            p = st.pop()
            if p < self.n_in or p in seen:
                continue
            seen.add(p)
            st.extend(self.units[p - self.n_in]["par"])
        return sorted(q - self.n_in for q in seen)


def fit_tables(W, X, Y, mode, rng, eta):
    """Majority-vote table per unit from K examples with label noise eta. mode 'oracle': fitted on TRUE parent values;
    'own': fitted on the learner's own (already learned) parent values, as CRL / EGL do."""
    noisy = [y ^ (rng.random(len(y)) < eta).astype(np.uint8) for y in Y[W.n_in:]]
    tabs, cols = [], [X[:, i] for i in range(W.n_in)]
    for j, u in enumerate(W.units):
        src = Y if mode == "oracle" else cols
        ix = idx_of([src[p] for p in u["par"]])
        k = len(u["par"])
        n1 = np.bincount(ix, weights=noisy[j], minlength=2 ** k)
        n = np.bincount(ix, minlength=2 ** k)
        t = np.where(n > 0, (2 * n1 > n).astype(np.uint8), rng.integers(0, 2, 2 ** k).astype(np.uint8))
        tabs.append(t.astype(np.uint8))
        cols.append(t[idx_of([cols[p] for p in u["par"]])])
    return tabs


def own_errors(W, tabs, Ytrue):
    """e_w = P(T_w(true parents) != true value) for every unit (the per-unit term of the cascade bound)."""
    return np.array([float((t[idx_of([Ytrue[p] for p in u["par"]])] != Ytrue[W.n_in + j]).mean())
                     for j, (u, t) in enumerate(zip(W.units, tabs))])


def synth():
    res = {"dag": [], "chain": [], "shift": []}
    for seed in range(5):
        W = World(seed=seed)
        rng = np.random.default_rng(100 + seed)
        Xte = rng.integers(0, 2, (20000, W.n_in)).astype(np.uint8)
        Yte = W.values(Xte)
        for K in (12, 32, 64, 256):
            for mode in ("oracle", "own"):
                Xtr = rng.integers(0, 2, (K, W.n_in)).astype(np.uint8)
                tabs = fit_tables(W, Xtr, W.values(Xtr), mode, rng, eta=0.05)
                V = W.values(Xte, tabs)
                e = own_errors(W, tabs, Yte)
                E = np.array([float((V[W.n_in + j] != Yte[W.n_in + j]).mean()) for j in range(len(W.units))])
                bnd = np.array([e[W.closure(j)].sum() for j in range(len(W.units))])
                ind = np.array([1 - np.prod(1 - e[W.closure(j)]) for j in range(len(W.units))])
                lev = np.array([u["level"] for u in W.units])
                res["dag"].append({"seed": seed, "K": K, "mode": mode, "violations": int((E > bnd + 1e-12).sum()),
                                   "by_level": {int(L): {"E": float(E[lev == L].mean()), "bound": float(np.minimum(bnd[lev == L], 1).mean()),
                                                         "indep": float(ind[lev == L].mean()), "own": float(e[lev == L].mean()),
                                                         "closure": float(np.mean([len(W.closure(j)) for j in np.flatnonzero(lev == L)]))}
                                                for L in sorted(set(lev))}})
                # interface-law shift: Bernoulli(0.75) inputs; check e_w(mu') <= e_w(mu) + TV(parent-pattern laws)
                if K == 64:
                    Xs = (rng.random((20000, W.n_in)) < 0.75).astype(np.uint8)
                    Ys = W.values(Xs)
                    es = own_errors(W, tabs, Ys)
                    tvs = []
                    for u in W.units:
                        k = len(u["par"])
                        p = np.bincount(idx_of([Yte[q] for q in u["par"]]), minlength=2 ** k) / len(Xte)
                        q = np.bincount(idx_of([Ys[q2] for q2 in u["par"]]), minlength=2 ** k) / len(Xs)
                        tvs.append(0.5 * np.abs(p - q).sum())
                    tvs = np.array(tvs)
                    res["shift"].append({"seed": seed, "mode": mode, "max_violation": float((es - e - tvs).max()),
                                         "mean_e": float(e.mean()), "mean_e_shift": float(es.mean()),
                                         "mean_tv": float(tvs.mean())})
    # injective chain: D random permutations of Z_q; each learned stage wrong on a random fraction of symbols
    rng = np.random.default_rng(7)
    q = 64
    for D in (2, 4, 8, 16):
        for ebar in (0.02, 0.05, 0.1):
            Es, B, I = [], [], []
            for rep in range(200):
                g = [rng.permutation(q) for _ in range(D)]
                m = []
                for k in range(D):
                    mk = g[k].copy()
                    bad = rng.random(q) < ebar
                    mk[bad] = (g[k][bad] + 1 + rng.integers(0, q - 1, bad.sum())) % q     # wrong output, still a symbol
                    m.append(mk)
                z, zt = np.arange(q), np.arange(q)
                for k in range(D):
                    z, zt = m[k][z], g[k][zt]
                e = [float((m[k] != g[k]).mean()) for k in range(D)]                   # uniform interface law at every stage
                Es.append(float((z != zt).mean())); B.append(sum(e)); I.append(1 - np.prod(1 - np.array(e)))
            res["chain"].append({"D": D, "e": ebar, "E": float(np.mean(Es)), "bound": float(np.mean(B)),
                                 "indep": float(np.mean(I)), "max_violation": float(np.max(np.array(Es) - np.array(B)))})
    for r in res["dag"]:
        if r["K"] in (12,):
            print(r["seed"], r["mode"], "viol", r["violations"],
                  {L: (round(v["E"], 3), round(v["bound"], 3), round(v["indep"], 3)) for L, v in r["by_level"].items()})
    for r in res["chain"]:
        print("chain", r)
    for r in res["shift"]:
        print("shift", r)
    dump("t2_synth.json", res)


# ---------------------------------------------------------------------------------------------------------------
def rebind():
    rng = np.random.default_rng(11)
    out = {}
    N = 4096
    X = rng.integers(0, 2, (N, 3)).astype(np.uint8)
    cu = X[:, 0] ^ X[:, 1]                    # parent target: XOR
    cv = (cu & X[:, 2]).astype(np.uint8)       # child target: AND(parent, x2)
    # (1) consistent inversion: the frozen parent computes NOT XOR; the child's table fitted on its OWN parent value
    u_bad = 1 - cu
    Tv = np.zeros(4, np.uint8)
    ix = idx_of([u_bad, X[:, 2]])
    for c in range(4):
        sel = ix == c
        Tv[c] = int(cv[sel].mean() > 0.5) if sel.any() else 0
    v_old = Tv[ix]
    v_rebound = Tv[idx_of([cu, X[:, 2]])]        # parent superseded by the CORRECT unit, child table kept
    out["inversion"] = {"parent_err_old": float((u_bad != cu).mean()), "child_err_old": float((v_old != cv).mean()),
                        "child_err_after_naive_rebind": float((v_rebound != cv).mean())}
    # (2) partial systematic error on one parent cell, child fitted on own parent (compensation) vs true parent
    for gate in ("and", "xor", "or"):
        cvg = {"and": cu & X[:, 2], "xor": cu ^ X[:, 2], "or": cu | X[:, 2]}[gate].astype(np.uint8)
        u_part = cu.copy()
        cell = (X[:, 0] == 1) & (X[:, 1] == 0)       # 1 of 4 parent cells flipped -> parent error 0.25
        u_part[cell] = 1 - u_part[cell]
        row = {}
        for fit in ("own_parent", "true_parent"):
            src = u_part if fit == "own_parent" else cu
            ixf = idx_of([src, X[:, 2]])
            T = np.array([int(cvg[ixf == c].mean() > 0.5) if (ixf == c).any() else 0 for c in range(4)], np.uint8)
            e_old = float((T[idx_of([u_part, X[:, 2]])] != cvg).mean())
            e_new = float((T[idx_of([cu, X[:, 2]])] != cvg).mean())
            row[fit] = {"child_table": T.tolist(), "child_err_old": e_old, "child_err_after_rebind": e_new,
                        "own_error_e_v": float((T[idx_of([cu, X[:, 2]])] != cvg).mean())}
        # exact refit after re-binding needs the joint (x0,x1,x2,y) data (latent archive of the frozen inputs)
        ixr = idx_of([cu, X[:, 2]])
        Tr = np.array([int(cvg[ixr == c].mean() > 0.5) for c in range(4)], np.uint8)
        row["refit_with_archive_err"] = float((Tr[ixr] != cvg).mean())
        out[f"partial_{gate}"] = row
    # (3) non-identifiability of the re-fit from the child's stored cell counts: two histories, identical counts over
    #     (old parent value, x2, y), different counts over (new parent value, x2, y)
    #     history A: x=(1,0,1) y=1 and x=(0,0,1) y=0 ; history B: x=(1,0,1) y=0 and x=(0,0,1) y=1.
    #     old parent (flipped on cell x0=1,x1=0) gives u=0 for x=(1,0,.) and u=0 for x=(0,0,.): same cell (u=0,x2=1).
    def counts(xs, ys, upar):
        c = {}
        for x, y in zip(xs, ys):
            key = (int(upar(x)), int(x[2]), int(y))
            c[key] = c.get(key, 0) + 1
        return c
    xs = [(1, 0, 1), (0, 0, 1)]
    u_old_f = lambda x: (x[0] ^ x[1]) ^ (1 if (x[0] == 1 and x[1] == 0) else 0)
    u_new_f = lambda x: x[0] ^ x[1]
    cA_old, cB_old = counts(xs, [1, 0], u_old_f), counts(xs, [0, 1], u_old_f)
    cA_new, cB_new = counts(xs, [1, 0], u_new_f), counts(xs, [0, 1], u_new_f)
    out["nonidentifiable"] = {"old_counts_equal": cA_old == cB_old, "new_counts_differ": cA_new != cB_new,
                              "A_new": str(cA_new), "B_new": str(cB_new)}
    # (4) random worlds: supersede every level-2 unit by its correct version and re-bind dependents naively
    stats = []
    for seed, Ktr in [(s_, k_) for k_ in (12, 48) for s_ in range(10)]:
        W = World(seed=seed)
        r2 = np.random.default_rng(500 + seed)
        Xte = r2.integers(0, 2, (20000, W.n_in)).astype(np.uint8)
        Yte = W.values(Xte)
        Xtr = r2.integers(0, 2, (Ktr, W.n_in)).astype(np.uint8)
        tabs = fit_tables(W, Xtr, W.values(Xtr), "own", r2, eta=0.05)
        V = W.values(Xte, tabs)
        E0 = np.array([float((V[W.n_in + j] != Yte[W.n_in + j]).mean()) for j in range(len(W.units))])
        lev = np.array([u["level"] for u in W.units])
        new = [t.copy() for t in tabs]
        for j in np.flatnonzero(lev == 2):
            new[j] = W.units[j]["tab"].copy()                      # correct unit; dependents keep their tables
        V1 = W.values(Xte, new)
        E1 = np.array([float((V1[W.n_in + j] != Yte[W.n_in + j]).mean()) for j in range(len(W.units))])
        dep = lev >= 3
        stats.append({"seed": seed, "K": Ktr, "dependents": int(dep.sum()),
                      "frac_dependents_worse": float((E1[dep] > E0[dep] + 1e-3).mean()),
                      "frac_dependents_better": float((E1[dep] < E0[dep] - 1e-3).mean()),
                      "mean_change": float((E1[dep] - E0[dep]).mean()),
                      "max_increase": float((E1[dep] - E0[dep]).max())})
    out["random_worlds_naive_rebind"] = stats
    out["random_worlds_summary"] = {f"K{Kq}": {k: float(np.mean([s[k] for s in stats if s["K"] == Kq]))
                                    for k in ("frac_dependents_worse", "frac_dependents_better", "mean_change", "max_increase")}
                                    for Kq in (12, 48)}
    print(json.dumps({k: v for k, v in out.items() if k != "random_worlds_naive_rebind"}, indent=1)[:6000])
    dump("t2_rebind.json", out)


# ---------------------------------------------------------------------------------------------------------------
def crl():
    """Cascade bound on I2's CRL after one stream (K=64, world seed 0, default settings of run_toy.py)."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "I2"))
    from world import ConceptWorld
    from crl import CRL
    t0 = time.time()
    Wd = ConceptWorld(seed=0)
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    rng = np.random.default_rng(1000 + 0 * 7 + K)
    tasks = Wd.task_order
    data = {t: Wd.sample_task(t, K, 0.05, rng) for t in tasks}
    Xte = rng.integers(0, 2, size=(4000, Wd.n_in), dtype=np.uint8)
    Yte = Wd.eval_all(Xte)
    L = CRL(Wd.n_in, margin=8.0, tau_close=0.12, lik="det", admit="all", seed=0)
    for t in tasks:
        L.learn_task(t, *data[t])
    F = L.features(Xte).astype(np.uint8)
    n_in = Wd.n_in
    truth = {}                                        # ideal value c_w per pool index
    for i in range(n_in):
        truth[i] = Xte[:, i]
    lev_of = {}
    for j, ((par, tab), meta) in enumerate(zip(L.units, L.unit_meta)):
        p = n_in + j
        ideal_from_par = tab[idx_of([truth[q] for q in par])]
        if meta.get("origin") == "head":
            truth[p] = Yte[:, meta["task"]].astype(np.uint8)
            lev_of[p] = Wd.concepts[meta["task"]].get("level")
        else:
            truth[p] = ideal_from_par                 # helpers: ideal = own table on ideal parents (e_w = 0)
    rows = []
    for j, ((par, tab), meta) in enumerate(zip(L.units, L.unit_meta)):
        p = n_in + j
        if meta.get("origin") != "head":
            continue
        cl = L.closure_units(p)
        e = {q: float((L.units[q - n_in][1][idx_of([truth[r] for r in L.units[q - n_in][0]])] != truth[q]).mean())
             for q in cl}
        E = float((F[:, p] != truth[p]).mean())
        rows.append({"unit": p, "task": int(meta["task"]), "level": lev_of.get(p), "E": E, "own": e[p],
                     "bound": sum(e.values()), "inherited_bound": sum(v for q, v in e.items() if q != p),
                     "closure": len(cl)})
    viol = sum(r["E"] > r["bound"] + 1e-12 for r in rows)
    by = {}
    for r in rows:
        by.setdefault(r["level"], []).append(r)
    summ = {str(k): {"n": len(v), "E": float(np.mean([r["E"] for r in v])), "own": float(np.mean([r["own"] for r in v])),
                     "bound": float(np.mean([min(1, r["bound"]) for r in v])),
                     "inherited_share_of_bound": float(np.mean([r["inherited_bound"] / r["bound"] if r["bound"] > 0 else 0 for r in v]))}
            for k, v in sorted(by.items(), key=lambda kv: (kv[0] is None, kv[0]))}
    # H-T2(c): commitment vs the quality of the best library surrogate of each TRUE parent concept
    commit_rows = []
    for t in tasks:
        c = Wd.concepts[t]
        if c["block"] != "main":
            continue
        perr, hid = [], False
        for q in c["parents"]:
            if q < n_in:
                perr.append(0.0); continue
            cq = Yte[:, q - n_in]
            hid |= bool(Wd.concepts[q - n_in]["hidden"])
            agree = (F == cq[:, None]).mean(0)
            perr.append(float(1 - agree.max()))
        commit_rows.append({"task": int(t), "level": int(c["level"]), "committed": L.heads.get(t, ("none",))[0] == "unit",
                            "max_parent_err": max(perr), "hidden_parent": hid})
    bins = [(0, 0.005), (0.005, 0.03), (0.03, 0.1), (0.1, 1.01)]
    commit_tab = {f"{a}-{b}": {"n": sum(a <= r["max_parent_err"] < b for r in commit_rows),
                              "commit_rate": float(np.mean([r["committed"] for r in commit_rows if a <= r["max_parent_err"] < b]))
                              if any(a <= r["max_parent_err"] < b for r in commit_rows) else None} for a, b in bins}
    print("commit vs best-surrogate parent error:", commit_tab)
    print("violations", viol, "of", len(rows))
    print(json.dumps(summ, indent=1))
    dump(f"t2_crl_K{K}.json", {"K": K, "violations": viol, "n_heads": len(rows), "by_level": summ, "rows": rows,
                               "commit_vs_parent_err": commit_tab, "commit_rows": commit_rows,
                               "sec": round(time.time() - t0, 1)})


if __name__ == "__main__":
    {"synth": synth, "rebind": rebind, "crl": crl}[sys.argv[1]]()
