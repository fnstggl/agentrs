"""C6-SCI-3 follow-up (lead's ruling D6-55, item 3): the complete T5 procedure, simulation only (no E9 world data).

Procedure T5c on a claim's natural cases (episodes = persistent runs; layouts = clusters):
  1. INCONCLUSIVE if episodes E < 16 or G_eff < 3 (G_eff = (sum e_j)^2 / sum e_j^2 over per-layout episode counts);
  2. INCONCLUSIVE if the heterogeneity diagnostic tau_hat > c (DerSimonian-Laird between-layout SD of logit episode
     rates, continuity 0.5); c is fixed on the CALIBRATION set;
  3. otherwise calibration: |q_hat - p| / SE > t_{G_eff - 1}(1 - 0.002 / 2), SE = CR2-type layout-cluster SE on
     episodes, floored at the binomial SE on episodes; skill: per-episode score differences, CR2-type SE, 95% t CI;
     verdict SUPPORTED / OVERCONFIDENT / REFUTED as the tester's classes.
Compared with T0 (today's pooled exact binomial on 256 sampled cases + case-level skill CI) and T4 (CR2-type
layout-cluster SE on the 256 sampled cases, t(G - 1), alpha 0.01). Size counts INCONCLUSIVE as non-rejection.

    python t5follow.py calibrate R seed out.npz
    python t5follow.py validate  R seed c out.json        (size, abstention under the null)
    python t5follow.py power     R seed c out.json        (b_false- and f-type alternatives)
"""
import sys, json, itertools, hashlib, numpy as np
from scipy.stats import t as tdist, binom

NTOT, NS, B = 600, 256, 0.01
GRID = dict(L=(2, 3, 4, 6, 8, 12, 24, 48), share=("ln0.5", "ln1", 0.3, 0.6), r=(1, 8, 32, 128), tau=(0.0, 0.5, 1.0),
            p0=(0.1, 0.5, 0.9))
E_MIN, G_MIN, ALPHA5 = 16, 3.0, 0.002


def expit(x): return 1 / (1 + np.exp(-x))
def logit(p): return np.log(p / (1 - p))


_POP = {}
def pop_rate(p0, tau):
    if (p0, tau) not in _POP:
        _POP[(p0, tau)] = float(np.mean(expit(logit(p0) + tau * np.random.default_rng(1).standard_normal(400000))))
    return _POP[(p0, tau)]


_ACC = {}
def acc(n, p, alpha=0.01):
    key = (n, round(p, 6), alpha)
    if key not in _ACC:
        k = np.arange(n + 1); lp = binom.logpmf(k, n, p); srt = np.sort(lp); cum = np.cumsum(np.exp(srt))
        pv = np.minimum(1, cum[np.searchsorted(srt, lp + 1e-9, side="right") - 1]); ok = np.flatnonzero(pv >= alpha)
        _ACC[key] = (ok.min(), ok.max())
    return _ACC[key]


def cell_rng(seed, key):
    h = hashlib.sha256(f"{seed}/{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def world(g, L, share, r, tau, p0):
    if share == "ln0.5": w = g.lognormal(0, 0.5, L)
    elif share == "ln1": w = g.lognormal(0, 1.0, L)
    else: w = np.concatenate([[share], (1 - share) * g.dirichlet(np.ones(L - 1) * 4)])
    n = np.maximum(1, np.round(NTOT * w / w.sum())).astype(int)
    q = expit(logit(p0) + tau * g.standard_normal(L))
    e = np.array([int(np.ceil(x / r)) for x in n])
    out = [g.random(ej) < qj for ej, qj in zip(e, q)]              # episode outcomes per layout
    return n, e, out


def t5(e, eo, p, c):
    """-> (status, cal_reject, skill_sig, below). status 'INC' or 'OK'."""
    E = int(e.sum()); geff = E ** 2 / float(np.sum(e.astype(float) ** 2))
    k = np.array([int(o.sum()) for o in eo])
    if E < E_MIN or geff < G_MIN:
        return "INC", False, False, False, None
    y = np.log((k + 0.5) / (e - k + 0.5)); v = 1 / (k + 0.5) + 1 / (e - k + 0.5); w = 1 / v
    yb = np.sum(w * y) / w.sum(); Q = np.sum(w * (y - yb) ** 2); G = len(e)
    tau2 = max(0.0, (Q - (G - 1)) / max(1e-12, w.sum() - np.sum(w ** 2) / w.sum())); tau_hat = float(np.sqrt(tau2))
    if c is not None and tau_hat > c:
        return "INC", False, False, False, tau_hat
    qh = k.sum() / E; h = e / E; adj = 1 / np.maximum(1e-9, 1 - h)
    V = np.sum((k - qh * e) ** 2 * adj) / E ** 2
    se = max(np.sqrt(V), np.sqrt(p * (1 - p) / E)); df = max(1.0, geff - 1)
    cal = abs(qh - p) / se > tdist.ppf(1 - ALPHA5 / 2, df)
    up, dn = np.log2(p / B), np.log2((1 - p) / (1 - B))
    Dj = k * up + (e - k) * dn; dbar = Dj.sum() / E
    Vd = np.sum((Dj - dbar * e) ** 2 * adj) / E ** 2
    sd_case = np.sqrt(max(1e-12, qh * (1 - qh)) * (up - dn) ** 2 / E)
    sk = dbar - tdist.ppf(0.975, df) * max(np.sqrt(Vd), sd_case) > 0
    return "OK", bool(cal), bool(sk), bool(qh < p), tau_hat


def sample_cases(g, n, e, eo, r):
    """Cases (layout, hit) from episodes (each episode's outcome repeated over its cases), then 256 drawn uniformly."""
    lay, hit = [], []
    for j, (nj, o) in enumerate(zip(n, eo)):
        h = np.repeat(o, r)[:nj]; hit.append(h); lay.append(np.full(nj, j))
    lay, hit = np.concatenate(lay), np.concatenate(hit)
    s = g.choice(len(hit), min(NS, len(hit)), replace=False)
    return lay[s], hit[s]


def t0_t4(lay, hit, p):
    n = len(hit); k = int(hit.sum()); qh = k / n
    up, dn = np.log2(p / B), np.log2((1 - p) / (1 - B)); d = np.where(hit, up, dn)
    lo, hi = acc(n, p)
    se_d = d.std(ddof=1) / np.sqrt(n)
    out = {"T0": (not (lo <= k <= hi), d.mean() - 1.96 * se_d > 0, k < n * p)}
    labs, idx = np.unique(lay, return_inverse=True); G = len(labs)
    nj = np.bincount(idx); kj = np.bincount(idx, weights=hit.astype(float)); Dj = np.bincount(idx, weights=d)
    if G < 2:
        out["T4"] = (False, False, k < n * p)
    else:
        adj = 1 / np.maximum(1e-9, 1 - nj / n)
        V = np.sum((kj - qh * nj) ** 2 * adj) / n ** 2; Vd = np.sum((Dj - d.mean() * nj) ** 2 * adj) / n ** 2
        se = max(np.sqrt(V), np.sqrt(p * (1 - p) / n)); sed = max(np.sqrt(Vd), se_d)
        out["T4"] = (abs(qh - p) / se > tdist.ppf(0.995, G - 1), d.mean() - tdist.ppf(0.975, G - 1) * sed > 0, k < n * p)
    return out


def cls(cal, sk, below):
    if sk and not cal: return "SUPPORTED"
    if sk and below: return "OVERCONFIDENT"
    return "REFUTED"


def cells():
    return list(itertools.product(GRID["L"], GRID["share"], GRID["r"], GRID["tau"], GRID["p0"]))


if __name__ == "__main__":
    mode, R, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if mode == "calibrate":                                           # tau_hat and |z|-based reject per rep
        rows = []
        for ci, (L, share, r, tau, p0) in enumerate(cells()):
            g = cell_rng(seed, (L, share, r, tau, p0)); p = min(max(pop_rate(p0, tau), 1 / 1024), 1023 / 1024)
            for _ in range(R):
                n, e, eo = world(g, L, share, r, tau, p0)
                st, cal, sk, below, th = t5(e, eo, p, None)
                rows.append((ci, -1.0 if th is None else th, float(cal), float(st == "INC")))
        np.savez_compressed(sys.argv[4], rows=np.array(rows, float), cells=np.array([str(c) for c in cells()]))
        print("calibration rows", len(rows))
    else:
        c = float(sys.argv[4]); res = []
        if mode == "validate":
            for (L, share, r, tau, p0) in cells():
                g = cell_rng(seed, (L, share, r, tau, p0)); p = min(max(pop_rate(p0, tau), 1 / 1024), 1023 / 1024)
                rej = {"T5c": 0, "T0": 0, "T4": 0}; inc = 0
                for _ in range(R):
                    n, e, eo = world(g, L, share, r, tau, p0)
                    st, cal, sk, below, th = t5(e, eo, p, c)
                    inc += st == "INC"; rej["T5c"] += cal
                    for m, o in t0_t4(*sample_cases(g, n, e, eo, r), p).items():
                        rej[m] += o[0]
                res.append({"L": L, "share": share, "r": r, "tau": tau, "p0": p0, "R": R, "abstain": inc / R,
                            **{f"size_{m}": v / R for m, v in rej.items()}})
                print(json.dumps(res[-1]), flush=True)
        else:
            ALTS = [("b", 0.01), ("b", 0.1), ("b", 0.3), ("f0.1", 0.3), ("f0.2", 0.3), ("f0.1", 0.5), ("f0.2", 0.5),
                    ("f0.2", 0.7)]
            for (L, share, r, tau) in itertools.product(GRID["L"], GRID["share"], GRID["r"], (0.5, 1.0)):
                for kind, q0 in ALTS:
                    g = cell_rng(seed, (L, share, r, tau, kind, q0))
                    pt = pop_rate(q0, tau)
                    p = 1016 / 1024 if kind == "b" else min(1016 / 1024, pt + float(kind[1:]))
                    tgt = "REFUTED" if kind == "b" else "OVERCONFIDENT"
                    hit = {"T5c": 0, "T0": 0, "T4": 0}; inc = 0
                    for _ in range(R):
                        n, e, eo = world(g, L, share, r, tau, q0)
                        st, cal, sk, below, th = t5(e, eo, p, c)
                        if st == "INC": inc += 1
                        else: hit["T5c"] += cls(cal, sk, below) == tgt
                        for m, o in t0_t4(*sample_cases(g, n, e, eo, r), p).items():
                            hit[m] += cls(*o) == tgt
                    res.append({"L": L, "share": share, "r": r, "tau": tau, "kind": kind, "q": q0, "target": tgt, "R": R,
                                "abstain_T5c": inc / R, **{f"power_{m}": v / R for m, v in hit.items()}})
                    print(json.dumps(res[-1]), flush=True)
        json.dump(res, open(sys.argv[5], "w"))
