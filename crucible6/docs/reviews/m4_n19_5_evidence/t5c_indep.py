"""Reviewer's independent implementation of T5c (ruling N19.5 / D6-58), written from the contract and ruling text
(docs/INTERFACE_CONTRACTS_v4.md N19.5, docs/DECISION_LOG.md D6-58) without reference to evalx/science/t5c.py.
Where the text is silent the choice is stated (marked READING).

decide(e, k, p, b, skill_level) -> dict with status OK/INCONCLUSIVE, reason, E, g_eff, tau_hat, q, se, z, crit,
    reject, below, informative, skill, skill_se, skill_lo.
episodes_ref(bank, claim, author_hashes) -> per-layout (e, k, cases), by an explicit run-length scan per cell.
"""
import math

import numpy as np
from scipy import stats

NOMINAL = 0.002          # "nominal 0.002": two-sided, t_{G_eff-1}(1 - 0.001)
MIN_EPISODES = 16
MIN_GEFF = 3.0
MAX_TAU = 0.35
CONT = 0.5               # continuity correction of the logit episode rates


def g_eff(e):
    e = [float(x) for x in e]
    s, s2 = sum(e), sum(x * x for x in e)
    return (s * s / s2) if s2 > 0 else 0.0


def dl_tau(e, k):
    """DerSimonian-Laird between-layout SD of logit((k + .5) / (e - k + .5)) with within-layout variance
    1/(k + .5) + 1/(e - k + .5). READING: layouts without episodes carry no rate and are left out."""
    ys, ws = [], []
    for ej, kj in zip(e, k):
        if ej <= 0:
            continue
        a, c = kj + CONT, ej - kj + CONT
        ys.append(math.log(a / c))
        ws.append(1.0 / (1.0 / a + 1.0 / c))
    m = len(ys)
    if m < 2:
        return 0.0
    W = sum(ws)
    ybar = sum(w * y for w, y in zip(ws, ys)) / W
    Q = sum(w * (y - ybar) ** 2 for w, y in zip(ws, ys))
    denom = W - sum(w * w for w in ws) / W
    t2 = (Q - (m - 1)) / denom if denom > 0 else 0.0
    return math.sqrt(max(0.0, t2))


def cr2_var(totals, e, est):
    """CR2-type cluster variance of a per-episode mean est = sum(totals) / E, clusters = layouts: for an
    intercept-only model the CR2 adjustment of cluster j is (1 - h_j)^(-1/2) with leverage h_j = e_j / E, so each
    squared cluster residual is divided by (1 - h_j)."""
    E = float(sum(e))
    v = 0.0
    for tj, ej in zip(totals, e):
        if ej <= 0:
            continue
        h = ej / E
        v += (tj - est * ej) ** 2 / (1.0 - h) if h < 1 else float("inf")
    return v / (E * E)


def decide(e, k, p, b, skill_level=0.95):
    """READING of "one-sided 95% t bound": skill_level 0.95 (contract text); the simulation uses 0.975."""
    E = int(sum(e))
    G = g_eff(e)
    out = {"E": E, "g_eff": G, "tau_hat": None}
    if E < MIN_EPISODES:
        out.update(status="INCONCLUSIVE", reason="EPISODES")
        return out
    if G < MIN_GEFF:
        out.update(status="INCONCLUSIVE", reason="LAYOUTS")
        return out
    tau = dl_tau(e, k)
    out["tau_hat"] = tau
    if tau > MAX_TAU:
        out.update(status="INCONCLUSIVE", reason="HETEROGENEITY")
        return out
    K = int(sum(k))
    q = K / E
    se = max(math.sqrt(cr2_var(k, e, q)), math.sqrt(p * (1 - p) / E))      # floored at the binomial SE on episodes
    df = G - 1.0
    crit = stats.t.ppf(1 - NOMINAL / 2, df)
    z = abs(q - p) / se
    # skill: per-episode log2 score of p minus that of b (hit: log2 p/b; miss: log2 (1-p)/(1-b))
    lh, lm = math.log2(p / b), math.log2((1 - p) / (1 - b))
    Dj = [kj * lh + (ej - kj) * lm for ej, kj in zip(e, k)]
    dbar = sum(Dj) / E
    # READING of "the same SE": the CR2-type layout SE of the mean episode score difference, floored at its binomial
    # SE on episodes (sqrt(q(1-q)/E) * |lh - lm|, as the simulation)
    sed = max(math.sqrt(cr2_var(Dj, e, dbar)), math.sqrt(max(q * (1 - q), 1e-12) / E) * abs(lh - lm))
    lo = dbar - stats.t.ppf(skill_level, df) * sed
    out.update(status="OK", reason=None, q=q, se=se, z=z, crit=float(crit), df=df, reject=bool(z > crit),
               below=bool(q < p), skill=dbar, skill_se=sed, skill_lo=lo, informative=bool(lo > 0))
    return out


def verdict(r):
    """The class after the base-rate classes (INVARIANT / TRIVIAL are decided before T5c)."""
    if r["status"] != "OK":
        return "INCONCLUSIVE/" + r["reason"]
    if r["informative"] and not r["reject"]:
        return "SUPPORTED"
    if r["informative"] and r["below"]:
        return "OVERCONFIDENT"
    return "REFUTED/" + ("NO-SKILL" if not r["informative"] else "UNDERCONFIDENT")


# ---------------------------------------------------------------------------------------------- episodes
def episodes_ref(bank, c, author_hashes=frozenset()):
    """Per layout: (episodes, episodes whose first case hits, valid cases). A case (t0, y, x) is valid when pre holds
    at t0 (t0 + h within the bank), its 3x3 hash is not author-seen and no alive agent is within Chebyshev rho of the
    cell in (t0, t0 + h]. An episode is a maximal run of consecutive valid t0 at one cell."""
    from crucible6 import law
    from crucible6.evalx.science.claim import eval_obs, eval_pre, obs_tree, pre_tree
    from crucible6.evalx.science.sources import local_hash
    K = bank.K()
    nb = law.lang.n_base(K)
    pt, ot = pre_tree(c, K), obs_tree(c, K)
    E, Kh, N = [], [], []
    for w, f in enumerate(bank.fields):
        T1 = f.shape[0]
        last = T1 - 1 - c.h                       # last t0 with t0 + h in the bank
        alive, pos = bank.positions[w]
        H, Wd = f.shape[2], f.shape[3]
        e = kk = n = 0
        if last >= 0:
            pre = np.stack([np.asarray(eval_pre(pt, f[t])) for t in range(last + 1)])        # [T, H, W]
            obs = np.stack([np.asarray(eval_obs(ot, f[t + c.h], f[t])) for t in range(last + 1)])
            for y in range(H):
                for x in range(Wd):
                    prev = False
                    for t in range(last + 1):
                        ok = bool(pre[t, y, x])
                        if ok and author_hashes and local_hash(f[t], y, x, nb) in author_hashes:
                            ok = False
                        if ok:
                            for tt in range(t + 1, t + c.h + 1):
                                al = np.asarray(alive[tt])
                                idx = [a for a in range(len(al)) if al[a] == 1]
                                if any(max(abs(int(pos[tt, a, 0]) - y), abs(int(pos[tt, a, 1]) - x)) <= c.rho
                                       for a in idx):
                                    ok = False
                                    break
                        if ok:
                            n += 1
                            if not prev:
                                e += 1
                                kk += int(c.lo <= int(obs[t, y, x]) <= c.hi)
                        prev = ok
        E.append(e), Kh.append(kk), N.append(n)
    return {"e": E, "k": Kh, "cases": N}
