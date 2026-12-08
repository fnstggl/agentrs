"""THEORY-R2 check on X3 (PROPOSAL §3 table, App. A: T3, T4, T8).

 (T4) Time-uniform false-spawn bound P(sup_t M_t^(u) >= e^tau) <= e^-tau.  The proof needs the active version's
      posterior predictive to BE the law of the data (Bayesian well-specification: parameters drawn from the
      posterior).  §2.1 states A5 as frequentist well-specification ("each version's conditional lies in the model
      class").  We simulate the exact NIG (Normal-Inverse-Gamma) statistics of X3 (constant feature, F = 1) for
      (i) parameters drawn from the prior (Bayesian; the bound must hold) and (ii) fixed true parameters
      (frequentist), and report P(sup_t log M_t >= tau) / e^-tau.
 (T3) "With an adaptively chosen window": Markov on Z_W needs a fixed (or stopping-time) window.  We let the window
      START be chosen adaptively (any window of accumulated Bhattacharyya evidence >= eta inside a stream of length
      N) and compare P(some such window has LR >= 1) with e^-eta.
 (T8) "If mechanism j changes, psi^pi_i changes for every feature i reachable from j" -- true only generically.
      Exact successor features psi = (I - gamma P_pi)^{-1} phi on small factored chains: (i) a change confined to
      states the policy never visits leaves psi unchanged on the visited support bit for bit; (ii) a change of p_j
      that preserves the law of the downstream features leaves those psi unchanged; (iii) magnitudes decay ~gamma^d.

Run (from the research root):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src taskset -c 51 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/THEORY-R2_x3_spawn_window_sf.py
"""
import json
import os

import numpy as np
from scipy.special import gammaln

OUT = os.path.splitext(os.path.abspath(__file__))[0]
LOG2PI = np.log(2 * np.pi)
res = {}


def lml(n, h, yy, alpha, a0, b0):
    """X3 NIG log marginal likelihood for F = 1 (constant feature): Lam = alpha + G, G = n."""
    Lam = alpha + n
    m = h / Lam
    an = a0 + 0.5 * n
    bn = b0 + 0.5 * (yy - h * m)
    return (-0.5 * n * LOG2PI + 0.5 * np.log(alpha) - 0.5 * np.log(Lam) + a0 * np.log(b0) - an * np.log(bn)
            + gammaln(an) - gammaln(a0))


def spawn_freq(mu, sig2, n_past, T, tau, alpha, a0, b0, R, rng, bayes=False):
    if bayes:
        s2 = 1.0 / rng.gamma(a0, 1.0 / b0, size=R)                  # sigma^2 ~ IG(a0, b0)
        mus = rng.normal(0, np.sqrt(s2 / alpha))
    else:
        s2 = np.full(R, sig2); mus = np.full(R, mu)
    sd = np.sqrt(s2)
    D = mus[:, None] + sd[:, None] * rng.normal(size=(R, n_past))
    Wn = mus[:, None] + sd[:, None] * rng.normal(size=(R, T))
    nD, hD, yyD = n_past, D.sum(1), (D ** 2).sum(1)
    t = np.arange(1, T + 1)[None, :]
    hW, yyW = np.cumsum(Wn, 1), np.cumsum(Wn ** 2, 1)
    logM = (lml(t, hW, yyW, alpha, a0, b0)
            - (lml(nD + t, hD[:, None] + hW, yyD[:, None] + yyW, alpha, a0, b0) - lml(nD, hD, yyD, alpha, a0, b0)[:, None]))
    return float(np.mean(logM.max(1) >= tau))


rng = np.random.default_rng(0)
R, T = 20000, 200
rows = []
priors = {"X3_default(alpha=1e-3,a0=20,b0=0.05)": (1e-3, 20.0, 0.05), "informative(alpha=1,a0=2,b0=1)": (1.0, 2.0, 1.0)}
for pname, (alpha, a0, b0) in priors.items():
    s2_prior = b0 / (a0 - 1)
    for tau in (1.0, 2.0, 3.0):
        fb = spawn_freq(0, 0, 3, T, tau, alpha, a0, b0, R, rng, bayes=True)
        rows.append({"prior": pname, "case": "Bayesian (theta ~ prior)", "n_past": 3, "tau": tau,
                     "freq": fb, "bound": float(np.exp(-tau)), "ratio": fb / np.exp(-tau)})
        for n_past in (1, 3, 20):
            for mu, s2 in ((0.0, s2_prior), (0.0, s2_prior * 4), (0.0, s2_prior / 4), (3 * np.sqrt(s2_prior / alpha), s2_prior)):
                f = spawn_freq(mu, s2, n_past, T, tau, alpha, a0, b0, R, rng)
                rows.append({"prior": pname, "case": "frequentist", "mu*": float(mu), "sigma2*": float(s2),
                             "n_past": n_past, "tau": tau, "freq": f, "bound": float(np.exp(-tau)),
                             "ratio": f / np.exp(-tau)})
res["T4_false_spawn_single_start"] = rows
res["T4_max_ratio_frequentist"] = max(r["ratio"] for r in rows if r["case"] == "frequentist")
res["T4_max_ratio_bayesian"] = max(r["ratio"] for r in rows if r["case"] != "frequentist")

# X3's operating threshold tau_new = 10 nats, default prior, noise variance mismatched by 4x / 16x / 64x
alpha, a0, b0 = priors["X3_default(alpha=1e-3,a0=20,b0=0.05)"]
s2_prior = b0 / (a0 - 1)
rows10 = []
for mult in (4.0, 16.0, 64.0):
    for n_past in (1, 3, 20):
        f = np.mean([spawn_freq(0.0, s2_prior * mult, n_past, T, 10.0, alpha, a0, b0, 20000, rng) for _ in range(5)])
        rows10.append({"sigma2*/prior_mean": mult, "n_past": n_past, "R": 100000, "freq": float(f),
                       "bound e^-10": float(np.exp(-10)), "ratio": float(f / np.exp(-10))})
fb10 = np.mean([spawn_freq(0, 0, 3, T, 10.0, alpha, a0, b0, 20000, rng, bayes=True) for _ in range(5)])
res["T4_tau10_X3_default_prior"] = {"frequentist": rows10, "bayesian_freq_R=100000": float(fb10)}

# ---------------------------------------------------------------- T3 with adaptively chosen window start
g = np.random.default_rng(1)
out3 = []
for mu, eta, N in ((1.0, 3.0, 500), (1.0, 3.0, 2000), (0.5, 2.0, 2000)):
    Wmin = int(np.ceil(8 * eta / mu ** 2))           # BC per sample = exp(-mu^2/8): window >= Wmin gives prod(beta) <= e^-eta
    Rr = 4000
    y = g.normal(size=(Rr, N))                        # truth k* = N(0,1); alternative k = N(mu,1)
    llr = mu * y - mu ** 2 / 2                        # log p_k / p_k*
    S = np.concatenate([np.zeros((Rr, 1)), np.cumsum(llr, 1)], 1)     # S[:, t] = sum_{1..t}
    fixed = float(np.mean(S[:, Wmin] >= 0))           # one fixed window [1, Wmin]
    runmin = np.minimum.accumulate(S, axis=1)
    # exists (s, t) with t - s >= Wmin and S_t - S_s >= 0  <=>  S_t >= min_{s <= t - Wmin} S_s
    adaptive = float(np.mean((S[:, Wmin:] >= runmin[:, :-Wmin]).any(1)))
    out3.append({"mu": mu, "eta": eta, "N": N, "W_min": Wmin, "bound_e^-eta": float(np.exp(-eta)),
                 "P(misidentify) fixed window": fixed, "P(misidentify) adaptive window start": adaptive})
res["T3_adaptive_window"] = out3


# ---------------------------------------------------------------- T8: successor features under mechanism changes
def psi(P, phi, gamma):
    return np.linalg.solve(np.eye(len(P)) - gamma * P, phi)


gamma = 0.9
# (i) two binary variables u -> v. States (u, v) indexed 2u + v. u is absorbing at its start value under p_u (old);
#     the policy/initial law only ever visits u = 0.  New mechanism changes p_u ONLY at u = 1 (never visited).
def chain_uv(pu, pv):
    P = np.zeros((4, 4))
    for u in (0, 1):
        for v in (0, 1):
            for u2 in (0, 1):
                for v2 in (0, 1):
                    P[2 * u + v, 2 * u2 + v2] = pu[u][u2] * pv[u][v2]
    return P


pv = {0: [0.7, 0.3], 1: [0.2, 0.8]}               # v' depends on u
pu_old = {0: [1.0, 0.0], 1: [0.0, 1.0]}
pu_new = {0: [1.0, 0.0], 1: [0.6, 0.4]}           # change only where u = 1
phi_v = np.array([0, 1, 0, 1], float)
d_i = psi(chain_uv(pu_new, pv), phi_v, gamma) - psi(chain_uv(pu_old, pv), phi_v, gamma)
res["T8_i_unvisited_change"] = {"delta_psi_v_on_visited_states(u=0)": d_i[:2].tolist(),
                                "bitwise_equal_on_visited": bool(np.all(d_i[:2] == 0.0)),
                                "delta_psi_v_on_unvisited_states(u=1)": d_i[2:].tolist()}
# (ii) u in {0,1,2}, v' = 1[u in {1,2}] (deterministic); mechanism change swaps mass between u'=1 and u'=2
def chain_u3(pu):
    P = np.zeros((6, 6))                            # state (u, v) -> 2u + v
    for u in range(3):
        for v in range(2):
            for u2 in range(3):
                v2 = 1 if u in (1, 2) else 0
                P[2 * u + v, 2 * u2 + v2] += pu[u][u2]
    return P


pu3_old = {u: [0.5, 0.3, 0.2] for u in range(3)}
pu3_new = {u: [0.5, 0.1, 0.4] for u in range(3)}  # p_u changed, P(u' in {1,2}) and P(u'=0) unchanged
phi_v6 = np.array([0, 1] * 3, float)
phi_u0 = np.array([1, 1, 0, 0, 0, 0], float)
dv = psi(chain_u3(pu3_new), phi_v6, gamma) - psi(chain_u3(pu3_old), phi_v6, gamma)
du0 = psi(chain_u3(pu3_new), phi_u0, gamma) - psi(chain_u3(pu3_old), phi_u0, gamma)
phi_u1 = np.array([0, 0, 1, 1, 0, 0], float)
du1 = psi(chain_u3(pu3_new), phi_u1, gamma) - psi(chain_u3(pu3_old), phi_u1, gamma)
res["T8_ii_law_preserving_change"] = {"max|delta psi_v|": float(np.abs(dv).max()),
                                      "max|delta psi_[u=0]|": float(np.abs(du0).max()),
                                      "max|delta psi_[u=1]| (feature that does see the change)": float(np.abs(du1).max())}
# (iii) depth decay along a chain x1 -> x2 -> ... -> x6 of binary copies with noise; change x1's mechanism
L = 6
def chain_copy(p_flip1, eps=0.1):
    nS = 2 ** L
    P = np.zeros((nS, nS))
    for s in range(nS):
        bits = [(s >> k) & 1 for k in range(L)]
        for s2 in range(nS):
            b2 = [(s2 >> k) & 1 for k in range(L)]
            pr = (p_flip1 if b2[0] != bits[0] else 1 - p_flip1)
            for k in range(1, L):
                pr *= (eps if b2[k] != bits[k - 1] else 1 - eps)
            P[s, s2] = pr
    return P


P0, P1 = chain_copy(0.05), chain_copy(0.3)
dec = []
for k in range(L):
    phik = np.array([((s >> k) & 1) for s in range(2 ** L)], float)
    dec.append(float(np.abs(psi(P1, phik, gamma) - psi(P0, phik, gamma)).max()))
res["T8_iii_depth_decay_max|delta psi_k|"] = dec

with open(OUT + ".json", "w") as f:
    json.dump(res, f, indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "T4_false_spawn_single_start"}, indent=1, default=float))
print("T4 rows with ratio > 1:")
for r in res["T4_false_spawn_single_start"]:
    if r["ratio"] > 1:
        print(r)
