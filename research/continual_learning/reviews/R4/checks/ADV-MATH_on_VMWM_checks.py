"""ADV-MATH (Round 4) numerical checks of VMWM's guarantees (reviews/R3/SYN-MECH/DESIGN.md §2, App. A). Reviewer-built,
not author code. CPU only, 1 thread: taskset -c 49, OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1.

  V1  G3 squared-loss end-to-end bound "E||yhat - mu*||^2 <= E[sum_v p(v|q)||mu_v - mu_v*||^2] + E||mu_v* - mu*||^2"
  V2  G3b plug-in routing: (a) the 2*TV(joint law of (regime, history)) bound under a 10% noise-scale misfit;
      (b) VMWM's robust filter (tempered eta < 1, eps-contaminated) is not the Bayes rule even for a CORRECT model
  V3  G4 Ville step when the candidate's statistic includes the observations that triggered its start (the gate);
      and the tempering gap between the implemented log-mean-exp of tempered log-likelihoods and the proof's statistic
  V4  G9 single-observation cap vs the ratio of q_out's scale to the hypothesis' predictive sd
  V5  G5 bound for young vs mature versions (n_v), F = 37, W_max = 150, tau' = 11.1
  V6  G7 policy invariance: linear-Gaussian POMDP with a hidden AR(1) common cause
      (a) full-history belief conditional: invariant across S4 policies (G7(a) confirmed)
      (b) Markov-truncated / lagged / innovation-feature templates: policy-dependent (G7(b))
      (c) S4 violated (behaviour sees the hidden cause, e.g. an operator or an LLM with richer context): biased
      (d) "action dithering" by PERTURBATION (a = base + N(0, 0.2^2)) on 10% of steps: still confounded; IV on the logged
          perturbation or REPLACEMENT dithering recovers the effect
  V7  G2 sealing (idle >= T_idle = 2,000 steps) on the E-B6 presets
Output: ADV-MATH_on_VMWM_checks.json and stdout (.out).
"""
import json, math, os, sys, time
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ADV-MATH_on_VMWM_checks.json")
R = {}
T0 = time.time()


def p(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# V1 G3 inequality
# ---------------------------------------------------------------------------------------------------------------------
mu_star, mu_vstar, mu_v, pv = 1.0, 0.0, -1.0, 0.5
yhat = (1 - pv) * mu_vstar + pv * mu_v
lhs = (yhat - mu_star) ** 2
rhs = pv * (mu_v - mu_vstar) ** 2 + (mu_vstar - mu_star) ** 2
rng = np.random.default_rng(0)
n = 200000
ms, mvs, mv = rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
pp = rng.uniform(0, 1, n)
L = ((1 - pp) * mvs + pp * mv - ms) ** 2
Rr = pp * (mv - mvs) ** 2 + (mvs - ms) ** 2
Rc = (1 - pp) * (mvs - ms) ** 2 + pp * (mv - ms) ** 2          # convexity form: sum_v p_v ||mu_v - mu*||^2
R["V1_G3"] = dict(example=dict(lhs=lhs, rhs_stated=rhs, violated=bool(lhs > rhs)),
                  random_instances=dict(n=n, frac_violating_stated=float(np.mean(L > Rr + 1e-12)),
                                        max_ratio_lhs_over_stated=float(np.max(L / np.maximum(Rr, 1e-12))),
                                        frac_violating_factor2=float(np.mean(L > 2 * Rr + 1e-12)),
                                        frac_violating_convexity_form=float(np.mean(L > Rc + 1e-12))))
p("V1", json.dumps(R["V1_G3"], indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# V2(a) 2*TV of joint histories under a sigma misfit, while the MAP decision is unchanged (symmetric regimes)
# ---------------------------------------------------------------------------------------------------------------------
rows = []
s1, s2 = 1.0, 1.1
for nobs in (1, 10, 100, 1000, 10000):
    # densities of n iid N(0,s^2) depend on S = sum x^2; TV = P1(S < c) - P2(S < c) at the crossing c
    c = nobs * math.log(s2 ** 2 / s1 ** 2) / (1 / s1 ** 2 - 1 / s2 ** 2)
    tv = stats.chi2.cdf(c / s1 ** 2, nobs) - stats.chi2.cdf(c / s2 ** 2, nobs)
    rows.append(dict(n_history=nobs, TV=float(tv), bound_2TV=float(min(2.0, 2 * tv))))
R["V2a_TV_vacuity"] = dict(note="regimes N(+1, s^2) vs N(-1, s^2), true s = 1, model s = 1.1; MAP rule sign(x) "
                                "is identical under both, so the true excess misrouting is exactly 0", rows=rows)
p("V2a", json.dumps(R["V2a_TV_vacuity"], indent=1))

# V2(b) robust filter vs Bayes filter on a correctly specified 2-state sticky HMM
rng = np.random.default_rng(1)
Tn, h = 200000, 1 / 200
rows = []
for delta in (0.3, 0.6, 1.0):
    k = np.zeros(Tn, int)
    sw = rng.random(Tn) < h
    for t in range(1, Tn):
        k[t] = 1 - k[t - 1] if sw[t] else k[t - 1]
    y = np.where(k == 0, -delta, delta) + rng.standard_normal(Tn)
    for eta in (1.0, 0.7, 0.5):
        for eps in (0.0, 0.01):
            lp = np.stack([stats.norm.logpdf(y, -delta, 1), stats.norm.logpdf(y, delta, 1)], 1)
            if eps > 0:
                lq = stats.cauchy.logpdf(y, 0, 10)
                lp = np.logaddexp(np.log1p(-eps) + lp, math.log(eps) + lq[:, None])
            lp = eta * lp
            a = np.array([0.5, 0.5]); err = 0
            Tm = np.array([[1 - h, h], [h, 1 - h]])
            for t in range(Tn):
                pr = Tm.T @ a
                w = pr * np.exp(lp[t] - lp[t].max())
                a = w / w.sum()
                err += int(np.argmax(a) != k[t])
            rows.append(dict(delta=delta, eta=eta, eps=eps, misroute_rate=err / Tn))
R["V2b_robust_filter_not_bayes"] = rows
p("V2b", json.dumps(rows, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# V3 Ville with gate-selected starts. Truth = null = N(0,1) (Reg = 0). Fresh candidate: Gaussian mean, prior N(0, s0^2),
# known unit variance. S_t = sum_{r=u'}^t log q_new(y_r | y_{u'..r-1}) - log p*(y_r); sup over 150 steps.
# ---------------------------------------------------------------------------------------------------------------------
def stat_paths(Y, s0sq):
    # Y: (n, T) observations from the segment start; returns running max of S_t
    n_, T_ = Y.shape
    k = np.arange(T_)[None, :]
    cs = np.cumsum(Y, 1) - Y                      # sum of previous obs
    prec = k + 1 / s0sq
    m = cs / prec; v = 1 / prec
    lq = -0.5 * np.log(2 * np.pi * (1 + v)) - 0.5 * (Y - m) ** 2 / (1 + v)
    lp = -0.5 * np.log(2 * np.pi) - 0.5 * Y ** 2
    return np.maximum.accumulate(np.cumsum(lq - lp, 1), 1)[:, -1]


def trunc_tail(rng, n_, thr=2.5):
    u = rng.uniform(0, 2 * stats.norm.sf(thr), n_)
    x = stats.norm.isf(np.where(u < stats.norm.sf(thr), u, u - stats.norm.sf(thr)))
    return np.where(u < stats.norm.sf(thr), x, -x)


rng = np.random.default_rng(2)
cs_ = (1, 2, 3, 4, 5, 6)
res = {}
for s0sq in (1.0, 4.0, 25.0):
    sups = {"A_predictable_start": [], "B_trigger_included": [], "C_two_of_three_included": []}
    for chunk in range(8):
        nn = 50000
        Yb = rng.standard_normal((nn, 151))
        sups["A_predictable_start"].append(stat_paths(Yb[:, 1:], s0sq))
        Yb[:, 0] = trunc_tail(rng, nn)
        sups["B_trigger_included"].append(stat_paths(Yb, s0sq))
        # C: first exceedance, then >= 1 more exceedance among the next two (rejection), all included
        acc = []
        while sum(len(a_) for a_ in acc) < nn:
            Z = rng.standard_normal((nn * 20, 2))
            ok = np.any(np.abs(Z) > 2.5, 1)
            acc.append(Z[ok])
        Z = np.concatenate(acc)[:nn]
        Yc = np.concatenate([trunc_tail(rng, nn)[:, None], Z, rng.standard_normal((nn, 148))], 1)
        sups["C_two_of_three_included"].append(stat_paths(Yc, s0sq))
    rr = {}
    for kname, v in sups.items():
        v = np.concatenate(v)
        rr[kname] = {str(c): float(np.mean(v >= c)) for c in cs_}
    rr["ville_bound"] = {str(c): math.exp(-c) for c in cs_}
    res[f"s0sq={s0sq}"] = rr
R["V3_G4_gate_selected_start"] = res
p("V3", json.dumps(res, indent=1))

# tempering gap: implemented statistic eta*L_new - LME(eta*L_c) vs proof eta*L_new - eta*LME(L_c)
rng = np.random.default_rng(3)
gaps = {}
for eta in (1.0, 0.7, 0.5):
    Lc = rng.normal(0, 20, (200000, 3)) * rng.uniform(0, 1, (200000, 1))
    lme = lambda X: X.max(1) + np.log(np.exp(X - X.max(1, keepdims=True)).mean(1))
    gap = eta * lme(Lc) - lme(eta * Lc)
    gaps[str(eta)] = dict(min=float(gap.min()), max=float(gap.max()), bound=(1 - eta) * math.log(3))
R["V3b_tempering_gap"] = gaps
p("V3b", json.dumps(gaps, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# V4 G9 cap vs scale ratio (q_out Cauchy, centred at the hypothesis mean, d = 0)
# ---------------------------------------------------------------------------------------------------------------------
eps = 0.01
rows = []
ys = np.linspace(-2000, 2000, 2000001)
for nu in (3.0, 40.0):
    for ratio in (10, 30, 100, 300, 1000):
        lt = stats.t.logpdf(ys, nu, 0, 1.0); lq = stats.cauchy.logpdf(ys, 0, ratio)
        C = float(np.exp(np.max(lt - lq)))
        cap = math.log(1 + (1 - eps) * C / eps)
        rows.append(dict(nu=nu, qscale_over_sd=ratio, C_max=C, cap_nats=cap, reaches_11_1=cap >= 11.1,
                         reaches_12_2=cap >= 11.1 + math.log(3)))
R["V4_G9_cap"] = rows
p("V4", json.dumps(rows, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# V5 G5 bound exponent: -tau' + 0.5 log W_max + 0.5 * W_max * F / n_v (C_prior = 0)
# ---------------------------------------------------------------------------------------------------------------------
rows = []
for nv in (200, 300, 500, 1000, 2000, 10000):
    e = -11.1 + 0.5 * math.log(150) + 0.5 * 150 * 37 / nv
    rows.append(dict(n_v=nv, exponent=e, bound=min(1.0, math.exp(e))))
R["V5_G5_maturity"] = rows
p("V5", json.dumps(rows, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# V6 G7: hidden AR(1) common cause z; s' = 0.5 s + 1.0 a + 1.0 z + 0.1 e; z' = 0.9 z + 0.2 xi
# ---------------------------------------------------------------------------------------------------------------------
PHI, SZ, SS, BA, BZ, BS = 0.9, 0.2, 0.1, 1.0, 1.0, 0.5


def simulate(policy, T, rng, dither=None):
    s = np.zeros(T + 1); a = np.zeros(T); z = np.zeros(T + 1); xi_log = np.zeros(T); dflag = np.zeros(T, bool)
    for t in range(T):
        if policy == "fb_neg":
            base = -0.6 * s[t] + 0.3 * rng.standard_normal()
        elif policy == "fb_pos":
            base = 0.4 * s[t] + 0.3 * rng.standard_normal()
        elif policy == "open":
            base = rng.standard_normal()
        elif policy == "sees_z":                       # S4 violated: behaviour uses the hidden cause
            base = -0.8 * z[t] + 0.3 * rng.standard_normal()
        elif policy == "planner":                      # evaluation policy (uses observable state only)
            base = -0.5 * s[t] + 0.5 * rng.standard_normal()
        a[t] = base
        if dither is not None and rng.random() < 0.1:
            dflag[t] = True
            if dither == "perturb":
                xi_log[t] = 0.2 * rng.standard_normal(); a[t] = base + xi_log[t]
            elif dither == "replace":
                a[t] = rng.standard_normal(); xi_log[t] = a[t]
        s[t + 1] = BS * s[t] + BA * a[t] + BZ * z[t] + SS * rng.standard_normal()
        z[t + 1] = PHI * z[t] + SZ * rng.standard_normal()
    return s, a, z, xi_log, dflag


def kalman_zhat(s, a):
    """E[z_t | s_0..s_t, a_0..a_{t-1}] treating actions as exogenous inputs (the S4 belief state)."""
    T = len(a); zh = np.zeros(T); m, P = 0.0, SZ ** 2 / (1 - PHI ** 2)
    for t in range(T):
        zh[t] = m                                       # prior for z_t given H_t
        meas = s[t + 1] - BS * s[t] - BA * a[t]         # = z_t + noise, revealed at t+1
        K = P / (P + SS ** 2); mpost = m + K * (meas - m); Ppost = (1 - K) * P
        m, P = PHI * mpost, PHI ** 2 * Ppost + SZ ** 2
    return zh


def design(s, a, kind, zh=None, resid=None):
    T = len(a); st = s[:-1]
    if kind == "markov":
        X = np.c_[st, a]
    elif kind == "lag2":
        sl1 = np.r_[0, st[:-1]]; al1 = np.r_[0, a[:-1]]; sl2 = np.r_[0, 0, st[:-2]]; al2 = np.r_[0, 0, a[:-2]]
        X = np.c_[st, a, sl1, al1, sl2, al2]
    elif kind == "innov":
        X = np.c_[st, a, resid]
    elif kind == "belief":
        X = np.c_[st, a, zh]
    return np.c_[X, np.ones(T)]


def fit_predict(train, test, kind):
    s, a, z, _, _ = train
    st, at, zt, _, _ = test
    zh, zht = kalman_zhat(s, a), kalman_zhat(st, at)
    if kind == "innov":       # previous one-step residual of the Markov model (VMWM's innovation feature r_{t-1})
        Xm = design(s, a, "markov"); w0 = np.linalg.lstsq(Xm, s[1:], rcond=None)[0]
        r = s[1:] - Xm @ w0; res_tr = np.r_[0, r[:-1]]
        Xmt = design(st, at, "markov"); rt = st[1:] - Xmt @ w0; res_te = np.r_[0, rt[:-1]]
    else:
        res_tr = res_te = None
    X = design(s, a, kind, zh, res_tr); w = np.linalg.lstsq(X, s[1:], rcond=None)[0]
    Xt = design(st, at, kind, zht, res_te)
    err = st[1:] - Xt @ w
    return dict(coef_a=float(w[1]), nmse_under_planner=float(np.mean(err ** 2) / np.var(st[1:])))


rng = np.random.default_rng(4)
T = 60000
test = simulate("planner", T, rng)
v6 = {}
for pol in ("fb_neg", "fb_pos", "open", "sees_z"):
    tr = simulate(pol, T, rng)
    v6[pol] = {kind: fit_predict(tr, test, kind) for kind in ("markov", "lag2", "innov", "belief")}
# oracle: the true do-conditional E[s'|H, do(a)] = 0.5 s + a + zhat (G7(a) object with true coefficients)
zht = kalman_zhat(test[0], test[1])
err = test[0][1:] - (BS * test[0][:-1] + BA * test[1] + BZ * zht)
v6["true_belief_conditional_nmse"] = float(np.mean(err ** 2) / np.var(test[0][1:]))
# dithering under S4 violation
dit = {}
for mode in ("perturb", "replace"):
    s, a, z, xi, fl = simulate("sees_z", T * 2, rng, dither=mode)
    zh = kalman_zhat(s, a)
    X = design(s, a, "belief", zh)[fl]; yv = s[1:][fl]
    w = np.linalg.lstsq(X, yv, rcond=None)[0]
    # IV with the logged dither as instrument for a (2SLS on the dithered rows; other regressors exogenous given H)
    Zi = np.c_[X[:, 0], xi[fl], X[:, 2], X[:, 3]]
    Xhat = Zi @ np.linalg.lstsq(Zi, X, rcond=None)[0]
    wiv = np.linalg.lstsq(Xhat, yv, rcond=None)[0]
    dit[mode] = dict(ols_on_dithered_rows_coef_a=float(w[1]), iv_coef_a=float(wiv[1]), true=BA, rows=int(fl.sum()))
v6["dithering_under_S4_violation"] = dit
R["V6_G7_confounding"] = v6
p("V6", json.dumps(v6, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# V7 G2 sealing on E-B6: a regime's longest idle gap vs T_idle = 2,000 samples (read-only import of the generator)
# ---------------------------------------------------------------------------------------------------------------------
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "src")))
from clr.bench import eb06_revision as eb6   # noqa: E402
v7 = {}
for preset in ("calib", "sparse", "long"):
    cfg = dict(eb6.DEFAULTS); cfg.update(eb6.PRESETS[preset])
    sch, L_ = cfg["schedule"], cfg["phase_len"]
    gaps = {}
    for r_ in sorted(set(sch)):
        idx = [i for i, c in enumerate(sch) if c == r_]
        g = [(idx[j + 1] - idx[j] - 1) * L_ for j in range(len(idx) - 1)] + [(len(sch) - 1 - idx[-1]) * L_]
        gaps[r_] = max(g)
    v7[preset] = dict(schedule=sch, phase_len=L_, max_idle_samples=gaps,
                      any_regime_idle_ge_2000=any(v >= 2000 for v in gaps.values()))
R["V7_sealing_EB6"] = v7
p("V7", json.dumps(v7, indent=1))

R["runtime_s"] = time.time() - T0
with open(OUT + ".tmp", "w") as f:
    json.dump(R, f, indent=1)
os.replace(OUT + ".tmp", OUT)
p("done", R["runtime_s"])
