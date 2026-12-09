"""ADV-MATH (Round 4) numerical checks of VCEN's guarantees (reviews/R3/SYN-VCEN/DESIGN.md). Reviewer-built, not
author code. CPU only, 1 thread: taskset -c 49 with OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1.

Each check targets one stated guarantee or rule and either confirms its scope or gives a counterexample:
  C1  G2.3 margin certificate ("old mixture weights bitwise unchanged iff every new log-score >= 36.7 nats below max")
  C2  routable() rule (R-a): "Bhattacharyya distance >= log(1/eps_r) => a single query is misrouted w.p. <= eps_r"
      (a) unequal priors (usage / Dirichlet prior in independent mode), (b) Gaussian (NIW) cue model of a
      non-Gaussian cue law, (c) plug-in D_B of a window-estimated cue model between IDENTICAL cue laws
  C3  routable() rule (R-b): implied by the spawn test itself (vacuous) or b-times too strict, depending on units
  C4  G1.6 "on a TV = 0 pair the closed-form posterior returns the prior" with ESTIMATED (NIW) cue models
  C5  G3.1/G3.3 certified-zero region = HistoryEnvelope box: how much of a genuinely new region lies inside the box
  C6  "do not version what you cannot route": pooling unroutable regimes is irreversible without an archive
  C7  G0+.1 "bitwise on any IEEE-754 binary64 platform" vs transcendental features (RFF cos) and exp in routing
  C8  falsifiability of the one-sided "not worth it" (NW) predictions under the frozen decision rule (5 sealed seeds)
Output: ADV-MATH_on_VCEN_checks.json and stdout (ADV-MATH_on_VCEN_checks.out).
"""
import json, math, os, sys, time
import numpy as np
from scipy import stats, special

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ADV-MATH_on_VCEN_checks.json")
R = {}
t_start = time.time()


def p(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# C1 margin certificate
# ---------------------------------------------------------------------------------------------------------------------
def weights_seq(scores):
    """left-to-right float64 softmax (the naive implementation)."""
    m = max(scores)
    e = [math.exp(s - m) for s in scores]
    z = 0.0
    for v in e:
        z += v
    return [v / z for v in e]


def weights_np(scores):
    s = np.asarray(scores, float)
    e = np.exp(s - s.max())
    return e / e.sum()


def weights_fsum(scores):
    m = max(scores)
    e = [math.exp(s - m) for s in scores]
    z = math.fsum(e)
    return [v / z for v in e]


c1 = {}
# (i) gap 36.70 < 53 ln 2 = 36.7368: appended LAST, normaliser in [1, 2) -> old weights change
old = [0.0, -1.0]
for gap in (36.70, 36.73, 36.74, 37.0):
    w0 = weights_seq(old)
    w1 = weights_seq(old + [-gap])[:2]
    c1[f"append_last_gap_{gap}"] = bool(w0 != w1)
c1["53ln2"] = 53 * math.log(2)
# (ii) 'only if' direction: normaliser in [2, 4) (two near-tied leaders) -> a gap of 36.2 already leaves bits unchanged
old2 = [0.0, -1e-9, -2e-9]                       # normaliser ~3
w0 = weights_seq(old2); w1 = weights_seq(old2 + [-36.2])[:3]
c1["Z_in_[2,4)_gap_36.2_changed"] = bool(w0 != w1)
# (iii) order dependence: new term NOT summed last -> no finite gap certifies bitwise identity
rng = np.random.default_rng(0)
res = {}
for gap in (37.0, 40.0, 45.0, 50.0):
    n_tr, n_ch_front, n_ch_np, n_ch_fsum = 20000, 0, 0, 0
    for _ in range(n_tr):
        K = int(rng.integers(2, 6))
        sc = list(-rng.uniform(0, 25, K)); sc[0] = 0.0
        sc = list(rng.permutation(sc))                  # versions in arbitrary (e.g. creation) order
        pos = int(rng.integers(0, K))                   # the new version's slot in the summation order
        ins = sc[:pos] + [-gap] + sc[pos:]
        keep = [i for i in range(K + 1) if i != pos]
        w_old = weights_seq(sc)
        w_new = [weights_seq(ins)[i] for i in keep]
        n_ch_front += (w_old != w_new)
        a = weights_np(sc); b = weights_np(np.array(ins))[keep]
        n_ch_np += bool(np.any(a != b))
        f0 = weights_fsum(sc); f1 = [weights_fsum(ins)[i] for i in keep]
        n_ch_fsum += (f0 != f1)
    res[str(gap)] = dict(trials=n_tr, changed_seq_random_pos=n_ch_front / n_tr, changed_numpy_random_pos=n_ch_np / n_tr,
                         changed_fsum=n_ch_fsum / n_tr)
c1["order_dependence"] = res
R["C1_margin_certificate"] = c1
p("C1", json.dumps(c1, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# C2 routability (R-a)
# ---------------------------------------------------------------------------------------------------------------------
eps_r = 0.2
DB = math.log(1 / eps_r)
c2 = {"eps_r": eps_r, "D_B_threshold": DB}
# (a) N(0,1) vs N(mu,1) with D_B = mu^2/8 = log 5 exactly; MAP routing with priors (pi_u, pi_v)
mu = math.sqrt(8 * DB)
rows = []
for pi_v in (0.5, 0.2, 0.1, 0.05, 0.01, 0.001):
    pi_u = 1 - pi_v
    thr = mu / 2 + math.log(pi_u / pi_v) / mu           # route to v iff x > thr
    mis_v = stats.norm.cdf(thr - mu)                    # v-query routed to u
    mis_u = stats.norm.sf(thr)
    # expected posterior mass on v for v-queries (soft mixture weight)
    xs = np.linspace(mu - 10, mu + 10, 20001)
    lv = pi_v * stats.norm.pdf(xs, mu, 1); lu = pi_u * stats.norm.pdf(xs, 0, 1)
    post_v = lv / (lv + lu)
    Epost = float(np.trapezoid(post_v * stats.norm.pdf(xs, mu, 1), xs))
    rows.append(dict(pi_v=pi_v, misroute_v=float(mis_v), misroute_u=float(mis_u),
                     one_sided_bound_equal_priors=math.exp(-DB),
                     prior_corrected_bound=min(1.0, math.sqrt(pi_u / pi_v) * math.exp(-DB)),
                     mean_posterior_mass_on_v_for_v_queries=Epost))
c2["a_unequal_priors"] = rows
# (b) misspecified (Gaussian) cue model: u = 0.9 N(0,s^2) + 0.1 N(10,s^2), v = N(0,s^2), s = 0.05
s = 0.05
mu_u = 1.0; var_u = 0.9 * 0.1 * 100 + s ** 2
DB_plug = 0.25 * (mu_u ** 2) / (var_u + s ** 2) + 0.5 * math.log((var_u + s ** 2) / (2 * math.sqrt(var_u) * s))
rng = np.random.default_rng(1)
n = 200000
comp = rng.random(n) < 0.1
xu = np.where(comp, 10.0, 0.0) + s * rng.standard_normal(n)
xv = s * rng.standard_normal(n)
lu_fit = lambda x: stats.norm.logpdf(x, mu_u, math.sqrt(var_u))
lv_fit = lambda x: stats.norm.logpdf(x, 0, s)
mis_u_fit = float(np.mean(lv_fit(xu) > lu_fit(xu)))     # u-queries routed to v by the fitted cue models
mis_v_fit = float(np.mean(lu_fit(xv) > lv_fit(xv)))
true_BC = math.sqrt(0.9)                                # the shared 0.9 component; the far component adds ~0
c2["b_misspecified_cue_model"] = dict(plugin_D_B=DB_plug, certified=bool(DB_plug >= DB),
                                      true_D_B=-math.log(true_BC), misroute_u_fitted_router=mis_u_fit,
                                      misroute_v_fitted_router=mis_v_fit,
                                      true_bayes_misroute_u_equal_priors=0.9)
# (c) identical cue laws N(0, I_d): old version from n_old samples, new version from n_new window samples
def gauss_DB(m1, S1, m2, S2):
    S = 0.5 * (S1 + S2)
    dm = m1 - m2
    _, ld = np.linalg.slogdet(S); _, l1 = np.linalg.slogdet(S1); _, l2 = np.linalg.slogdet(S2)
    return 0.125 * dm @ np.linalg.solve(S, dm) + 0.5 * (ld - 0.5 * (l1 + l2))


rows = []
rng = np.random.default_rng(2)
for d in (4, 8, 12, 21, 32):
    for n_new in (16, 32, 64, 128):
        if n_new <= d + 1:
            continue
        dbs = []
        for _ in range(400):
            Xo = rng.standard_normal((2000, d)); Xn = rng.standard_normal((n_new, d))
            dbs.append(gauss_DB(Xo.mean(0), np.cov(Xo.T), Xn.mean(0), np.cov(Xn.T)))
        dbs = np.array(dbs)
        rows.append(dict(d_c=d, n_window=n_new, median_DB=float(np.median(dbs)),
                         frac_certified=float(np.mean(dbs >= DB))))
c2["c_identical_laws_window_estimate"] = rows
R["C2_routability_Ra"] = c2
p("C2", json.dumps(c2, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# C3 routability (R-b) vs the spawn test (Gaussian, equal variance; expected values)
# ---------------------------------------------------------------------------------------------------------------------
tau, W_p, h = 10.0, 4, 1 / 64
rows = []
for b in (1, 4, 16, 64):
    n_w = W_p * b
    DB_implied = tau / (4 * n_w)            # E[sum log LR] = n_w KL >= tau  and  D_B = KL / 4 (equal variances)
    thr_samples = 10 * DB / (b / h)         # segment length 1/h events = b/h samples
    thr_events = 10 * DB / (1 / h)          # if 1/h (events) is compared with a per-sample D_B
    rows.append(dict(batch=b, D_B_implied_by_spawn=DB_implied, Rb_threshold_samples=thr_samples,
                     Rb_threshold_events=thr_events, Rb_vacuous_samples=bool(DB_implied >= thr_samples),
                     min_shift_sd_events=math.sqrt(8 * thr_events), min_shift_sd_implied=math.sqrt(8 * DB_implied)))
R["C3_routability_Rb"] = rows
p("C3", json.dumps(rows, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# C4 TV = 0 pair, estimated NIW cue models -> posterior != prior (equal priors 0.5 / 0.5)
# ---------------------------------------------------------------------------------------------------------------------
def niw_post(X, k0=1.0, nu_extra=2.0):
    n, d = X.shape
    m0 = np.zeros(d); nu0 = d + nu_extra; Psi0 = np.eye(d) * (nu0 - d - 1)   # prior mean covariance = I (the truth)
    xb = X.mean(0); Sx = (X - xb).T @ (X - xb)
    kn = k0 + n; nun = nu0 + n; mn = (k0 * m0 + n * xb) / kn
    Psin = Psi0 + Sx + (k0 * n / kn) * np.outer(xb - m0, xb - m0)
    return mn, kn, nun, Psin


def mvt_logpdf(Q, mn, kn, nun, Psin):
    d = len(mn); df = nun - d + 1
    Sig = Psin * (kn + 1) / (kn * df)
    L = np.linalg.cholesky(Sig); z = np.linalg.solve(L, (Q - mn).T)
    maha = (z ** 2).sum(0)
    return (special.gammaln((df + d) / 2) - special.gammaln(df / 2) - 0.5 * d * math.log(df * math.pi)
            - np.log(np.diag(L)).sum() - 0.5 * (df + d) * np.log1p(maha / df))


rows = []
rng = np.random.default_rng(3)
for d in (4, 21):
    for n in (50, 200, 1000):
        post = []
        for _ in range(200):
            A = niw_post(rng.standard_normal((n, d))); B_ = niw_post(rng.standard_normal((n, d)))
            Q = rng.standard_normal((200, d))
            lr = mvt_logpdf(Q, *A) - mvt_logpdf(Q, *B_)
            post.append(1 / (1 + np.exp(-lr)))
        post = np.concatenate(post)
        rows.append(dict(d_c=d, n_per_version=n, mean_abs_dev_from_prior=float(np.mean(np.abs(post - 0.5))),
                         frac_max_post_ge_0_9=float(np.mean(np.maximum(post, 1 - post) >= 0.9)),
                         excess_sq_risk_per_unit_gap=float(np.mean((post - 0.5) ** 2))))
R["C4_TV0_estimated_cue_models"] = rows
p("C4", json.dumps(rows, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# C5 certified-zero region = axis-aligned HistoryEnvelope box
# ---------------------------------------------------------------------------------------------------------------------
rows = []
rng = np.random.default_rng(4)
for d in (2, 4, 8, 16, 32):
    N = 1920
    # (i) E-B7 geometry: phase 1 in the L_inf box |x_i| <= 1, phase 2 on faces 1.6 <= |x_i| <= 2.6
    H = rng.uniform(-1, 1, (N, d)); lo, hi = H.min(0), H.max(0)
    Xn = rng.uniform(-1, 1, (20000, d)); j = rng.integers(d, size=20000)
    Xn[np.arange(20000), j] = rng.choice([-1, 1], 20000) * rng.uniform(1.6, 2.6, 20000)
    in_box_linf = float(np.mean(np.all((Xn >= lo) & (Xn <= hi), 1)))
    # (ii) L2 geometry: phase 1 uniform in the unit L2 ball, phase 2 uniform on the shell 1.6 <= |x|_2 <= 2.6
    g = rng.standard_normal((N, d)); g /= np.linalg.norm(g, axis=1, keepdims=True)
    H2 = g * rng.uniform(0, 1, (N, 1)) ** (1 / d); lo2, hi2 = H2.min(0), H2.max(0)
    g = rng.standard_normal((20000, d)); g /= np.linalg.norm(g, axis=1, keepdims=True)
    r = (rng.uniform(1.6 ** d, 2.6 ** d, (20000, 1))) ** (1 / d)
    Xs = g * r
    in_box_l2 = float(np.mean(np.all((Xs >= lo2) & (Xs <= hi2), 1)))
    # (iii) Gaussian history N(0, I), new data N(0, (1.5)^2 I) restricted to |x|_2 > the history's 99th pct radius
    H3 = rng.standard_normal((10000, d)); lo3, hi3 = H3.min(0), H3.max(0)
    r99 = np.quantile(np.linalg.norm(H3, axis=1), 0.99)
    X3 = 1.5 * rng.standard_normal((40000, d)); X3 = X3[np.linalg.norm(X3, axis=1) > r99]
    in_box_g = float(np.mean(np.all((X3 >= lo3) & (X3 <= hi3), 1))) if len(X3) else float('nan')
    rows.append(dict(d=d, EB7_Linf_new_in_box=in_box_linf, L2_shell_new_in_box=in_box_l2,
                     gauss_outer_new_in_box=in_box_g, box_halfwidth_gauss_N1e4=float(np.mean(hi3))))
# one heavy-tailed history sample per coordinate: the box covers everything
H4 = rng.standard_normal((10000, 8)); H4[:8] = np.diag(np.full(8, 50.0)) + H4[:8] * 0.0
H4 = np.vstack([H4, -np.diag(np.full(8, 50.0))])
X4 = 3 * rng.standard_normal((20000, 8))
R["C5_box_certificate"] = dict(rows=rows, single_outlier_per_coord_new_in_box=float(
    np.mean(np.all((X4 >= H4.min(0)) & (X4 <= H4.max(0)), 1))))
p("C5", json.dumps(R["C5_box_certificate"], indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# C6 pooling an unroutable conflict is irreversible without raw rows
# ---------------------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(5)
n1 = 4000
x = rng.standard_normal(n1); reg = rng.integers(2, size=n1); y = np.where(reg == 0, 1.0, -1.0) * 2 * x + 0.1 * rng.standard_normal(n1)
# phase 1: cue c ~ N(0,1) in both regimes (TV = 0) -> pooled version (VCEN keeps it in 'cur')
S = (x * x).sum() + 1e-3; Bv = (x * y).sum(); w_pool = Bv / S
# a learner that versioned by stream history keeps (S_A,B_A), (S_B,B_B)
wA = (x[reg == 0] * y[reg == 0]).sum() / ((x[reg == 0] ** 2).sum() + 1e-3)
wB = (x[reg == 1] * y[reg == 1]).sum() / ((x[reg == 1] ** 2).sum() + 1e-3)
# phase 2 deployment: the cue now separates regimes (c = +-3 + N(0,1)); 32 labelled cue samples per regime fit the cues
xt = rng.standard_normal(20000); rt = rng.integers(2, size=20000); yt = np.where(rt == 0, 2.0, -2.0) * xt
ct = np.where(rt == 0, 3.0, -3.0) + rng.standard_normal(20000)
pa = 1 / (1 + np.exp(-(2 * 3.0 * ct)))           # exact cue posterior for N(+-3, 1)
pred_ver = pa * wA * xt + (1 - pa) * wB * xt
pred_pool = w_pool * xt
R["C6_pooling_irreversible"] = dict(w_pooled=float(w_pool), wA=float(wA), wB=float(wB),
                                    mse_versioned_after_cue_appears=float(np.mean((pred_ver - yt) ** 2)),
                                    mse_pooled_after_cue_appears=float(np.mean((pred_pool - yt) ** 2)),
                                    target_variance=float(np.var(yt)))
p("C6", json.dumps(R["C6_pooling_irreversible"], indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# C7 transcendental functions: two IEEE-754 binary64 implementations on the same machine
# ---------------------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(6)
xs = rng.uniform(-30, 30, 200000)
cos_np = np.cos(xs); cos_m = np.array([math.cos(v) for v in xs])
ex = rng.uniform(-40, 0, 200000)
exp_np = np.exp(ex); exp_m = np.array([math.exp(v) for v in ex])
log_np = np.log(-ex + 1e-3); log_m = np.array([math.log(v) for v in (-ex + 1e-3)])
R["C7_transcendental"] = dict(numpy=np.__version__, n=len(xs),
                              cos_mismatch=int(np.sum(cos_np != cos_m)), exp_mismatch=int(np.sum(exp_np != exp_m)),
                              log_mismatch=int(np.sum(log_np != log_m)),
                              max_cos_ulp=float(np.max(np.abs(cos_np - cos_m) / np.spacing(np.abs(cos_m)))))
p("C7", json.dumps(R["C7_transcendental"], indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# C8 power of the frozen decision rule for one-sided 'not worth it' predictions (5 sealed seeds, 95% t-interval)
# ---------------------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(7)
tq = stats.t.ppf(0.975, 4)
rows = []
for sd in (0.01, 0.02, 0.04):
    for true in (0.03, 0.05, 0.08, 0.12):
        d = true + sd * rng.standard_normal((50000, 5))
        m = d.mean(1); hw = tq * d.std(1, ddof=1) / math.sqrt(5)
        refuted = np.mean(m - hw > 0.03)                 # NW1-style "<= +0.03" refuted iff lower bound > 0.03
        rows.append(dict(seed_sd=sd, true_gain=true, P_refuted=float(refuted)))
R["C8_NW_power"] = rows
p("C8", json.dumps(rows, indent=1))

# ---------------------------------------------------------------------------------------------------------------------
# C9 G0+.3 "evidence maximisation drives lambda_aff to the grid floor when the residual is 0" (noise-free, realisable)
# ---------------------------------------------------------------------------------------------------------------------
def nig_logml(X, y, lam, a0, b0):
    n, d = X.shape
    Ln = lam * np.eye(d) + X.T @ X
    mn = np.linalg.solve(Ln, X.T @ y)
    an = a0 + n / 2; bn = b0 + 0.5 * (y @ y - mn @ Ln @ mn)
    _, ldn = np.linalg.slogdet(Ln)
    return (0.5 * d * math.log(lam) - 0.5 * ldn + a0 * math.log(b0) - an * math.log(max(bn, 1e-300))
            + special.gammaln(an) - special.gammaln(a0) - 0.5 * n * math.log(2 * math.pi)), mn


rng = np.random.default_rng(8)
grid = np.logspace(-10, 2, 9)
rows = []
X = np.c_[rng.standard_normal((200, 7)), np.ones(200)]
X[:, 6] *= 1e-3                                   # one low-energy direction
w_star = rng.standard_normal(8)
y = X @ w_star                                    # noise-free, realisable
for b0 in (1.0, 1e-3, 1e-6, 1e-9, 1e-12):
    lml = [nig_logml(X, y, lam, 1.0, b0)[0] for lam in grid]
    lam_hat = float(grid[int(np.argmax(lml))])
    m = nig_logml(X, y, lam_hat, 1.0, b0)[1]
    rows.append(dict(b0=b0, lambda_selected=lam_hat, at_floor=bool(lam_hat == grid[0]),
                     low_energy_coef_rel_err=float(abs(m[6] - w_star[6]) / abs(w_star[6]))))
R["C9_evidence_floor"] = rows
p("C9", json.dumps(rows, indent=1))

R["runtime_s"] = time.time() - t_start
with open(OUT + ".tmp", "w") as f:
    json.dump(R, f, indent=1)
os.replace(OUT + ".tmp", OUT)
p("done", R["runtime_s"])
