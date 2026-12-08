"""SYN-MECH feasibility check CD-SUITE: VMWM's change core (DESIGN.md C2) vs X3 FML on identical synthetic streams.

NOT a benchmark family. World = the well-specified generator of reviews/R2/checks/R2-CAUSAL_on_X3_change_detection.py
(X3's own feature bank, J = 4, sigma = 0.05, matched NIG prior; only variable 0 manipulated), copied line by line so
the random streams are identical; X3 FML numbers for scenarios 1-5 are read from R2-CAUSAL's JSON (an identity rerun
of FML on abrupt_recur seed 0 verifies the stream copy). Scenarios 6 (misspecified, never changing) and 0 (null) are
new; FML is run on them here (X3 code imported read-only, no bytecode written).

VMWM core implemented here (single variable = var0; prototype of DESIGN.md §1.4-1.5 only; no templates, no feature
growth, no sleep, no hierarchical prior, eta = 1):
  * versions: NIG over X3's feature bank with exact BMA over all parent sets (recursive form, prequential evidence)
  * filter over (version x reliability rho in {1, sqrt2, 2, 2sqrt2, 4, 8}), sticky hazards 1/200 and 1/500
  * contaminated likelihood (eps = 0.01, Cauchy q_out with scale 10 x predictive sd, centred at the filter mean)
  * candidates (<= 3): L_new (fresh NIG-BMA, prior), L_rel (active version's mean, IG-re-estimated variance),
    L_drift (Kalman random-walk trackers, lambda in {0.98, 0.995}, started from the active version), L_null (filter
    predictive); spawn iff L_new - logmeanexp(L_null, L_rel, L_drift) >= 10 + log 3
  * drift episode iff L_drift - logmeanexp(L_null, L_rel) >= 10 + log 3 and L_drift >= L_new (corrected from the
    design's 5 nats after dev seed 0 showed a false drift entry: multiplicity of candidate starts, G4 logic); the
    drift hypothesis = persistent forgetting-ridge trackers on every parent set with their own variance state;
    predictions from the tracker,
    commits suspended; drift ends when a stationary model initialised from the tracker beats it by 5 nats
    -> one version spawned from that model
  * fixed-lag commits (W = 20) to the filter MAP (v, rho) if its mass >= 0.9, weight 1 / rho^2
Metrics as R2-CAUSAL: versions of var0, spawns, switches, detection delays, one-step NMSE of var0 vs the true mean.
Run: taskset -c 53 with 1 BLAS thread. Output: cd_suite.json (+ runs/*.json, resumable), stdout -> cd_suite.out
"""
import sys
sys.dont_write_bytecode = True
import json, os, time, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X3", "proto"))
import torch  # noqa: E402
torch.set_num_threads(1)
from fml import MechLibrary   # noqa: E402
from scipy.special import gammaln  # noqa: E402

J, SIG, SW, N = 4, 0.05, 0.2, 3000
ALPHA, A0, B0 = SIG ** 2 / SW ** 2, 20.0, 19 * SIG ** 2
RUNS = os.path.join(HERE, "runs")
os.makedirs(RUNS, exist_ok=True)


def lme(*xs):
    x = np.array(xs, float)
    m = x.max()
    return float(m + np.log(np.exp(x - m).mean()))


def t_logpdf(y, mu, s2, nu):
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * s2)
            - (nu + 1) / 2 * np.log1p((y - mu) ** 2 / (nu * s2)))


def cauchy_logpdf(y, mu, s):
    return -np.log(np.pi * s * (1 + ((y - mu) / s) ** 2))


class NIG:
    """Recursive Normal-Inverse-Gamma regression over a set of parent sets (BMA). Exact conjugate updates
    (Sherman-Morrison on Lambda^-1); lml = prequential log evidence per set (chain rule = marginal likelihood)."""

    def __init__(self, sets, logpi, F, m0=None, Linv0=None, a=A0, b=B0):
        self.sets = np.asarray(sets)
        nP = len(self.sets)
        self.Linv = np.tile(np.eye(F) / ALPHA, (nP, 1, 1)) if Linv0 is None else Linv0.copy()
        self.m = np.zeros((nP, F)) if m0 is None else m0.copy()
        self.a = float(a)
        self.b = np.full(nP, float(b)) if np.ndim(b) == 0 else np.array(b, float)
        self.lml = np.zeros(nP)
        self.logpi = np.asarray(logpi, float)
        self.n = 0.0

    def copy(self):
        o = NIG.__new__(NIG)
        o.sets, o.Linv, o.m, o.a, o.b, o.lml, o.logpi, o.n = (self.sets, self.Linv.copy(), self.m.copy(), self.a,
                                                               self.b.copy(), self.lml.copy(), self.logpi, self.n)
        return o

    def logw(self):
        lw = self.logpi + self.lml
        return lw - (lw.max() + np.log(np.exp(lw - lw.max()).sum()))

    def moments(self, phi_all):
        phi = phi_all[self.sets]
        mu = (phi * self.m).sum(1)
        q = np.einsum('pi,pij,pj->p', phi, self.Linv, phi)
        return mu, q

    def logpred_rhos(self, phi_all, y, rho2s):
        """log predictive density of y under each rho^2 (BMA over sets): returns (Q,), plus the BMA mean."""
        mu, q = self.moments(phi_all)
        nu = 2 * self.a
        s2 = (self.b / self.a)[None, :] * (np.asarray(rho2s)[:, None] + q[None, :])
        lp = t_logpdf(y, mu[None, :], s2, nu) + self.logw()[None, :]
        mx = lp.max(1, keepdims=True)
        w = np.exp(self.logw())
        return (mx[:, 0] + np.log(np.exp(lp - mx).sum(1))), float((w * mu).sum()), float((w * (self.b / self.a) * (1 + q)).sum())

    def update(self, phi_all, y, w=1.0):
        phi = phi_all[self.sets]
        mu, q = self.moments(phi_all)
        nu = 2 * self.a
        s = 1.0 / w + q
        self.lml += t_logpdf(y, mu, (self.b / self.a) * s, nu)
        e = y - mu
        Lphi = np.einsum('pij,pj->pi', self.Linv, phi)
        self.b = self.b + e ** 2 / (2 * s)
        self.a += 0.5
        self.m = self.m + Lphi * (e / s)[:, None]
        self.Linv = self.Linv - np.einsum('pi,pj->pij', Lphi, Lphi) / s[:, None, None]
        self.n += 1


class Shadow:
    """Persistent drift tracker (DESIGN.md §1.4.1 drift state): exponentially weighted ridge (forgetting lam TOWARD THE
    PRIOR, information form: A <- lam A + (1-lam) alpha I, b <- lam b; bounded, no covariance wind-up) on EVERY parent
    set, updated with every observation; BMA over sets with discounted prequential evidence (0.995); noise variance =
    its own discounted (0.99) inverse-gamma state, i.e. the drift hypothesis carries its own reliability."""

    def __init__(self, nP, F, logpi, lam, lamw=0.995):
        self.A = np.tile(np.eye(F) * ALPHA, (nP, 1, 1))
        self.b = np.zeros((nP, F))
        self.lw = np.zeros(nP)
        self.I = np.eye(F) * ALPHA
        self.logpi, self.lam, self.lamw = np.asarray(logpi, float), lam, lamw
        self.ar, self.br = np.full(nP, 10.0), np.full(nP, 10.0 * B0 / A0)   # own discounted noise-variance state

    def _w(self):
        lw = self.logpi + self.lw
        lw = lw - lw.max()
        return lw - np.log(np.exp(lw).sum())

    def _forgot(self):
        return self.lam * self.A + (1 - self.lam) * self.I, self.lam * self.b

    def logpred(self, phi_all, y, sig2=None, rho2=1.0):
        Af, bf = self._forgot()
        X = np.linalg.solve(Af, np.stack([bf, phi_all], 2))     # (nP, F, 2): m and A^-1 phi
        mu = (phi_all * X[:, :, 0]).sum(1)
        self._q = (phi_all * X[:, :, 1]).sum(1)
        self._mu = mu
        lp = t_logpdf(y, mu, (self.br / self.ar) * (1 + self._q), 2 * self.ar)
        lwp = self._w()
        x = lwp + lp
        mx = x.max()
        return float(mx + np.log(np.exp(x - mx).sum())), float((np.exp(lwp) * mu).sum()), lp

    def update(self, phi_all, y, sig2=None, lp=None, rho2=1.0):
        self.lw = self.lamw * self.lw + lp
        self.ar = 0.99 * self.ar + 0.5
        self.br = 0.99 * self.br + (y - self._mu) ** 2 / (2 * (1 + self._q))
        Af, bf = self._forgot()
        self.A = Af + np.einsum('pi,pj->pij', phi_all, phi_all)
        self.b = bf + phi_all * y

    def settle_model(self, sig2, F):
        """A stationary NIG over the same parent sets, initialised from the tracker's current state and BMA weights
        (identical predictions at creation; it differs from the tracker only by not forgetting)."""
        m = np.linalg.solve(self.A, self.b[:, :, None])[:, :, 0]
        nig = NIG(list(range(len(self.b))), self.logpi, F, m0=m, Linv0=np.linalg.inv(self.A), a=A0 + 20.0,
                  b=(self.br / self.ar) * (A0 + 20.0))
        nig.lml = self.lw.copy()
        return nig


RHOS = np.array([1.0, 2 ** 0.5, 2.0, 2 * 2 ** 0.5, 4.0, 8.0])
RHO2 = RHOS ** 2
H_V, H_R, EPS, TAU_NEW, TAU_EP, WLAG, RMAX, WMAX, WARM = 1 / 200, 1 / 500, 0.01, 10.0, 5.0, 20, 3, 150, 50
LAMS = (0.98, 0.995)


def contam(lp, lq):
    return float(np.logaddexp(np.log1p(-EPS) + lp, np.log(EPS) + lq))


class VMWMCore:
    def __init__(self, sets, logpi, F):
        self.sets_all, self.logpi, self.F = list(range(len(sets))), logpi, F
        self.versions = [NIG(self.sets_all, logpi, F)]
        self.p = np.zeros((1, len(RHOS))); self.p[0, 0] = 1.0
        self.shadows = [Shadow(len(sets), F, logpi, lam) for lam in LAMS]
        self.cands, self.pending = [], []
        self.drift = None          # dict(sh, settle, L_trk, L_set, L_filt, t0, t_set)
        self.events, self.t, self.last_start = [], 0, -10
        self.map_v = 0

    def _prior_pred(self):
        V = len(self.versions)
        Tv = np.full((V, V), H_V / max(V - 1, 1)); np.fill_diagonal(Tv, 1 - H_V if V > 1 else 1.0)
        Q = len(RHOS)
        Tr = np.full((Q, Q), H_R / (Q - 1)); np.fill_diagonal(Tr, 1 - H_R)
        return Tv @ self.p @ Tr.T

    def _sig2(self):
        v = self.versions[int(np.argmax(self.p.sum(1)))]
        k = int(np.argmax(v.logw()))
        return float(v.b[k] / v.a)

    def predict(self, phi_all):
        if self.drift is not None:
            return self.shadows[self.drift['sh']].logpred(phi_all, 0.0)[1]
        pp = self._prior_pred().sum(1)
        mus = [v.logpred_rhos(phi_all, 0.0, [1.0])[1] for v in self.versions]
        return float((pp * np.array(mus)).sum())

    def step(self, phi_all, y):
        t = self.t
        sig2 = self._sig2()
        pp = self._prior_pred()
        V = len(self.versions)
        ll = np.zeros((V, len(RHOS)))
        mus, s2s = np.zeros(V), np.zeros(V)
        for i, v in enumerate(self.versions):
            ll[i], mus[i], s2s[i] = v.logpred_rhos(phi_all, y, RHO2)
        mbar = float((pp.sum(1) * mus).sum())
        sd_bar = math.sqrt(max(float((pp.sum(1) * s2s).sum()), 1e-12))
        lq = cauchy_logpdf(y, mbar, 10 * sd_bar)
        g = np.logaddexp(np.log1p(-EPS) + ll, np.log(EPS) + lq)
        lj = np.log(pp + 1e-300) + g
        mx = lj.max()
        lnull = float(mx + np.log(np.exp(lj - mx).sum()))
        post = np.exp(lj - lnull)
        av = int(np.argmax(post.sum(1)))
        rho2_hat = float(RHO2[int(np.argmax(pp.sum(0)))])      # filter's reliability state (prior predictive MAP)
        # shadow (drift) trackers: predict-then-update, every step
        lsh, lps = [], []
        for sh in self.shadows:
            l, _, lp = sh.logpred(phi_all, y)
            lsh.append(contam(l, lq)); lps.append(lp)
        # null used by candidates: the drift tracker in drift mode, else the filter predictive
        if self.drift is not None:
            d = self.drift
            ls_arr, _, _ = d['settle'].logpred_rhos(phi_all, y, [1.0])
            d['L_trk'] += lsh[d['sh']]; d['L_set'] += contam(ls_arr[0], lq); d['L_filt'] += lnull
            null_t = lsh[d['sh']]
        else:
            null_t = lnull
        # gate + candidate starts
        z = abs(y - mus[av]) / math.sqrt(max(s2s[av], 1e-12))
        if t >= WARM and len(self.cands) < RMAX and t - self.last_start >= 3 and \
                (z > 2.5 or (not self.cands and t - self.last_start >= 25)):
            self.cands.append(dict(u=t, new=NIG(self.sets_all, self.logpi, self.F), Ln=0.0, L0=0.0, Lr=0.0,
                                   Ld=[0.0] * len(LAMS), rel=dict(v=av, ac=2.0, bc=1.0)))
            self.last_start = t
        # candidate likelihoods (predict-then-update)
        for c in self.cands:
            ln_arr, _, _ = c['new'].logpred_rhos(phi_all, y, [1.0])
            rv = self.versions[c['rel']['v']]
            _, mr, s2r = rv.logpred_rhos(phi_all, y, [1.0])
            lr = float(t_logpdf(y, mr, s2r * c['rel']['bc'] / c['rel']['ac'], 2 * c['rel']['ac']))
            c['rel']['ac'] += 0.5; c['rel']['bc'] += (y - mr) ** 2 / (2 * s2r)
            for i in range(len(LAMS)):
                c['Ld'][i] += lsh[i]
            c['Ln'] += contam(ln_arr[0], lq); c['L0'] += null_t; c['Lr'] += contam(lr, lq)
            c['new'].update(phi_all, y)
        # state updates
        self.p = post
        for sh, lp in zip(self.shadows, lps):
            sh.update(phi_all, y, lp=lp)
        if self.drift is not None:
            self.drift['settle'].update(phi_all, y)
        self.pending.append((t, phi_all, y))
        decided = False
        # decisions
        if self.drift is not None:
            d = self.drift
            if d['L_set'] - d['L_trk'] >= TAU_EP:          # drift ended: one version from the settled model
                self.versions.append(d['settle'])
                self.p = np.zeros((len(self.versions), len(RHOS))); self.p[-1, 0] = 1.0
                self.events.append((t, 'drift_end_spawn', d['t0']))
                self.drift, self.cands, decided = None, [], True
                self.pending = []
            elif d['L_filt'] - d['L_trk'] >= TAU_EP and t - d['t0'] > 20:   # a known version explains better
                self.events.append((t, 'drift_exit_to_known', d['t0']))
                self.drift, self.cands = None, []
                self.pending = []
            elif t - d['t_set'] >= 100:                      # restart the settle model from the current tracker
                d['settle'] = self.shadows[d['sh']].settle_model(sig2, self.F)
                d['L_set'], d['L_trk'], d['L_filt'], d['t_set'] = 0.0, 0.0, 0.0, t
        if not decided:
            for c in list(self.cands):
                age = t - c['u'] + 1
                ldr = lme(*c['Ld'])
                if c['Ln'] - lme(c['L0'], c['Lr'], ldr) >= TAU_NEW + np.log(RMAX):
                    if self.drift is None:   # flush the prefix (before the change point u) to the old version
                        r0 = int(np.argmax(post[av]))
                        for tt, ph, yy in self.pending:
                            if tt < c['u']:
                                self.versions[av].update(ph, yy, w=1.0 / RHO2[r0])
                    self.pending = []
                    self.versions.append(c['new'])
                    self.p = np.zeros((len(self.versions), len(RHOS))); self.p[-1, 0] = 1.0
                    self.events.append((t, 'spawn', c['u']))
                    self.drift, self.cands, decided = None, [], True
                    break
                if self.drift is None and ldr - lme(c['L0'], c['Lr']) >= TAU_NEW + np.log(RMAX) and ldr >= c['Ln'] and age >= 10:
                    ish = int(np.argmax(c['Ld']))
                    self.drift = dict(sh=ish, settle=self.shadows[ish].settle_model(sig2, self.F),
                                      L_trk=0.0, L_set=0.0, L_filt=0.0, t0=t, t_set=t)
                    self.events.append((t, 'drift_start', c['u']))
                    self.cands, decided = [], True
                    break
                if age > WMAX or (age >= 10 and c['Ln'] - c['L0'] < -5):
                    self.cands.remove(c)
        # switch events (MAP version change without spawn)
        mv = int(np.argmax(self.p.sum(1)))
        if not decided and mv != self.map_v and self.drift is None:
            self.events.append((t, 'switch', mv))
        self.map_v = mv
        # fixed-lag commit (immediate during warm-up); suspended in drift mode
        lag = WLAG if t >= WARM else 0
        while self.pending and self.pending[0][0] <= t - lag:
            tt, ph, yy = self.pending.pop(0)
            if self.drift is not None:
                continue
            marg = self.p.sum(1)
            v = int(np.argmax(marg))
            if marg[v] >= 0.9:
                r = int(np.argmax(self.p[v]))
                self.versions[v].update(ph, yy, w=1.0 / RHO2[r])
        self.t += 1


def make_fml(kind="FML"):
    if kind == "ForgetRidge":
        return MechLibrary(J=J, alpha=ALPHA, a0=20.0, b0=B0, spawn=False, forget=0.98, name="ForgetRidge")
    return MechLibrary(J=J, alpha=ALPHA, a0=20.0, b0=B0, cp_decide=True, name="FML")


def run(scn, seed, learner):
    rng = np.random.default_rng(seed)
    lib = make_fml(learner if learner != "VMWM" else "FML")   # feature bank (and the learner for FML / ForgetRidge)
    nP = len(lib.sets)
    pidx = rng.integers(nP, size=(J, 2))
    pidx[0, 1] = pidx[0, 0] if scn.startswith("drift") else pidx[0, 1]
    W = rng.normal(0, SW, size=(J, 2, lib.F))
    if scn == "misspec":
        r2 = np.random.default_rng(1000 + seed)
        P0 = lib.sets[pidx[0, 0]]
        din = len(P0) + 2
        w1 = r2.standard_normal(din); w1 /= np.linalg.norm(w1)
        w2 = r2.standard_normal(din); w2 /= np.linalg.norm(w2)
    core = VMWMCore(lib.sets, lib.logpi, lib.F) if learner == "VMWM" else None
    se, var0_true = [], []
    t0 = time.time()
    for t in range(N):
        s = rng.uniform(-1, 1, J); a = rng.uniform(-1, 1, 2)
        phi = lib.fb(s[None], a[None])[:, 0, :]
        mu = np.array([phi[pidx[j, 0]] @ W[j, 0] for j in range(J)])
        lab = 0
        if scn == "abrupt_recur" and 1000 <= t < 2000:
            mu[0] = phi[pidx[0, 1]] @ W[0, 1]; lab = 1
        if scn.startswith("drift"):
            ta, tb = (1000, 1500) if scn == "drift_500" else (500, 2500)
            al = min(1.0, max(0.0, (t - ta) / (tb - ta)))
            mu[0] = phi[pidx[0, 0]] @ ((1 - al) * W[0, 0] + al * W[0, 1]); lab = al
        if scn == "misspec":
            u = np.concatenate([s[list(P0)], a])
            mu[0] = 0.6 * np.tanh(3.0 * (u @ w1)) + 0.4 * np.sin(2.5 * (u @ w2))
        noise = SIG * rng.standard_normal(J)
        if scn == "noise_jump" and 1000 <= t < 2000:
            noise[0] *= 3.0
        if scn == "heavy_tail":
            noise[0] = SIG * rng.standard_t(3) / np.sqrt(3.0)
        y = mu + noise
        if learner in ("FML", "ForgetRidge"):
            pred = lib.predict(s[None], a[None])[0, 0] if lib.versions[0] else 0.0
            lib.observe(s, a, y, truth=np.array([lab if isinstance(lab, int) else int(lab > 0.5)] + [0] * (J - 1)))
        else:
            pred = core.predict(phi)
            core.step(phi, float(y[0]))
        se.append((pred - mu[0]) ** 2); var0_true.append(mu[0])
    se = np.array(se); v = np.var(var0_true)
    if learner in ("FML", "ForgetRidge"):
        ev0 = [(int(e[0]), e[2]) for e in lib.events if e[1] == 0 and e[2] in ("spawn", "switch", "merge")]
        nver = lib.modules_per_group()[0]
    else:
        ev0 = [(int(e[0]), e[1]) for e in core.events]
        nver = len(core.versions)
    res = dict(scn=scn, seed=seed, learner=learner, versions_var0=int(nver), events=ev0,
               spawns=sum(1 for e in ev0 if 'spawn' in e[1]), switches=sum(1 for e in ev0 if e[1] == 'switch'),
               drift_episodes=sum(1 for e in ev0 if e[1] == 'drift_start'),
               nmse_overall=float(se.mean() / v), time_s=time.time() - t0)
    wins = {"abrupt_recur": [(1000, 1100), (2000, 2100), (2900, 3000)], "drift_500": [(1000, 1500), (2500, 3000)],
            "drift_2000": [(500, 2500), (2500, 3000)], "noise_jump": [(1000, 2000), (2000, 3000)],
            "heavy_tail": [(0, 3000)], "misspec": [(0, 3000), (1000, 3000)], "null": [(0, 3000)]}[scn]
    res["nmse_windows"] = {f"{a}-{b}": float(se[a:b].mean() / v) for a, b in wins}
    if scn == "abrupt_recur":
        def delay(tc):
            later = [e for e in ev0 if e[0] >= tc and e[1] in ("spawn", "switch")]
            return (later[0][0] - tc, later[0][1]) if later and later[0][0] < tc + 300 else (None, None)
        res["delay_to_B"], res["delay_back_to_A"] = delay(1000), delay(2000)
    return res


def main():
    # seed 0 = development seed of the prototype (debugged on it, see DESIGN.md §5.9); seeds 1-4 held out.
    # FML / ForgetRidge rows for seeds 0-2 of the five R2 scenarios come from R2-CAUSAL's JSON (same streams);
    # seeds 3-4 and the two new scenarios are run here.
    jobs = [("abrupt_recur", 0, "FML")]                       # identity check of the copied stream
    R2SCN = ("heavy_tail", "noise_jump", "drift_500", "drift_2000", "abrupt_recur")
    for scn in ("null", "heavy_tail", "noise_jump", "drift_500", "drift_2000", "abrupt_recur", "misspec"):
        for seed in (0, 1, 2, 3, 4):
            jobs.append((scn, seed, "VMWM"))
            if scn in ("misspec", "null") or seed >= 3:
                jobs.append((scn, seed, "FML"))
            if scn.startswith("drift") and seed >= 3:
                jobs.append((scn, seed, "ForgetRidge"))
    out = []
    for scn, seed, lr in jobs:
        p = os.path.join(RUNS, f"{scn}_{seed}_{lr}.json")
        if os.path.exists(p):
            r = json.load(open(p))
        else:
            r = run(scn, seed, lr)
            json.dump(r, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
        out.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "events"}), flush=True)
    # comparator: R2-CAUSAL's FML / ForgetRidge rows (same streams)
    ref = json.load(open(os.path.join(ROOT, "reviews", "R2", "checks", "R2-CAUSAL_on_X3_change_detection.json")))
    refrows = {(r["scn"], r["seed"], r["learner"]): r for r in ref["runs"]}
    ident = None
    mine = [r for r in out if r["scn"] == "abrupt_recur" and r["seed"] == 0 and r["learner"] == "FML"][0]
    rr = refrows[("abrupt_recur", 0, "FML")]
    ident = dict(versions_equal=mine["versions_var0"] == rr["versions_per_var"][0],
                 events_equal=[list(e) for e in mine["events"]] == [list(e) for e in rr["var0_events"]],
                 nmse_equal=all(abs(mine["nmse_windows"][k] - rr["nmse_var0_windows"][k]) < 1e-12
                                for k in rr["nmse_var0_windows"]))
    summary = {}
    for r in out:
        if r["learner"] == "FML" and r["scn"] == "abrupt_recur" and r["seed"] == 0:
            continue
        k = f"{r['scn']}|{r['learner']}"
        s = summary.setdefault(k, dict(versions=[], spawns=[], switches=[], drift_episodes=[], nmse=[], delays=[]))
        s["versions"].append(r["versions_var0"]); s["spawns"].append(r["spawns"]); s["switches"].append(r["switches"])
        s["drift_episodes"].append(r["drift_episodes"])
        s["nmse"].append({a: round(b, 4) for a, b in r["nmse_windows"].items()})
        if "delay_to_B" in r:
            s["delays"].append([r["delay_to_B"], r["delay_back_to_A"]])
    for (scn, seed, lr), r in refrows.items():
        k = f"{scn}|{lr} (R2-CAUSAL)"
        s = summary.setdefault(k, dict(versions=[], spawns=[], switches=[], nmse=[], delays=[]))
        s["versions"].append(r["versions_per_var"][0]); s["spawns"].append(r["var0_spawns"])
        s["switches"].append(r["var0_switches"])
        s["nmse"].append({a: round(b, 4) for a, b in r["nmse_var0_windows"].items()})
        if "delay_to_B" in r:
            s["delays"].append([r["delay_to_B"], r["delay_back_to_A"]])
    res = dict(config=dict(J=J, sigma=SIG, s_w=SW, N=N, prior="matched (as X3 check_T4 / R2-CAUSAL)",
                           rhos=RHOS.tolist(), lams=list(LAMS), h_v=H_V, h_rho=H_R, eps=EPS, tau_new=TAU_NEW, tau_episode=TAU_EP,
                           W=WLAG, R=RMAX, Wmax=WMAX, warmup=WARM, eta=1.0),
               stream_identity_check=ident, summary=summary, runs=out)
    p = os.path.join(HERE, "cd_suite.json")
    json.dump(res, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)
    print("IDENTITY", json.dumps(ident))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
