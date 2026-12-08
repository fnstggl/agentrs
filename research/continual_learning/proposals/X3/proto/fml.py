"""Factored Mechanism Library (FML) -- ARCH-X3 prototype learner.

Knowledge unit = a *mechanism version*: a conjugate Bayesian (Normal-Inverse-Gamma) linear model over IMMUTABLE
random features of a candidate parent set, with Bayesian model averaging over parent sets (max in-degree 2,
action always an input).  All learning is additive in sufficient statistics (G = sum phi phi^T, H = sum phi y^T,
yy = sum y^2, n).  A library holds, for every *group* of target variables, a growing set of versions; the
active version of each group is a latent cause inferred online from exact closed-form evidence:

   * spawn  : log p(window | fresh prior) - max_k log p(window | D_k) > tau_new      (sequential Bayes factor)
   * switch : log p(window | D_k*) - log p(window | D_cur) > tau_switch            (re-identification)
   * commit : transitions are committed to a version only after a lag of W steps (fixed-lag smoothing), and on a
              detected change the window is split at its MAP change point.
   * merge  : log p(D_k u D_k') - log p(D_k) - log p(D_k') > tau_merge  (exact from summed statistics); the
              absorbed version is archived (reversible).

groups=[[0],[1],...]  -> per-variable (factored) latent causes          = FML (proposal)
groups=[[0..J-1]]     -> one latent cause for the whole dynamics          = TML (task-level mixture ablation)
spawn=False           -> a single version trained on everything           = JointRidge (perfect-memory analytic)
spawn=False,forget<1  -> exponentially-forgetting RLS                     = ForgetRidge
parent_mode='full'    -> each variable sees all inputs (no sparse structure) = FML-dense ablation
"""
import json
from itertools import combinations

import numpy as np
import torch
from scipy.special import gammaln


def logsumexp(x, axis=0):
    mx = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(mx, axis=axis) + np.log(np.exp(x - mx).sum(axis=axis))

LOG2PI = np.log(2 * np.pi)


def parent_sets(J, mode):
    if mode == 'sparse2':
        return [tuple(c) for k in (1, 2) for c in combinations(range(J), k)]
    if mode == 'full':
        return [tuple(range(J))]
    raise ValueError(mode)


class FeatureBank:
    """Immutable seeded feature maps phi_P(s_P, a) = [1, z, sqrt2 cos(Om z + ph)], z=(s_P, a), zero-padded to F."""

    def __init__(self, J, A, sets, n_rff, ls, seed):
        self.J, self.A, self.sets = J, A, sets
        self.dmax = max(len(P) for P in sets) + A
        self.F = 1 + self.dmax + n_rff
        rng = np.random.default_rng(seed)
        nP = len(sets)
        self.Om = np.zeros((nP, self.dmax, n_rff))
        self.ph = rng.uniform(0, 2 * np.pi, (nP, n_rff))
        self.idx = np.full((nP, self.dmax), J + A)  # J+A -> zero column (padding)
        for i, P in enumerate(sets):
            d = len(P) + A
            self.Om[i, :d] = rng.normal(0, 1.0 / ls, (d, n_rff))
            self.idx[i, :len(P)] = P
            self.idx[i, len(P):d] = J + np.arange(A)

    def __call__(self, S, Aa):
        S = np.atleast_2d(S); Aa = np.atleast_2d(Aa)
        N = S.shape[0]
        X = np.concatenate([S, Aa, np.zeros((N, 1))], 1)
        Z = np.transpose(X[:, self.idx], (1, 0, 2))  # (nP,N,dmax)
        R = np.sqrt(2.0) * np.cos(np.einsum('pnd,pdr->pnr', Z, self.Om) + self.ph[:, None, :])
        return np.concatenate([np.ones((len(self.sets), N, 1)), Z, R], 2)  # (nP,N,F)


class MechLibrary:
    def __init__(self, J=6, A=2, groups=None, parent_mode='sparse2', n_rff=32, ls=0.8, alpha=1e-3, a0=20.0,
                 b0=0.05, W=20, min_test=6, test_every=3, tau_new=10.0, tau_switch=5.0, tau_merge=0.0,
                 merge_every=150, spawn=True, forget=1.0, topm=3, feat_seed=12345, new_kappa=0.0, gate_z2=9.0, gate_period=12,
                 commit_batch=10, cp_decide=True, name="FML"):
        self.cfg = dict(J=J, A=A, groups=groups or [[j] for j in range(J)], parent_mode=parent_mode, n_rff=n_rff,
                        ls=ls, alpha=alpha, a0=a0, b0=b0, W=W, min_test=min_test, test_every=test_every,
                        tau_new=tau_new, tau_switch=tau_switch, tau_merge=tau_merge, merge_every=merge_every,
                        spawn=spawn, forget=forget, topm=topm, feat_seed=feat_seed, new_kappa=new_kappa,
                        gate_z2=gate_z2, gate_period=gate_period, commit_batch=commit_batch, cp_decide=cp_decide, name=name)
        for k, v in self.cfg.items():
            setattr(self, k, v)
        self.sets = parent_sets(J, parent_mode)
        self.fb = FeatureBank(J, A, self.sets, n_rff, ls, feat_seed)
        self.F, self.nP = self.fb.F, len(self.sets)
        self._eye = np.eye(self.F)
        if parent_mode == 'sparse2':
            n1 = sum(1 for P in self.sets if len(P) == 1)
            n2 = self.nP - n1
            self.logpi = np.array([np.log(0.5 / n1) if len(P) == 1 else np.log(0.5 / n2) for P in self.sets])
        else:
            self.logpi = np.zeros(self.nP)
        ng = len(self.groups)
        self.t = 0
        self.pending = [[] for _ in range(ng)]
        self.versions = [dict() for _ in range(ng)]
        self.next_id = [0] * ng
        self.active = [None] * ng
        self._z = [0.0] * ng
        self.archive = []
        self.events = []

    # ------------------------------------------------------------------ closed-form NIG pieces
    def _lml(self, G, H, yy, n):
        """Batched log marginal likelihood. G (B,F,F) H (B,F,g) yy (B,g) n (B,) -> lml (B,g), m (B,F,g), an, bn.
        Cholesky-based (torch float64, batched)."""
        F = self.F
        Lam = torch.from_numpy(np.ascontiguousarray(G + self.alpha * self._eye))
        L, info = torch.linalg.cholesky_ex(Lam)
        if int(info.abs().sum()) != 0:
            L = torch.linalg.cholesky(Lam + 1e-8 * torch.eye(F, dtype=Lam.dtype))
        self._lastL = L
        logdet = (2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)).numpy()
        m = torch.cholesky_solve(torch.from_numpy(np.ascontiguousarray(H)), L).numpy()
        an = self.a0 + 0.5 * n
        bn = self.b0 + 0.5 * (yy - np.einsum('bfg,bfg->bg', H, m))
        bn = np.maximum(bn, 1e-12)
        lml = (-0.5 * n[:, None] * LOG2PI + 0.5 * F * np.log(self.alpha) - 0.5 * logdet[:, None]
               + self.a0 * np.log(self.b0) - an[:, None] * np.log(bn) + gammaln(an)[:, None] - gammaln(self.a0))
        return lml, m, an, bn

    def _bma(self, lml):
        """lml (nP,g) -> per-variable log evidence (g,) with parent-set prior."""
        return logsumexp(self.logpi[:, None] + lml, axis=0)

    def _items_stats(self, items, g):
        if not items:
            return (np.zeros((self.nP, self.F, self.F)), np.zeros((self.nP, self.F, g)), np.zeros(g), 0.0)
        Phi = np.stack([it[1] for it in items], 1)  # (nP,n,F)
        Y = np.stack([it[2] for it in items])  # (n,g)
        PhiT = Phi.transpose(0, 2, 1)
        return (PhiT @ Phi, PhiT @ Y, (Y ** 2).sum(0), float(len(items)))

    def _post(self, gi, k):
        v = self.versions[gi][k]
        if v['cache'] is None:
            nP = self.nP
            lml, m, an, bn = self._lml(v['G'], v['H'], np.broadcast_to(v['yy'], (nP, len(v['yy']))),
                                       np.full(nP, v['n']))
            L = self._lastL
            lw = self.logpi[:, None] + lml
            lse = logsumexp(lw, axis=0)
            v['cache'] = dict(lml=lml, m=m, s2=bn / an[:, None], logw=lw - lse, lse=lse, L=L)
        return v['cache']

    def _surprise(self, gi, item):
        """Cheap gate: squared standardized residual (max over the group's variables) of one transition under the
        active version's BMA plug-in predictive (mean, variance incl. parameter uncertainty)."""
        k = self.active[gi]
        v = self.versions[gi][k]; c = self._post(gi, k)
        phi = item[1]  # (nP,F)
        w = np.exp(c['logw'])  # (nP,g)
        mu_p = (phi[:, None, :] @ c['m'])[:, 0, :]
        u = torch.linalg.solve_triangular(c['L'], torch.from_numpy(phi[:, :, None]), upper=False)
        q = (u ** 2).sum((1, 2)).numpy()
        var_p = c['s2'] * (1 + q[:, None])
        mu = (w * mu_p).sum(0)
        var = (w * (var_p + mu_p ** 2)).sum(0) - mu ** 2
        return float(np.max((item[2] - mu) ** 2 / var))

    # ------------------------------------------------------------------ bookkeeping
    def _new_version(self, gi, items, base=None):
        g = len(self.groups[gi])
        k = self.next_id[gi]; self.next_id[gi] += 1
        self.versions[gi][k] = dict(G=np.zeros((self.nP, self.F, self.F)), H=np.zeros((self.nP, self.F, g)),
                                    yy=np.zeros(g), n=0.0, cache=None, counts={}, prov=[], born=self.t,
                                    touched=True)
        if base is not None:
            for f in ('G', 'H', 'yy', 'n'):
                self.versions[gi][k][f] = self.versions[gi][k][f] + base[f]
        self._commit(gi, k, items)
        self.events.append((self.t, gi, 'spawn', k))
        return k

    def _commit(self, gi, k, items):
        if not items:
            return
        v = self.versions[gi][k]
        if self.forget < 1.0:
            for it in items:
                G, H, yy, n = self._items_stats([it], len(self.groups[gi]))
                lam = self.forget
                v['G'] = lam * v['G'] + G; v['H'] = lam * v['H'] + H; v['yy'] = lam * v['yy'] + yy
                v['n'] = lam * v['n'] + n
        else:
            G, H, yy, n = self._items_stats(items, len(self.groups[gi]))
            v['G'] += G; v['H'] += H; v['yy'] += yy; v['n'] += n
        for it in items:
            if it[0] is not None:
                v['prov'].append(it[0])
            if it[3] is not None:
                key = tuple(int(x) for x in it[3])
                v['counts'][key] = v['counts'].get(key, 0) + 1
        v['cache'] = None
        v['touched'] = True

    # ------------------------------------------------------------------ online learning
    def observe(self, s, a, s2, truth=None, tid=None):
        phi = self.fb(s[None], a[None])[:, 0, :]
        for gi, grp in enumerate(self.groups):
            item = (tid, phi, np.asarray(s2)[grp], None if truth is None else np.asarray(truth)[grp])
            if not self.spawn:
                if not self.versions[gi]:
                    self.active[gi] = self._new_version(gi, [item])
                else:
                    self._commit(gi, self.active[gi], [item])
                continue
            pend = self.pending[gi]
            pend.append(item)
            if self.active[gi] is None:
                if len(pend) >= self.W:
                    self.active[gi] = self._new_version(gi, list(pend)); pend.clear()
                continue
            decided = False
            if len(pend) >= self.min_test:
                z2 = self._surprise(gi, item)
                if z2 > self.gate_z2:
                    self._z[gi] = z2
                due = (self.t % self.gate_period == 0) or (self._z[gi] > self.gate_z2 and self.t % self.test_every == 0)
                if due:
                    decided = self._test(gi)
                    self._z[gi] = 0.0
            if not decided and len(pend) >= self.W + self.commit_batch:
                self._commit(gi, self.active[gi], pend[:self.commit_batch]); del pend[:self.commit_batch]
        self.t += 1
        if self.spawn and self.t % self.merge_every == 0:
            self._merge_round()

    def _window_evidence(self, gi, ks, Gw, Hw, yyw, nw):
        """exact log p(window | D_k) for each k in ks (sum over the group's variables)."""
        nP = self.nP
        vs = [self.versions[gi][k] for k in ks]
        G = np.concatenate([v['G'] + Gw for v in vs]); H = np.concatenate([v['H'] + Hw for v in vs])
        yy = np.concatenate([np.broadcast_to(v['yy'] + yyw, (nP, len(yyw))) for v in vs])
        n = np.concatenate([np.full(nP, v['n'] + nw) for v in vs])
        lml, *_ = self._lml(G, H, yy, n)
        out = {}
        for i, k in enumerate(ks):
            out[k] = float((self._bma(lml[i * nP:(i + 1) * nP]) - self._post(gi, k)['lse']).sum())
        return out

    def _new_evidence(self, gi, Gw, Hw, yyw, nw):
        nP = self.nP
        if self.new_kappa > 0:
            b = self._tempered(gi)
            lml, *_ = self._lml(b['G'] + Gw, b['H'] + Hw, np.broadcast_to(b['yy'] + yyw, (nP, len(yyw))),
                                np.full(nP, b['n'] + nw))
            return float((self._bma(lml) - b['lse']).sum())
        lml, *_ = self._lml(Gw, Hw, np.broadcast_to(yyw, (nP, len(yyw))), np.full(nP, nw))
        return float(self._bma(lml).sum())

    def _tempered(self, gi):
        """Power prior kappa * D_cur for a 'new context' hypothesis that transfers from the current version."""
        v = self.versions[gi][self.active[gi]]; kp = self.new_kappa; nP = self.nP
        b = dict(G=kp * v['G'], H=kp * v['H'], yy=kp * v['yy'], n=kp * v['n'])
        lml, *_ = self._lml(b['G'], b['H'], np.broadcast_to(b['yy'], (nP, len(b['yy']))), np.full(nP, b['n']))
        b['lse'] = self._bma(lml)
        return b

    def _candidates(self, gi, items, include=None, m=None, recent=False):
        vers = self.versions[gi]
        m = self.topm if m is None else m
        ks = list(vers.keys())
        if len(ks) <= m + 1:
            return ks
        if recent:
            items = items[-8:]  # v2: rank by the most recent transitions (a change is detected while its suffix is short)
        Phi = np.stack([it[1] for it in items]); Y = np.stack([it[2] for it in items])  # (n,nP,F) (n,g)
        sc = {}
        for k in ks:
            c = self._post(gi, k)
            mu = np.einsum('npf,pfg->npg', Phi, c['m'])
            ll = -0.5 * np.log(2 * np.pi * c['s2'])[None] - (Y[:, None, :] - mu) ** 2 / (2 * c['s2'][None])
            sc[k] = float(logsumexp(c['logw'] + ll.sum(0), axis=0).sum())
        top = sorted(ks, key=lambda k: -sc[k])[:m]
        if include is not None and include not in top:
            top.append(include)
        return top

    def _test(self, gi):
        pend = self.pending[gi]
        cur = self.active[gi]
        Gw, Hw, yyw, nw = self._items_stats(pend, len(self.groups[gi]))
        ks = self._candidates(gi, pend, include=cur, recent=self.cp_decide)
        E = self._window_evidence(gi, ks, Gw, Hw, yyw, nw)
        Enew = self._new_evidence(gi, Gw, Hw, yyw, nw)
        if self.cp_decide:
            return self._test_cp(gi, pend, cur, ks, E, Enew)
        # ---- v1 rule (kept for reproducibility of the first runs): whole-window hypotheses only
        kbest = max(E, key=E.get)
        if Enew - E[kbest] > self.tau_new:
            tau = self._split(gi, pend, cur, None)
            base = self._tempered(gi) if self.new_kappa > 0 else None
            self._commit(gi, cur, pend[:tau])
            k = self._new_version(gi, pend[tau:], base=base)
            self.active[gi] = k; pend.clear()
            return True
        if kbest != cur and E[kbest] - E[cur] > self.tau_switch:
            tau = self._split(gi, pend, cur, kbest)
            self._commit(gi, cur, pend[:tau]); self._commit(gi, kbest, pend[tau:])
            self.active[gi] = kbest; pend.clear()
            self.events.append((self.t, gi, 'switch', kbest))
            return True
        return False

    def _test_cp(self, gi, pend, cur, ks, E, Enew):
        """v2 rule. DETECT with whole-window statistics (log q(win)/p(win|cur) is the T4 martingale), then DECIDE
        among change-point hypotheses 'win[:tau] from cur, win[tau:] from h' for every existing h != cur and for a
        new version, maximised over tau.  A new version must beat every change-point switch AND staying by
        tau_new; otherwise the best switch is taken if it beats staying by tau_switch."""
        Estay = E[cur]
        others = [k for k in ks if k != cur]
        if not (Enew - Estay > self.tau_new or any(E[k] - Estay > self.tau_switch for k in others)):
            return False
        sc = self._cp_scores(gi, pend, cur, others + [None])
        s_new, t_new = sc[None]
        kb = max(others, key=lambda k: sc[k][0]) if others else None
        s_k, t_k = sc[kb] if kb is not None else (-np.inf, None)
        if s_new - Estay > self.tau_new and s_new - max(s_k, Estay) > self.tau_new:
            base = self._tempered(gi) if self.new_kappa > 0 else None
            self._commit(gi, cur, pend[:t_new])
            k = self._new_version(gi, pend[t_new:], base=base)
            self.active[gi] = k; pend.clear()
            return True
        if kb is not None and s_k - Estay > self.tau_switch:
            self._commit(gi, cur, pend[:t_k]); self._commit(gi, kb, pend[t_k:])
            self.active[gi] = kb; pend.clear()
            self.events.append((self.t, gi, 'switch', kb))
            return True
        return False

    def _cp_scores(self, gi, items, cur, dests):
        """For each dest: (max over tau of log p(items[:tau]|cur) + log p(items[tau:]|dest), argmax tau)."""
        n = len(items); nP = self.nP; g = len(self.groups[gi])
        Phi = np.stack([it[1] for it in items]); Y = np.stack([it[2] for it in items])
        Gi = Phi[:, :, :, None] * Phi[:, :, None, :]; Hi = Phi[:, :, :, None] * Y[:, None, None, :]; yi = Y ** 2
        z = lambda a: np.concatenate([np.zeros_like(a[:1]), np.cumsum(a, 0)])
        Gp, Hp, yp = z(Gi), z(Hi), z(yi)
        taus = np.arange(n)  # exact MAP change point (a step-2 grid biased decisions towards 'new', see PROPOSAL 6.6)
        e1 = self._seg_ev(gi, cur, Gp[taus], Hp[taus], yp[taus], taus.astype(float), g)
        out = {}
        for d in dests:
            e2 = self._seg_ev(gi, d, Gp[n] - Gp[taus], Hp[n] - Hp[taus], yp[n] - yp[taus],
                              (n - taus).astype(float), g)
            i = int(np.argmax(e1 + e2))
            out[d] = (float(e1[i] + e2[i]), int(taus[i]))
        return out

    def _seg_ev(self, gi, base, Gs, Hs, ys, ns, g):
        nP = self.nP
        if base is None and self.new_kappa > 0:
            b = self._tempered(gi); bG, bH, byy, bn, blse = b['G'], b['H'], b['yy'], b['n'], b['lse']
        elif base is None:
            bG, bH, byy, bn, blse = 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            v = self.versions[gi][base]; bG, bH, byy, bn = v['G'], v['H'], v['yy'], v['n']
            blse = self._post(gi, base)['lse']
        G = (bG + Gs).reshape(-1, self.F, self.F); H = (bH + Hs).reshape(-1, self.F, g)
        yy = np.repeat(byy + ys, nP, axis=0); nn = np.repeat(bn + ns, nP)
        lml, *_ = self._lml(G, H, yy, nn)
        lml = lml.reshape(len(ns), nP, g)
        return (logsumexp(self.logpi[None, :, None] + lml, axis=1) - blse).sum(1)

    def _split(self, gi, items, cur, dest):
        """MAP change point tau in [0, n-1]: items[:tau] from cur, items[tau:] from dest (None = fresh prior)."""
        n = len(items); nP = self.nP; g = len(self.groups[gi])
        Phi = np.stack([it[1] for it in items]); Y = np.stack([it[2] for it in items])
        Gi = Phi[:, :, :, None] * Phi[:, :, None, :]; Hi = Phi[:, :, :, None] * Y[:, None, None, :]; yi = Y ** 2
        z = lambda a: np.concatenate([np.zeros_like(a[:1]), np.cumsum(a, 0)])
        Gp, Hp, yp = z(Gi), z(Hi), z(yi)  # prefix sums, index tau = number of items in prefix
        taus = np.arange(0, n, 2)  # suffix non-empty; coarse grid (step 2) for speed

        def ev(base, Gs, Hs, ys, ns):
            if base is None and self.new_kappa > 0:
                b = self._tempered(gi); bG, bH, byy, bn, blse = b['G'], b['H'], b['yy'], b['n'], b['lse']
            elif base is None:
                bG, bH, byy, bn, blse = 0.0, 0.0, 0.0, 0.0, 0.0
            else:
                v = self.versions[gi][base]; bG, bH, byy, bn = v['G'], v['H'], v['yy'], v['n']
                blse = self._post(gi, base)['lse']
            G = (bG + Gs).reshape(-1, self.F, self.F); H = (bH + Hs).reshape(-1, self.F, g)
            yy = np.repeat(byy + ys, nP, axis=0); nn = np.repeat(bn + ns, nP)
            lml, *_ = self._lml(G, H, yy, nn)
            lml = lml.reshape(len(ns), nP, g)
            return (logsumexp(self.logpi[None, :, None] + lml, axis=1) - blse).sum(1)

        e1 = ev(cur, Gp[taus], Hp[taus], yp[taus], taus.astype(float))
        e2 = ev(dest, Gp[n] - Gp[taus], Hp[n] - Hp[taus], yp[n] - yp[taus], (n - taus).astype(float))
        return int(taus[np.argmax(e1 + e2)])

    def _merge_round(self):
        for gi in range(len(self.groups)):
            vers = self.versions[gi]
            if len(vers) < 2:
                continue
            for k in [k for k, v in vers.items() if v['touched']]:
                if k not in vers:
                    continue
                others = [k2 for k2 in vers if k2 != k]
                if not others:
                    break
                nP = self.nP; v = vers[k]
                G = np.concatenate([v['G'] + vers[k2]['G'] for k2 in others])
                H = np.concatenate([v['H'] + vers[k2]['H'] for k2 in others])
                yy = np.concatenate([np.broadcast_to(v['yy'] + vers[k2]['yy'], (nP, len(v['yy']))) for k2 in others])
                n = np.concatenate([np.full(nP, v['n'] + vers[k2]['n']) for k2 in others])
                lml, *_ = self._lml(G, H, yy, n)
                lk = self._post(gi, k)['lse']
                bf = [float((self._bma(lml[i * nP:(i + 1) * nP]) - lk - self._post(gi, k2)['lse']).sum())
                      for i, k2 in enumerate(others)]
                i = int(np.argmax(bf))
                if bf[i] > self.tau_merge:
                    k2 = others[i]
                    keep, gone = (min(k, k2), max(k, k2))
                    self._absorb(gi, keep, gone, bf[i])
            for v in vers.values():
                v['touched'] = False

    def _absorb(self, gi, keep, gone, bf):
        vers = self.versions[gi]
        a, b = vers[keep], vers.pop(gone)
        self.archive.append(dict(group=gi, id=gone, into=keep, t=self.t, logbf=bf, n=b['n'],
                                 G=b['G'].copy(), H=b['H'].copy(), yy=b['yy'].copy()))
        a['G'] = a['G'] + b['G']; a['H'] = a['H'] + b['H']; a['yy'] = a['yy'] + b['yy']; a['n'] += b['n']
        a['prov'] += b['prov']
        for key, c in b['counts'].items():
            a['counts'][key] = a['counts'].get(key, 0) + c
        a['cache'] = None; a['touched'] = True
        if self.active[gi] == gone:
            self.active[gi] = keep
        self.events.append((self.t, gi, 'merge', (gone, keep)))

    # ------------------------------------------------------------------ evaluation interface (read-only)
    def identify(self, S, Aa, S2):
        """Per-group MAP version for an identification window; does NOT modify the library."""
        Phi = self.fb(S, Aa)
        assign = []
        for gi, grp in enumerate(self.groups):
            if not self.versions[gi]:
                assign.append(None); continue
            items = [(None, Phi[:, i, :], S2[i, grp], None) for i in range(len(S))]
            Gw, Hw, yyw, nw = self._items_stats(items, len(grp))
            ks = self._candidates(gi, items, m=5)
            E = self._window_evidence(gi, ks, Gw, Hw, yyw, nw)
            assign.append(max(E, key=E.get))
        return assign

    def predict(self, S, Aa, assign=None):
        assign = self.active if assign is None else assign
        S = np.atleast_2d(S)
        Phi = self.fb(S, Aa)
        out = S.copy()
        for gi, grp in enumerate(self.groups):
            k = assign[gi]
            if k is None or k not in self.versions[gi]:
                continue
            c = self._post(gi, k)
            out[:, grp] = np.einsum('pnf,pfg,pg->ng', Phi, c['m'], np.exp(c['logw']))
        return out

    def adapted_predictor(self, S, Aa, S2):
        """End-to-end evaluation protocol: given an identification window from the target context."""
        if self.spawn:
            assign = self.identify(S, Aa, S2)
            return lambda X, U: self.predict(X, U, assign)
        # single-version learners absorb the identification window into a COPY of their statistics
        Phi = self.fb(S, Aa)
        clone = MechLibrary(**self.cfg)
        clone.fb = self.fb
        for gi, grp in enumerate(self.groups):
            v = self.versions[gi][self.active[gi]]
            clone.versions[gi][0] = dict(G=v['G'].copy(), H=v['H'].copy(), yy=v['yy'].copy(), n=v['n'], cache=None,
                                         counts={}, prov=[], born=0, touched=False)
            clone.active[gi] = 0
            clone._commit(gi, 0, [(None, Phi[:, i, :], S2[i, grp], None) for i in range(len(S))])
        return lambda X, U: clone.predict(X, U)

    # ------------------------------------------------------------------ accounting / persistence
    def n_modules(self):
        return sum(len(v) for v in self.versions)

    def modules_per_group(self):
        return [len(v) for v in self.versions]

    def storage_floats(self, include_archive=True):
        per = lambda g: self.nP * self.F * self.F + self.nP * self.F * g + g + 1
        tot = sum(per(len(self.groups[gi])) * len(vs) for gi, vs in enumerate(self.versions))
        if include_archive:
            tot += sum(per(len(self.groups[a['group']])) for a in self.archive)
        return int(tot)

    def purity(self):
        """Fraction of committed transitions whose version agrees with the version's majority TRUE mechanism
        (computed per target variable).  1.0 = no mis-attribution."""
        num = den = 0
        for gi, grp in enumerate(self.groups):
            for v in self.versions[gi].values():
                for jl in range(len(grp)):
                    cnt = {}
                    for key, c in v['counts'].items():
                        cnt[key[jl]] = cnt.get(key[jl], 0) + c
                    if cnt:
                        num += max(cnt.values()); den += sum(cnt.values())
        return num / max(den, 1)

    def save(self, path):
        arrs, meta = {}, dict(cfg=self.cfg, t=self.t, active=self.active, next_id=self.next_id, versions=[])
        for gi, vs in enumerate(self.versions):
            ids = sorted(vs)
            meta['versions'].append(ids)
            for k in ids:
                for f in ('G', 'H', 'yy'):
                    arrs[f'g{gi}_v{k}_{f}'] = vs[k][f]
                arrs[f'g{gi}_v{k}_n'] = np.array(vs[k]['n'])
        arrs['Om'], arrs['ph'] = self.fb.Om, self.fb.ph
        np.savez(path, meta=np.array(json.dumps(meta)), **arrs)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z['meta']))
        meta['cfg'].setdefault('cp_decide', False)  # libraries saved before the v2 rule existed are v1
        lib = cls(**meta['cfg'])
        assert np.array_equal(lib.fb.Om, z['Om']) and np.array_equal(lib.fb.ph, z['ph']), 'feature bank mismatch'
        lib.t, lib.active, lib.next_id = meta['t'], meta['active'], meta['next_id']
        for gi, ids in enumerate(meta['versions']):
            for k in ids:
                lib.versions[gi][k] = dict(G=z[f'g{gi}_v{k}_G'], H=z[f'g{gi}_v{k}_H'], yy=z[f'g{gi}_v{k}_yy'],
                                           n=float(z[f'g{gi}_v{k}_n']), cache=None, counts={}, prov=[], born=0,
                                           touched=False)
        return lib
