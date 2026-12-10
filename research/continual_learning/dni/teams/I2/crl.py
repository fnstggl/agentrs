"""Clonal Recombination Library (CRL) -- the core mechanism of PROPOSAL_I2 arch. A, boolean toy form.

State
  * raw inputs: pool indices 0..n_in-1
  * library units (memory cells): unit u = (parents, table); parents are earlier pool
    indices, table in {0,1}^(2^k), k<=3.  Units are appended, NEVER modified or deleted.
  * task heads: task -> pool index of a committed unit (or a provisional hypothesis)
  * open buffer: raw examples of tasks that are not yet committed (only those)

Learning a task (one "germinal-centre reaction")
  candidate receptors are formed by recombining existing pool members:
     f1 : table over 1 parent
     f2 : table over 2 parents                    (exhaustive, matmul counting)
     f3 : table over 3 parents                    (exhaustive, matmul counting)
     d2 : table over (h, c) where h = g(a, b) is a NEW hidden helper, g in 5 canonical gates
  affinity = Bayesian evidence:  L(cand) = sum_cells KT(n0, n1)  +  log2 #structures(class)
  (KT = Krichevsky-Trofimov marginal code length; the structure term is a uniform prior
  over the current pool, i.e. the library *is* the prior.)  Commit iff
        L_best + margin < L_null.
  On commit the helper (if any) and the head become frozen memory units (dedup by
  functional fingerprint: if an identical unit exists it is reused = secondary response).
  Otherwise the task stays OPEN: its examples are kept and the reaction is re-run when
  the library has grown (retroactive solution = backward transfer without interference).

Inference for task t evaluates only closure(head_t): bounded by the program, not by |library|.
"""
import math
import numpy as np
from scipy.special import gammaln

HELPER_GATES = [  # canonical 2-input helpers (complements are absorbed by the head table)
    lambda a, b: a & b,
    lambda a, b: a & (1 - b),
    lambda a, b: (1 - a) & b,
    lambda a, b: (1 - a) & (1 - b),
    lambda a, b: a ^ b,
]
HELPER_TABLES = [np.array(t, dtype=np.uint8) for t in
                 ([0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 1, 0])]


def kt_table(nmax):
    n0 = np.arange(nmax + 1)[:, None].astype(np.float64)
    n1 = np.arange(nmax + 1)[None, :].astype(np.float64)
    lp = gammaln(n0 + 0.5) + gammaln(n1 + 0.5) - math.log(math.pi) - gammaln(n0 + n1 + 1)
    return (-lp / math.log(2)).astype(np.float32)


class _Acc:
    """Accumulates per-cell label counts into a code length.
    lik='kt' : sum_cells KT(n0, n1)  (each cell an independent Bernoulli, Jeffreys prior)
    lik='det': deterministic table + ONE global noise rate:
               L = (#non-empty cells) + log2 C(K, E) + log2(K+1),   E = sum_cells min(n0, n1)
    """
    def __init__(self, crl, shape, K):
        self.c = crl; self.K = K
        self.L = np.zeros(shape, dtype=np.float32)
        self.E = np.zeros(shape, dtype=np.float32)
        self.NE = np.zeros(shape, dtype=np.float32)

    def add(self, n, n1):
        if self.c.lik == 'kt':
            self.L += self.c.KT[(n - n1).astype(np.int64), n1.astype(np.int64)]
        else:
            self.E += np.minimum(n1, n - n1)
            self.NE += (n > 0)

    def result(self):
        if self.c.lik == 'kt':
            return self.L
        return self.NE + self.c.LC[self.E.astype(np.int64)] + math.log2(self.K + 1)


def _log2comb(n, k):
    if n < k:
        return float('inf')
    return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) / math.log(2)


class CRL:
    def __init__(self, n_in, margin=8.0, use_library=True, grow=True, fan3=True, depth2=True,
                 retry=True, tau_close=0.12, lik='kt', admit='all', coop=False, prior='uniform', probe_n=1024, seed=0, kmax=512, d2_chunk=4000, f3_chunk=1500):
        self.n_in = n_in
        self.margin = margin
        self.use_library = use_library
        self.grow = grow
        self.fan3 = fan3
        self.depth2 = depth2
        self.retry = retry
        self.units = []            # list of (parents tuple, table uint8 array)
        self.unit_meta = []        # dict(origin='head'|'helper', task=...)
        rng = np.random.default_rng(10_000 + seed)
        self.probe = rng.integers(0, 2, size=(probe_n, n_in), dtype=np.uint8)
        self.probeF = [self.probe[:, i] for i in range(n_in)]
        self.fp = {}               # fingerprint bytes -> pool index (units only)
        self.heads = {}            # task -> ('unit', idx) | ('prov', spec) | ('const', bit)
        self.open = {}             # task -> (X, y)
        self.KT = kt_table(kmax)
        self.lik = lik
        self.LC = None
        self.d2_chunk = d2_chunk
        self.f3_chunk = f3_chunk
        self.log = []
        self.retro_solved = []
        self.upgrades = []
        self.reopened = []
        self.open_L = {}
        self.coop_log = []
        self.admit = admit
        self.prior = prior
        self.step = 0
        self.coop = coop
        self.seen_once = {}
        self.tau_close = tau_close

    # ------------------------------------------------------------------ pool evaluation
    @property
    def P(self):
        return self.n_in + (len(self.units) if self.use_library else 0)

    def features(self, X, upto=None):
        """N x P uint8 features: raw bits then library units in creation order."""
        X = X.astype(np.uint8)
        cols = [X[:, i] for i in range(self.n_in)]
        n_units = len(self.units) if upto is None else upto
        for (par, tab) in self.units[:n_units]:
            idx = np.zeros(X.shape[0], dtype=np.int64)
            for p in par:
                idx = idx * 2 + cols[p]
            cols.append(tab[idx])
        return np.stack(cols, axis=1)

    def _pool_features(self, X):
        F = self.features(X) if self.use_library else X.astype(np.uint8)
        return F

    # ------------------------------------------------------------------ prior over parents
    def _pcost(self, P):
        """Per-parent code length (bits).  'uniform': log2 P for every pool member (library dilutes raw
        inputs as it grows).  'compart': two-compartment prior -- 1 bit for raw-vs-library, then uniform
        inside the compartment, so learning from raw inputs never gets more expensive as the library grows."""
        if self.prior == 'uniform':
            return np.full(P, math.log2(P), dtype=np.float32)
        M = P - self.n_in
        if M <= 0:
            return np.full(P, math.log2(self.n_in), dtype=np.float32)
        c = np.empty(P, dtype=np.float32)
        c[:self.n_in] = 1 + math.log2(self.n_in)
        c[self.n_in:] = 1 + math.log2(M)
        return c

    # ------------------------------------------------------------------ search
    def _fit_table(self, cols, y):
        k = len(cols)
        idx = np.zeros(len(y), dtype=np.int64)
        for c in cols:
            idx = idx * 2 + c.astype(np.int64)
        n1 = np.bincount(idx, weights=y, minlength=2 ** k)
        n = np.bincount(idx, minlength=2 ** k)
        prior = 1 if y.mean() > 0.5 else 0
        tab = np.where(n == 0, prior, (n1 * 2 > n).astype(np.int64)).astype(np.uint8)
        return tab

    def search(self, X, y):
        """Return best candidate dict and the null code length."""
        F = self._pool_features(X)
        K, P = F.shape
        KT = self.KT
        Ff = F.astype(np.float32)
        yf = y.astype(np.float32)
        Y = float(yf.sum())
        cls_bits = math.log2(5)
        self.LC = np.array([_log2comb(K, e) for e in range(K + 1)], dtype=np.float32)
        a0 = _Acc(self, (1,), K); a0.add(np.array([K], np.float32), np.array([Y], np.float32))
        L_null = float(a0.result()[0]) + cls_bits
        best = dict(L=L_null, cls='null')

        s = Ff.sum(0)
        Fy = Ff * yf[:, None]
        sy = Fy.sum(0)

        # f1
        n1c = sy; nc = s
        a1 = _Acc(self, (P,), K)
        a1.add(nc, n1c); a1.add(K - nc, Y - n1c)
        pc = self._pcost(P)
        cp = self.prior == 'compart'
        L1 = a1.result() + (pc if cp else math.log2(P)) + cls_bits
        i = int(np.argmin(L1))
        if L1[i] < best['L']:
            best = dict(L=float(L1[i]), cls='f1', parents=(i,))

        # f2 (all pairs i<j)
        n11 = Ff.T @ Ff
        n11y = Fy.T @ Ff
        L2 = self._cells2(n11, n11y, s, sy, s, sy, K, Y)
        L2 = L2 + ((pc[:, None] + pc[None, :] - 1) if cp else _log2comb(P, 2)) + cls_bits
        L2[np.tril_indices(P)] = np.inf
        flat = int(np.argmin(L2))
        if L2.flat[flat] < best['L']:
            a, b = divmod(flat, P)
            best = dict(L=float(L2.flat[flat]), cls='f2', parents=(a, b))

        # f3 (all triples i<j<l), chunked over pairs
        if self.fan3 and P >= 3:
            ii, jj = np.triu_indices(P, k=1)
            struct3 = _log2comb(P, 3) + cls_bits
            larange = np.arange(P)
            for st in range(0, len(ii), self.f3_chunk):
                pi, pj = ii[st:st + self.f3_chunk], jj[st:st + self.f3_chunk]
                A = Ff[:, pi]; B = Ff[:, pj]
                acc3 = _Acc(self, (len(pi), P), K)
                for fa in ((A * B), (A * (1 - B)), ((1 - A) * B), ((1 - A) * (1 - B))):
                    cnt = fa.sum(0)                     # pairs
                    cnty = (fa * yf[:, None]).sum(0)
                    c1 = fa.T @ Ff                      # pairs x P  (l = 1)
                    c1y = (fa * yf[:, None]).T @ Ff
                    acc3.add(c1, c1y)
                    acc3.add(cnt[:, None] - c1, cnty[:, None] - c1y)
                Ltot = acc3.result()
                Ltot[larange[None, :] <= pj[:, None]] = np.inf
                Ltot += (pc[pi][:, None] + pc[pj][:, None] + pc[None, :] - math.log2(6) + cls_bits) if cp else struct3
                flat = int(np.argmin(Ltot))
                if Ltot.flat[flat] < best['L']:
                    r, l = divmod(flat, P)
                    best = dict(L=float(Ltot.flat[flat]), cls='f3',
                                parents=(int(pi[r]), int(pj[r]), int(l)))

        # d2: head over (h, c), h = g(a,b) new helper
        if self.depth2 and P >= 3:
            ii, jj = np.triu_indices(P, k=1)
            struct_d2 = math.log2(5) + _log2comb(P, 2) + math.log2(P) + cls_bits
            Fi = F[:, ii]; Fj = F[:, jj]
            Hs = []
            for g in HELPER_GATES:
                Hs.append(g(Fi, Fj))
            H = np.concatenate(Hs, axis=1).astype(np.float32)   # K x (5*npairs)
            npairs = len(ii)
            for st in range(0, H.shape[1], self.d2_chunk):
                Hc = H[:, st:st + self.d2_chunk]
                hs = Hc.sum(0); Hy = Hc * yf[:, None]; hsy = Hy.sum(0)
                m11 = Hc.T @ Ff
                m11y = Hy.T @ Ff
                Ld = self._cells2(m11, m11y, hs, hsy, s, sy, K, Y)
                if cp:
                    cols = np.arange(st, st + Hc.shape[1]) % npairs
                    Ld += (pc[ii[cols]] + pc[jj[cols]] - 1 + math.log2(5))[:, None] + pc[None, :] + cls_bits
                else:
                    Ld += struct_d2
                flat = int(np.argmin(Ld))
                if Ld.flat[flat] < best['L']:
                    r, c = divmod(flat, P)
                    col = st + r
                    g, pr = divmod(col, npairs)
                    best = dict(L=float(Ld.flat[flat]), cls='d2',
                                helper=(g, int(ii[pr]), int(jj[pr])), parents=('h', int(c)))
        best['L_null'] = L_null
        best['K'] = K
        best['P'] = P
        return best, F

    def _cells2(self, n11, n11y, sa, say, sb, sby, K, Y):
        KT = self.KT
        n10 = sa[:, None] - n11; n10y = say[:, None] - n11y
        n01 = sb[None, :] - n11; n01y = sby[None, :] - n11y
        n00 = K - n11 - n10 - n01; n00y = Y - n11y - n10y - n01y
        acc = _Acc(self, n11.shape, K)
        acc.add(n11, n11y); acc.add(n10, n10y); acc.add(n01, n01y); acc.add(n00, n00y)
        return acc.result()

    # ------------------------------------------------------------------ hypotheses
    def _materialise(self, best, F, y):
        """Turn a search result into a list of new unit specs [(parents, table, origin)] where
        parent 'h' refers to the helper created just before the head."""
        if best['cls'] == 'null':
            return None
        if best['cls'] in ('f1', 'f2', 'f3'):
            par = best['parents']
            tab = self._fit_table([F[:, p] for p in par], y)
            return [(tuple(par), tab, 'head')]
        g, a, b = best['helper']
        h = HELPER_GATES[g](F[:, a], F[:, b])
        c = best['parents'][1]
        tab = self._fit_table([h, F[:, c]], y)
        return [((a, b), HELPER_TABLES[g].copy(), 'helper'), (('h', c), tab, 'head')]

    def _add_unit(self, par, tab, meta):
        """Append a frozen unit unless an identical function exists; return pool index."""
        cols = [self.probeF[p] for p in par]
        idx = np.zeros(self.probe.shape[0], dtype=np.int64)
        for c in cols:
            idx = idx * 2 + c
        v = tab[idx].astype(np.uint8)
        key = v.tobytes()
        if key in self.fp:
            return self.fp[key], False
        if v.min() == v.max():   # constant: not a useful unit
            return None, False
        self.units.append((tuple(int(p) for p in par), tab))
        meta = dict(meta); meta['step'] = self.step
        self.unit_meta.append(meta)
        self.probeF.append(v)
        pidx = self.n_in + len(self.units) - 1
        self.fp[key] = pidx
        return pidx, True

    def _commit(self, task, specs):
        new = 0
        hidx = None
        head = None
        for (par, tab, origin) in specs:
            par = tuple(hidx if p == 'h' else p for p in par)
            idx, created = self._add_unit(par, tab, dict(origin=origin, task=task))
            new += int(created)
            if origin == 'helper':
                hidx = idx
                if idx is None:
                    return None, 0
            else:
                head = idx
        return head, new

    # ------------------------------------------------------------------ API
    def _ref_length(self, task, X, y, P):
        """Code length of the task's current committed head used as a 1-parent table."""
        kind, h = self.heads[task]
        v = self.features(X)[:, h].astype(np.int64)
        K = len(y); KT = self.KT
        n1 = int(v.sum()); n1y = int((v * y).sum()); Y = int(y.sum())
        a = _Acc(self, (1,), K)
        a.add(np.array([n1], np.float32), np.array([n1y], np.float32))
        a.add(np.array([K - n1], np.float32), np.array([Y - n1y], np.float32))
        cost = float(self._pcost(P)[h]) if self.prior == 'compart' else math.log2(P)
        return float(a.result()[0]) + cost + math.log2(5)

    def _react(self, task, X, y):
        """One germinal-centre reaction (search -> select -> maybe commit -> close/keep open)."""
        best, F = self.search(X, y)
        cur = self.heads.get(task)
        has_unit = cur is not None and cur[0] == 'unit'
        if has_unit:
            L_ref = self._ref_length(task, X, y, best['P'])
            same = best['cls'] == 'f1' and self.use_library and best['parents'][0] == cur[1]
            improve = (not same) and best['cls'] != 'null' and best['L'] + self.margin < L_ref
        else:
            L_ref = best['L_null']
            improve = best['cls'] != 'null' and best['L'] + self.margin < L_ref
        new_units = 0
        if improve and self.grow and self.admit == 'strict':
            # only high-affinity hypotheses may become reusable library units
            if float((self._eval_specs(self._materialise(best, F, y), F) != y).mean()) > self.tau_close:
                improve = False
        if improve and self.grow:
            specs = self._materialise(best, F, y)
            head, new_units = self._commit(task, specs)
            if head is not None:
                if has_unit and head != cur[1]:
                    self.upgrades.append(dict(task=task, old=int(cur[1]), new=int(head), cls=best['cls']))
                elif not has_unit and task in self.open and self.seen_once.get(task):
                    self.retro_solved.append(dict(task=task, at_lib=len(self.units), cls=best['cls']))
                self.heads[task] = ('unit', head)
                has_unit = True
        if not has_unit:
            specs = self._materialise(best, F, y) if best['cls'] != 'null' else None
            self.heads[task] = ('const', int(y.mean() > 0.5)) if specs is None else ('prov', specs)
            self.open[task] = (X, y)
        else:
            err = float((self.features(X)[:, self.heads[task][1]] != y).mean())
            if err <= self.tau_close:
                self.open.pop(task, None)          # high-affinity: terminal (plasma-cell-like), data dropped
            else:
                self.open[task] = (X, y)           # low-affinity memory: keeps re-entering reactions
        self.seen_once[task] = True
        if task in self.open:
            if self.heads[task][0] == 'unit':
                self.open_L[task] = self._ref_length(task, X, y, self.P)
            else:
                self.open_L[task] = best['L_null']      # uncommitted: currently coded by the null model
        return best, improve, new_units

    def _eval_specs(self, specs, F):
        hcol, out = None, None
        for (par, tab, origin) in specs:
            cols = [hcol if p == 'h' else F[:, p] for p in par]
            idx = np.zeros(F.shape[0], dtype=np.int64)
            for c in cols:
                idx = idx * 2 + c.astype(np.int64)
            if origin == 'helper':
                hcol = tab[idx]
            else:
                out = tab[idx]
        return out

    def sleep(self, max_new=3):
        """Cooperative funding of a sub-ability = COALITION COMMIT (offline consolidation).
        For every candidate helper h = g(a,b) and every open task t, the best head over (h, c)
        gives code length L_t(h) (head charged log2 C(P+1,2), as in the normal search).
        gain_t = Lref_t - L_t(h), Lref_t = current committed code length of t (null if none).
        Joint model {h + heads of all clients with gain_t > 0} is accepted iff
              sum_t gain_t - cost(h) > margin,   cost(h) = log2(5 C(P,2)),
        even when no single client could pay for h alone.  Helper and client heads are then
        committed together (old units untouched; clients' head pointers move)."""
        made = 0
        while made < max_new and len(self.open) >= 2 and self.grow and self.use_library:
            P = self.P
            ii, jj = np.triu_indices(P, k=1)
            npairs = len(ii)
            G = np.zeros(5 * npairs, dtype=np.float32)
            npos = np.zeros(5 * npairs, dtype=np.int32)
            pc = self._pcost(P)
            if self.prior == 'compart':
                M1 = P - self.n_in + 1
                pc_after = np.where(np.arange(P) < self.n_in, 1 + math.log2(self.n_in), 1 + math.log2(M1)).astype(np.float32)
                head_cost_vec = (1 + math.log2(M1)) + pc_after - 1 + math.log2(5)
            head_cost = _log2comb(P + 1, 2) + math.log2(5)
            per = {}
            for t, (X, y) in self.open.items():
                F = self._pool_features(X)
                K = len(y)
                self.LC = np.array([_log2comb(K, e) for e in range(K + 1)], dtype=np.float32)
                Ff = F.astype(np.float32); yf = y.astype(np.float32); Y = float(yf.sum())
                s = Ff.sum(0); sy = (Ff * yf[:, None]).sum(0)
                H = np.concatenate([g(F[:, ii], F[:, jj]) for g in HELPER_GATES], axis=1).astype(np.float32)
                Lmin = np.empty(H.shape[1], dtype=np.float32)
                Carg = np.empty(H.shape[1], dtype=np.int64)
                for st in range(0, H.shape[1], self.d2_chunk):
                    Hc = H[:, st:st + self.d2_chunk]
                    Hy = Hc * yf[:, None]
                    Ld = self._cells2(Hc.T @ Ff, Hy.T @ Ff, Hc.sum(0), Hy.sum(0), s, sy, K, Y)
                    if self.prior == 'compart':
                        Ld = Ld + head_cost_vec[None, :] - head_cost
                    Lmin[st:st + self.d2_chunk] = Ld.min(1)
                    Carg[st:st + self.d2_chunk] = Ld.argmin(1)
                Lmin += head_cost
                gain = np.maximum(0.0, self.open_L.get(t, -np.inf) - Lmin)
                G += gain
                npos += gain > 0
                per[t] = (gain, Carg)
            if self.prior == 'compart':
                G -= np.concatenate([pc[ii] + pc[jj] - 1 + math.log2(5)] * 5)
            else:
                G -= math.log2(5) + _log2comb(P, 2)
            G[npos < 2] = -np.inf
            b = int(np.argmax(G))
            if not np.isfinite(G[b]) or G[b] <= self.margin:
                break
            g, pr = divmod(b, npairs)
            hidx, created = self._add_unit((int(ii[pr]), int(jj[pr])), HELPER_TABLES[g].copy(),
                                           dict(origin='coop', task=None, gain=float(G[b]), clients=int(npos[b])))
            if not created:
                break
            clients = []
            for t, (gain, Carg) in per.items():
                if gain[b] <= 0:
                    continue
                X, y = self.open[t]
                F = self.features(X)
                c = int(Carg[b])
                tab = self._fit_table([F[:, hidx], F[:, c]], y)
                old = self.heads.get(t)
                idx, _ = self._add_unit((hidx, c), tab, dict(origin='head', task=t))
                if idx is None:
                    continue
                if old is not None and old[0] == 'unit':
                    self.upgrades.append(dict(task=t, old=int(old[1]), new=int(idx), cls='coop'))
                else:
                    self.retro_solved.append(dict(task=t, at_lib=len(self.units), cls='coop'))
                self.heads[t] = ('unit', idx)
                err = float((self.features(X)[:, idx] != y).mean())
                if err <= self.tau_close:
                    self.open.pop(t, None)
                else:
                    self.open_L[t] = self._ref_length(t, X, y, self.P)
                clients.append(int(t))
            self.coop_log.append(dict(unit=int(hidx), gain=float(G[b]), clients=clients, lib=len(self.units)))
            made += 1
            self._retry_open()
        return made

    def learn_task(self, task, X, y):
        self.step += 1
        best, improve, new_units = self._react(task, X, y)
        rec = dict(task=task, cls=best['cls'], L=best['L'], L_null=best['L_null'],
                   accepted=bool(improve and self.grow), P=best['P'], new_units=new_units,
                   lib=len(self.units), open=task in self.open)
        self.log.append(rec)
        if new_units > 0 and self.retry:
            self._retry_open(exclude=task)
        if self.coop:
            rec['coop_new'] = self.sleep()
        return rec

    def revisit(self, task, X, y):
        """Task seen again with fresh data.  Open task: pool the data and re-react.
        Closed task: surveillance -- if the frozen head fails on the new data (err > tau) the task
        is re-opened with the new data (the old unit is NOT modified; a better head may supersede it)."""
        if task in self.open:
            X0, y0 = self.open[task]
            X = np.concatenate([X0, X]); y = np.concatenate([y0, y])
        else:
            kind, h = self.heads[task]
            if kind == 'unit' and float((self.features(X)[:, h] != y).mean()) <= self.tau_close:
                self.log.append(dict(task=task, revisit='verified'))
                return
            self.reopened.append(int(task))
        best, improve, new_units = self._react(task, X, y)
        self.log.append(dict(task=task, revisit='react', cls=best['cls'], accepted=bool(improve and self.grow)))
        if new_units > 0 and self.retry:
            self._retry_open(exclude=task)
        if self.coop:
            self.sleep()

    def _retry_open(self, exclude=None):
        changed = True
        passes = 0
        while changed and passes < 10:
            changed = False
            passes += 1
            for t in list(self.open.keys()):
                if t == exclude:
                    continue
                X, y = self.open[t]
                _, _, new_units = self._react(t, X, y)
                if new_units > 0:
                    changed = True

    def predict(self, task, X, F=None):
        if F is None:
            F = self.features(X)
        kind, v = self.heads[task]
        if kind == 'const':
            return np.full(X.shape[0], v, dtype=np.uint8)
        if kind == 'unit':
            return F[:, v]
        # provisional
        hcol = None
        out = None
        for (par, tab, origin) in v:
            cols = [hcol if p == 'h' else F[:, p] for p in par]
            idx = np.zeros(X.shape[0], dtype=np.int64)
            for c in cols:
                idx = idx * 2 + c.astype(np.int64)
            val = tab[idx]
            if origin == 'helper':
                hcol = val
            else:
                out = val
        return out

    # ------------------------------------------------------------------ diagnostics
    def closure_size(self, pidx):
        seen = set()
        stack = [pidx]
        while stack:
            p = stack.pop()
            if p < self.n_in or p in seen:
                continue
            seen.add(p)
            stack.extend(self.units[p - self.n_in][0])
        return len(seen)

    def closure_units(self, pidx):
        seen = set(); stack = [pidx]
        while stack:
            p = stack.pop()
            if p < self.n_in or p in seen:
                continue
            seen.add(p); stack.extend(self.units[p - self.n_in][0])
        return seen

    def task_closure(self, task):
        kind, v = self.heads[task]
        if kind == 'unit':
            return self.closure_size(v)
        if kind == 'const':
            return 0
        tot = 0
        for (par, tab, origin) in v:
            tot += 1 + sum(self.closure_size(p) for p in par if p != 'h')
        return tot
