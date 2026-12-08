"""Additive Evidence Network (AEN) -- minimal CPU prototype (proposal X1).

State that persists = an append-only *feature ledger* (immutable feature families + a registry of
materialised features) and an *evidence* record that is a commutative-monoid statistic of the data:
    A = sum_n phi(x_n) phi(x_n)^T   (sparse, symmetric),  b = sum_n phi(x_n) y_n,  n,  sum y^2.
Weights are a *materialised view*: w = (A + lam I)^{-1} b, recomputed on demand.

Features are multi-resolution tile codes on (fixed) linear views u = (x - c) P / s of the input.
A feature is materialised the first time any sample activates it, so its historical activation
is exactly zero and zero-padding its statistics is exact (Prop. 2 in PROPOSAL.md).
New families (e.g. learned views) are admitted by a transaction with one of three admission modes:
  'log'  exact backfill over the append-only experience log,
  'res'  unbiased reservoir estimate of the historical blocks (approximate),
  'zero' zero-padding (approximate unless the family is silent on all past data).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class TilingFamily:
    """Immutable multi-resolution tile-coding family on the linear view u = ((x - c) @ P) / s."""

    def __init__(self, fid, P, c, s, widths, n_tilings, seed, level_values=None, kind="tile"):
        """kind='tile': one-hot cell indicators (piecewise-constant basis).
        kind='hat' : multilinear hat functions on the grid corners (partition of unity, continuous
                     piecewise-multilinear basis, as in multiresolution grid encodings); 2^r active per grid."""
        self.kind = str(kind)
        self.fid = fid
        self.P = np.asarray(P, dtype=float)
        self.c = np.asarray(c, dtype=float)
        self.s = np.asarray(s, dtype=float)
        self.widths = [float(w) for w in widths]
        self.L = int(n_tilings)
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        r = self.P.shape[1]
        self.offsets = [rng.uniform(0.0, w, size=(self.L, r)) for w in self.widths]
        self.level_values = list(level_values) if level_values is not None else [1.0] * len(self.widths)

    def coords(self, X):
        return ((X - self.c) @ self.P) / self.s

    def n_active(self):
        return self.L * len(self.widths) * (2 ** self.P.shape[1] if self.kind == "hat" else 1)

    def state(self):
        return dict(fid=self.fid, P=self.P, c=self.c, s=self.s, widths=np.array(self.widths), L=self.L,
                    seed=self.seed, level_values=np.array(self.level_values), kind=self.kind)

    @staticmethod
    def from_state(d):
        return TilingFamily(str(d["fid"]), d["P"], d["c"], d["s"], list(d["widths"]), int(d["L"]),
                            int(d["seed"]), list(d["level_values"]), kind=str(d.get("kind", "tile")))


class AEN:
    def __init__(self, families, lam=1.0, keep_log=False, solver="cg", cg_rtol=1e-12):
        self.families = list(families)
        self.lam = float(lam)
        self.index = {("bias",): 0}
        self.n_feat = 1
        self.A = sp.csr_matrix((1, 1))
        self.b = np.zeros(1)
        self.w = np.zeros(1)
        self.n = 0
        self.yy = 0.0
        self.keep_log = keep_log
        self.logX, self.logy = [], []
        self.solver = solver
        self.cg_rtol = cg_rtol
        self.dirty = True
        self.last_solve_info = {}

    # ------------------------------------------------------------------ features
    def features(self, X, grow, fams=None, bias=True):
        """Sparse design matrix (n x n_feat). Unmaterialised features are dropped when grow=False
        (their exact ridge weight is 0 because they have no evidence)."""
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        fams = self.families if fams is None else fams
        rows, cols, vals = [], [], []
        if bias:
            rows.append(np.arange(n)); cols.append(np.zeros(n, dtype=np.int64)); vals.append(np.ones(n))
        for fam in fams:
            U = fam.coords(X)
            for l, wdt in enumerate(fam.widths):
                v = fam.level_values[l]
                for k in range(fam.L):
                    G = (U + fam.offsets[l][k]) / wdt
                    base = np.floor(G).astype(np.int64)
                    if fam.kind == "hat":
                        r_ = U.shape[1]
                        fr = G - base
                        bits = ((np.arange(2 ** r_)[:, None] >> np.arange(r_)[None, :]) & 1)  # (2^r, r)
                        cells = (base[:, None, :] + bits[None, :, :]).reshape(-1, r_)
                        wts = np.prod(np.where(bits[None, :, :] == 1, fr[:, None, :], 1.0 - fr[:, None, :]), axis=2).reshape(-1)
                        rid = np.repeat(np.arange(n), 2 ** r_)
                        keep = wts > 0
                        cells, wts, rid = cells[keep], wts[keep], rid[keep]
                    else:
                        cells, wts, rid = base, np.ones(n), np.arange(n)
                    uniq, inv = np.unique(cells, axis=0, return_inverse=True)
                    inv = inv.reshape(-1)
                    ids = np.empty(len(uniq), dtype=np.int64)
                    for j, row in enumerate(map(tuple, uniq.tolist())):
                        key = (fam.fid, l, k) + row
                        idx = self.index.get(key)
                        if idx is None:
                            if grow:
                                idx = self.n_feat
                                self.index[key] = idx
                                self.n_feat += 1
                            else:
                                idx = -1
                        ids[j] = idx
                    col = ids[inv]
                    m = col >= 0
                    rows.append(rid[m]); cols.append(col[m]); vals.append(v * wts[m])
        r = np.concatenate(rows); c = np.concatenate(cols); d = np.concatenate(vals)
        return sp.csr_matrix((d, (r, c)), shape=(n, self.n_feat))

    def _grow_state(self):
        D = self.n_feat
        if self.A.shape[0] < D:
            self.A.resize((D, D))
            self.b = np.concatenate([self.b, np.zeros(D - len(self.b))])
            self.w = np.concatenate([self.w, np.zeros(D - len(self.w))])

    # ------------------------------------------------------------------ evidence
    def observe(self, X, y):
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float).reshape(-1)
        Phi = self.features(X, grow=True)
        self._grow_state()
        self.A = (self.A + (Phi.T @ Phi)).tocsr()
        self.b = self.b + Phi.T @ y
        self.n += len(y)
        self.yy += float(y @ y)
        if self.keep_log:
            self.logX.append(X.copy()); self.logy.append(y.copy())
        self.dirty = True

    def train_task(self, X, y):
        self.observe(X, y)

    def solve(self):
        if not self.dirty:
            return self.w
        D = self.n_feat
        M = (self.A + self.lam * sp.identity(D, format="csr")).tocsr()
        if self.solver == "direct":
            self.w = spla.spsolve(M.tocsc(), self.b)
            self.last_solve_info = {"solver": "direct"}
        else:
            diag = M.diagonal()
            pre = spla.LinearOperator((D, D), matvec=lambda v: v / diag)
            it = [0]

            def cb(_):
                it[0] += 1
            w, info = spla.cg(M, self.b, x0=self.w.copy(), rtol=self.cg_rtol, atol=0.0, maxiter=20000, M=pre,
                              callback=cb)
            res = np.linalg.norm(M @ w - self.b) / max(np.linalg.norm(self.b), 1e-300)
            self.w = w
            self.last_solve_info = {"solver": "cg", "info": int(info), "iters": it[0], "rel_residual": float(res)}
        self.dirty = False
        return self.w

    def predict(self, X):
        self.solve()
        Phi = self.features(X, grow=False)
        return Phi @ self.w[: Phi.shape[1]]

    # ------------------------------------------------------------------ growth by transaction
    def snapshot(self):
        return dict(families=list(self.families), index=dict(self.index), n_feat=self.n_feat, A=self.A.copy(),
                    b=self.b.copy(), w=self.w.copy(), dirty=self.dirty)

    def restore(self, s):
        self.families = s["families"]; self.index = s["index"]; self.n_feat = s["n_feat"]
        self.A = s["A"]; self.b = s["b"]; self.w = s["w"]; self.dirty = s["dirty"]

    def admit(self, fam, mode, X=None, y=None, n_hist=None):
        """Append an immutable family. mode in {'log','res','zero'} (see module docstring)."""
        old_fams = list(self.families)
        old_D = self.n_feat
        self.families.append(fam)
        if mode == "zero":
            self.dirty = True
            return
        if mode == "log":
            X = np.concatenate(self.logX); y = np.concatenate(self.logy); scale = 1.0
        elif mode == "res":
            scale = float(n_hist) / len(y)
        else:
            raise ValueError(mode)
        Phi_old = self.features(X, grow=False, fams=old_fams, bias=True)  # all old feats on hist data exist
        Phi_new = self.features(X, grow=True, fams=[fam], bias=False)
        D = self.n_feat
        Phi_old = Phi_old[:, :old_D] if Phi_old.shape[1] > old_D else Phi_old
        Phi_new = Phi_new[:, old_D:D]
        C = (Phi_new.T @ Phi_old) * scale          # (m x old_D)
        N = (Phi_new.T @ Phi_new) * scale          # (m x m)
        bn = (Phi_new.T @ y) * scale
        A_old = self.A[:old_D, :old_D] if self.A.shape[0] > old_D else self.A
        self.A = sp.bmat([[A_old, C.T], [C, N]], format="csr")
        self.b = np.concatenate([self.b[:old_D], bn])
        self.w = np.concatenate([self.w[:old_D], np.zeros(D - old_D)])
        self.dirty = True

    # ------------------------------------------------------------------ accounting / persistence
    def memory(self):
        Au = sp.triu(self.A)
        n_keys_ints = sum(len(k) for k in self.index)
        return {"n_features": int(self.n_feat), "A_nnz_upper": int(Au.nnz), "evidence_floats": int(Au.nnz + 2 * self.n_feat),
                "registry_ints": int(n_keys_ints + self.n_feat + Au.nnz),  # keys + csr indices
                "log_floats": int(sum(x.size + len(yy) for x, yy in zip(self.logX, self.logy)))}

    def save(self, path):
        A = self.A.tocsr()
        keys = list(self.index.keys())
        fam_states = [f.state() for f in self.families]
        np.savez_compressed(path, A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=np.array(A.shape),
                            b=self.b, n=self.n, yy=self.yy, lam=self.lam,
                            keys=np.array([repr(k) for k in keys]), vals=np.array([self.index[k] for k in keys]),
                            fams=np.array([repr({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in s.items()})
                                           for s in fam_states]))

    @staticmethod
    def load(path, solver="cg"):
        import ast
        z = np.load(path, allow_pickle=False)
        fams = []
        for s in z["fams"]:
            d = ast.literal_eval(str(s))
            d = {k: (np.array(v) if isinstance(v, list) else v) for k, v in d.items()}
            fams.append(TilingFamily.from_state(d))
        m = AEN(fams, lam=float(z["lam"]), solver=solver)
        m.index = {ast.literal_eval(str(k)): int(v) for k, v in zip(z["keys"], z["vals"])}
        m.n_feat = len(m.index)
        m.A = sp.csr_matrix((z["A_data"], z["A_indices"], z["A_indptr"]), shape=tuple(z["A_shape"]))
        m.b = z["b"].copy(); m.w = np.zeros(m.n_feat); m.n = int(z["n"]); m.yy = float(z["yy"])
        m.dirty = True
        return m


def joint_ridge_reference(model, X, y, Xtests, iter_lim=50000):
    """Independent path: never forms A. Builds the design matrix of ALL data in one shot with the model's final
    feature ledger and solves min ||Phi w - y||^2 + lam ||w||^2 by LSQR (damp = sqrt(lam))."""
    Phi = model.features(X, grow=False)
    out = spla.lsqr(Phi, y, damp=np.sqrt(model.lam), atol=1e-15, btol=1e-15, conlim=1e12, iter_lim=iter_lim)
    w = out[0]
    info = {"lsqr_istop": int(out[1]), "lsqr_iters": int(out[2])}
    return [model.features(Xt, grow=False) @ w for Xt in Xtests], info
