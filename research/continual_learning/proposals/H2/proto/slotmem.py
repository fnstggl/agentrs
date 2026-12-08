"""H2: Protected Slot Memory (PSM) — a product-key sparse memory layer whose protected computations are bit-identical
by construction.

Model (one bank b):   y_b(x) = sum_{h<H} sum_{j<k} w_{b,h,j}(x) * V_b[ I_{b,h,j}(x) ]
  * address  A_b(x) = (I_b(x), w_b(x)):  q = query_b(x) (row-local, batch-invariant kernel), per head two half-queries,
    L2-normalised, scored against two frozen sub-key codebooks (n sub-keys each, N = n^2 slots), exact product-key
    top-k (Lample et al. 2019 construction, as in facebookresearch/memory lingua/product_key/memory.py:330-380),
    deterministic tie-break (stable sort, lowest index first), weights = softmax(score / tau) or uniform.
  * values   V_b in R^{N x out}: the ONLY state that learning changes inside a bank.
  * gates    (growth) g_0 = 1,  g_b(x) = g_{b-1}(x) * [ F_{b-1}(x) not subset of L_{b-1} ]   (L = locked slots of a
    SEALED bank, F = footprint = set of slot ids read by x).   y(x) = sum_b g_b(x) y_b(x)  (evaluated with np.where so
    that a closed gate is a bitwise no-op).

Learning (fast timescale): residual writes into the NEWEST bank only, restricted to admissible coordinates
  * mode "bitwise":   coordinates = F(x) minus locked slots (write mask);
  * mode "nullspace": coordinates = F(x), projected onto the null space of the linear constraints
                      sum_{s in F(p)} w_p,s dV[s] = 0 of every protected probe p touching F(x)  (exact in R, ~ulp in fp);
  * mode "none":      no protection (values-only sparse writes; the sparse-memory-finetuning analogue).
  The write is the minimum-norm ridge correction  dV = eta * A^T (A A^T + lam I)^{-1} R  on the batch (or an SGD step).
Consolidation (slow timescale, at task end or every `protect_every` samples): protect verified probes (lock their
footprints / register constraints); if the locked fraction of the newest bank exceeds rho_seal, seal it and grow a
new bank (fresh frozen address map, zero values).

Everything is float64 numpy. Nothing here imports torch.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from clr.core import BaseLearner  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# Batch-invariant, row-local kernels (OpenBLAS GEMM is NOT batch-invariant: see exp_drift.py / PROPOSAL §3.4)
# ---------------------------------------------------------------------------------------------------------------------
def bi_matmul(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """out[r, j] = sum_i X[r, i] * W[i, j], accumulated sequentially in i with separate IEEE multiply and add.
    Each output element depends only on row r of X and on W (no blocking, no FMA, no threads) -> batch-invariant."""
    X = np.asarray(X, np.float64)
    out = np.zeros((X.shape[0], W.shape[1]), np.float64)
    for i in range(X.shape[1]):
        out += X[:, i:i + 1] * W[i]
    return out


def seq_rowsum(A: np.ndarray) -> np.ndarray:
    """Sequential (left-to-right) row sum: fixed summation order independent of the batch."""
    s = np.zeros(A.shape[0], np.float64)
    for j in range(A.shape[1]):
        s += A[:, j]
    return s


def _hash_arrays(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------------------
# Frozen address map
# ---------------------------------------------------------------------------------------------------------------------
class Addresser:
    """Frozen query map + product keys + exact top-k + weights. Immutable after construction (versioned by hash)."""

    def __init__(self, in_dim: int, heads: int = 2, n_sub: int = 256, dk: int = 32, k: int = 4, tau: float = 0.1,
                 weights: str = "softmax", seed: int = 0, query_layers: Optional[list] = None,
                 in_shift: Optional[np.ndarray] = None, in_scale: Optional[np.ndarray] = None):
        assert dk % 2 == 0 and k <= n_sub
        self.in_dim, self.heads, self.n_sub, self.dk, self.k = in_dim, heads, n_sub, dk, k
        self.tau, self.weights, self.seed = float(tau), weights, seed
        self.N = n_sub * n_sub
        rng = np.random.default_rng(seed)
        if query_layers is None:
            self.layers = [(rng.standard_normal((in_dim, heads * dk)) / np.sqrt(in_dim), np.zeros(heads * dk))]
            self.learned_query = False
        else:
            self.layers = [(np.asarray(W, np.float64).copy(), np.asarray(b, np.float64).copy()) for W, b in query_layers]
            self.learned_query = True
            _ = rng.standard_normal((in_dim, heads * dk))     # keep the key stream identical to the random-query case
        K = rng.standard_normal((heads, 2, n_sub, dk // 2))
        K /= np.sqrt((K * K).sum(-1, keepdims=True))
        self.KT = np.ascontiguousarray(K.transpose(0, 1, 3, 2))   # (H, 2, half, n)
        self.in_shift = None if in_shift is None else np.asarray(in_shift, np.float64).copy()
        self.in_scale = None if in_scale is None else np.asarray(in_scale, np.float64).copy()

    # -- identity --------------------------------------------------------------------------------------------------
    def content_hash(self) -> str:
        arrs = [self.KT] + [a for Wb in self.layers for a in Wb]
        if self.in_shift is not None:
            arrs += [self.in_shift, self.in_scale]
        return _hash_arrays(*arrs) + "-" + hashlib.sha256(json.dumps(self.config_core(), sort_keys=True).encode()
                                                          ).hexdigest()[:8]

    def config_core(self) -> dict:
        return {"in_dim": self.in_dim, "heads": self.heads, "n_sub": self.n_sub, "dk": self.dk, "k": self.k,
                "tau": self.tau, "weights": self.weights, "seed": self.seed, "learned_query": self.learned_query}

    def n_params(self) -> int:
        return int(sum(W.size + b.size for W, b in self.layers) + self.KT.size)

    def flops_per_row(self) -> dict:
        q = sum(2 * W.shape[0] * W.shape[1] for W, _ in self.layers)
        keys = 2 * self.heads * 2 * self.n_sub * (self.dk // 2)
        sort_cmp = self.heads * 2 * self.n_sub * max(1, int(np.ceil(np.log2(self.n_sub)))) + \
            self.heads * self.k * self.k * max(1, int(np.ceil(np.log2(self.k * self.k))))
        return {"query": q, "keys": keys, "sort_compares": sort_cmp}

    # -- computation -----------------------------------------------------------------------------------------------
    def query(self, X: np.ndarray) -> np.ndarray:
        h = np.asarray(X, np.float64)
        if self.in_shift is not None:
            h = (h - self.in_shift) / self.in_scale
        for li, (W, b) in enumerate(self.layers):
            h = bi_matmul(h, W) + b
            if li < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h

    def address(self, X: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns idx (B,H,k) int64, w (B,H,k) float64, margin (B,H) = k-th minus (k+1)-th best product score
        among the k*k candidates (a lower bound of the top-k decision margin; 0 means a tie)."""
        X = np.asarray(X, np.float64)
        B = len(X)
        H, k, n, half = self.heads, self.k, self.n_sub, self.dk // 2
        idx = np.empty((B, H, k), np.int64)
        w = np.empty((B, H, k), np.float64)
        marg = np.empty((B, H), np.float64)
        for c0 in range(0, B, chunk):
            Xc = X[c0:c0 + chunk]
            b = len(Xc)
            q = self.query(Xc)
            for h in range(H):
                base = h * self.dk
                parts = []
                for p in range(2):
                    qp = q[:, base + p * half: base + (p + 1) * half]
                    nrm = np.sqrt(seq_rowsum(qp * qp))
                    nrm = np.where(nrm > 0, nrm, 1.0)
                    qp = qp / nrm[:, None]
                    s = bi_matmul(qp, self.KT[h, p])                      # (b, n)
                    o = np.argsort(-s, axis=1, kind="stable")[:, :k]
                    parts.append((o, np.take_along_axis(s, o, 1)))
                (o1, t1), (o2, t2) = parts
                cs = (t1[:, :, None] + t2[:, None, :]).reshape(b, k * k)
                ci = (o1[:, :, None] * n + o2[:, None, :]).reshape(b, k * k)
                o = np.argsort(-cs, axis=1, kind="stable")
                top = o[:, :k]
                sc = np.take_along_axis(cs, top, 1)
                idx[c0:c0 + b, h] = np.take_along_axis(ci, top, 1)
                if k * k > k:
                    marg[c0:c0 + b, h] = sc[:, -1] - np.take_along_axis(cs, o[:, k:k + 1], 1)[:, 0]
                else:
                    marg[c0:c0 + b, h] = np.inf
                if self.weights == "uniform":
                    w[c0:c0 + b, h] = 1.0 / k
                else:
                    e = np.exp((sc - sc[:, :1]) / self.tau)
                    w[c0:c0 + b, h] = e / seq_rowsum(e)[:, None]
        return idx, w, marg


_SIG_C = (np.random.default_rng(12345).integers(1, 2**63 - 1, 64, dtype=np.int64).astype(np.uint64) | np.uint64(1))


def footprint_sig(idx: np.ndarray) -> np.ndarray:
    """64-bit signature of each row's footprint (sorted slot multiset). Collisions can only CLOSE a gate wrongly
    (a plasticity loss), never open one for a protected probe (no false negatives)."""
    B = idx.shape[0]
    f = np.sort(idx.reshape(B, -1), axis=1).astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        h = (f * _SIG_C[: f.shape[1]]).sum(axis=1, dtype=np.uint64)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


def read_values(V: np.ndarray, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Fixed-order weighted sum over (head, rank): row-local and batch-invariant."""
    B, H, k = idx.shape
    y = np.zeros((B, V.shape[1]), np.float64)
    for h in range(H):
        for j in range(k):
            y += w[:, h, j, None] * V[idx[:, h, j]]
    return y


# ---------------------------------------------------------------------------------------------------------------------
# Bank
# ---------------------------------------------------------------------------------------------------------------------
class SlotBank:
    def __init__(self, addr: Addresser, out_dim: int):
        self.addr = addr
        self.V = np.zeros((addr.N, out_dim), np.float64)
        self.locked = np.zeros(addr.N, bool)
        self.lock_ver = np.full(addr.N, -1, np.int32)     # first consolidation epoch that locked the slot
        self.written = np.zeros(addr.N, bool)
        self.sealed = False
        self.sigs = np.zeros(0, np.uint64)          # sorted signatures of probes protected in this bank

    def fully_locked(self, idx: np.ndarray) -> np.ndarray:
        B = idx.shape[0]
        return self.locked[idx.reshape(B, -1)].all(axis=1)

    def add_sigs(self, sig: np.ndarray) -> None:
        self.sigs = np.unique(np.concatenate([self.sigs, sig.astype(np.uint64)]))

    def has_sig(self, idx: np.ndarray) -> np.ndarray:
        if len(self.sigs) == 0:
            return np.zeros(idx.shape[0], bool)
        sg = footprint_sig(idx)
        pos = np.minimum(np.searchsorted(self.sigs, sg), len(self.sigs) - 1)
        return self.sigs[pos] == sg

    def written_mass(self, idx: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Fraction of the read weight that falls on slots this bank has written (row-local, sequential sums)."""
        B, H, k = idx.shape
        m = np.zeros(B)
        for h in range(H):
            for j in range(k):
                m += w[:, h, j] * self.written[idx[:, h, j]]
        return m / H

    def closes(self, idx: np.ndarray, gate: str, w: Optional[np.ndarray] = None, theta: float = 0.5) -> np.ndarray:
        """True where this (sealed) bank closes the gate of the next bank. All inputs are functions of frozen state
        of a sealed bank (lock bitmap / signature set / written bitmap), so the gate itself never changes."""
        if gate == "mask":
            return self.fully_locked(idx)
        if gate == "sig":
            return self.has_sig(idx)
        if gate == "sigwm":       # protected probes OR inputs whose read mass lies mostly on learned slots
            return self.has_sig(idx) | (self.written_mass(idx, w) >= theta)
        raise ValueError(gate)


# ---------------------------------------------------------------------------------------------------------------------
# Learner
# ---------------------------------------------------------------------------------------------------------------------
class SlotMemLearner(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, classification: bool = False, n_sub: int = 256, heads: int = 2,
                 k: int = 4, dk: int = 32, tau: float = 0.1, weights: str = "softmax", mode: str = "bitwise",
                 write_rule: str = "ridge", lam: float = 1e-6, eta: float = 1.0, sgd_lr: float = 0.5,
                 refit_sweeps: int = 0, protect_policy: str = "verified", verify_tol: float = 1e-6,
                 novel_tol: float = 0.0, protect_every: int = 0, protect_budget: int = 0, grow: bool = False,
                 rho_seal: float = 0.5,
                 max_banks: int = 8, gate: str = "sig", wm_theta: float = 0.5, seal_every: int = 0, seed: int = 0,
                 query_layers: Optional[list] = None,
                 in_shift=None, in_scale=None, name: Optional[str] = None):
        super().__init__()
        assert mode in ("bitwise", "nullspace", "none")
        self.cfg = dict(in_dim=in_dim, out_dim=out_dim, classification=classification, n_sub=n_sub, heads=heads,
                        k=k, dk=dk, tau=tau, weights=weights, mode=mode, write_rule=write_rule, lam=lam, eta=eta,
                        sgd_lr=sgd_lr, refit_sweeps=refit_sweeps, protect_policy=protect_policy,
                        verify_tol=verify_tol, novel_tol=novel_tol, protect_every=protect_every,
                        protect_budget=protect_budget, grow=grow,
                        rho_seal=rho_seal, max_banks=max_banks, gate=gate, wm_theta=wm_theta, seal_every=seal_every,
                        seed=seed)
        for kk, v in self.cfg.items():
            setattr(self, kk, v)
        self._query_layers = query_layers
        self._in_shift, self._in_scale = in_shift, in_scale
        self.banks: list[SlotBank] = []
        self._new_bank()
        self.version = 0                    # consolidation epoch counter
        # nullspace constraint registry (single bank)
        self.cons_idx: list[np.ndarray] = []
        self.cons_w: list[np.ndarray] = []
        self.slot2probes: dict[int, list[int]] = {}
        # current-task buffer (discarded at consolidation; never persisted)
        self._buf_x: list[np.ndarray] = []
        self._buf_y: list[np.ndarray] = []
        self._buf_err: list[np.ndarray] = []
        self._since = 0
        # diagnostics (evaluator-side, not part of the persistent state)
        self.stats = {"writes": 0, "rows_written": 0, "rows_blocked": 0, "rows_gate_closed": 0,
                      "protected": 0, "protect_skipped_unverified": 0, "protect_skipped_not_novel": 0,
                      "grow_events": [], "blocked_by_task": [], "locked_frac_by_task": []}
        self._task_blocked = 0
        self._task_rows = 0
        self.last_protected: Optional[tuple[np.ndarray, np.ndarray]] = None
        self.task_write_sets: list[np.ndarray] = []
        self._cur_written: set = set()
        self.name = name or f"PSM[{mode},{write_rule},H{heads}k{k},N={n_sub * n_sub}{',grow' if grow else ''}]"

    # -- structure -------------------------------------------------------------------------------------------------
    def _new_bank(self) -> None:
        b = len(self.banks)
        ql = self._query_layers if b == 0 else None
        addr = Addresser(self.in_dim, self.heads, self.n_sub, self.dk, self.k, self.tau, self.weights,
                         seed=self.seed * 1009 + 7919 * b, query_layers=ql,
                         in_shift=self._in_shift, in_scale=self._in_scale)
        self.banks.append(SlotBank(addr, self.out_dim))

    def _targets(self, y: np.ndarray) -> np.ndarray:
        if self.classification:
            Y = np.zeros((len(y), self.out_dim))
            Y[np.arange(len(y)), np.asarray(y).astype(int)] = 1.0
            return Y
        return np.asarray(y, np.float64).reshape(len(y), -1)

    # -- forward ---------------------------------------------------------------------------------------------------
    def _forward(self, X: np.ndarray, need_addr: bool = False):
        """Returns y, gates (B, n_banks) bool, and per-bank addresses if requested."""
        X = np.asarray(X, np.float64)
        B = len(X)
        y = np.zeros((B, self.out_dim), np.float64)
        gate = np.ones(B, bool)
        gates = np.zeros((B, len(self.banks)), bool)
        addrs = []
        for bi, bank in enumerate(self.banks):
            idx, w, marg = bank.addr.address(X)
            if bi > 0:
                prev = self.banks[bi - 1]
                gate = gate & ~prev.closes(addrs[-1][0], self.gate, addrs[-1][1], self.wm_theta)
            gates[:, bi] = gate
            yb = read_values(bank.V, idx, w)
            y = yb if bi == 0 else np.where(gate[:, None], y + yb, y)
            addrs.append((idx, w, marg))
        return (y, gates, addrs) if need_addr else y

    def predict(self, x, task_id=None):
        return self._forward(x)

    # -- writes ----------------------------------------------------------------------------------------------------
    def _write(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """One residual write into the newest bank. Returns the residual before the write (B, out)."""
        yhat, gates, addrs = self._forward(X, need_addr=True)
        R = Y - yhat
        bank = self.banks[-1]
        open_ = gates[:, -1]
        self.stats["rows_gate_closed"] += int((~open_).sum())
        rows = np.where(open_)[0]
        if len(rows) == 0:
            self._task_blocked += len(X)
            self._task_rows += len(X)
            return R
        idx, w, _ = addrs[-1]
        fi = idx[rows].reshape(len(rows), -1)
        fw = w[rows].reshape(len(rows), -1)
        F, inv = np.unique(fi, return_inverse=True)
        inv = inv.reshape(fi.shape)
        A = np.zeros((len(rows), len(F)))
        np.add.at(A, (np.repeat(np.arange(len(rows)), fi.shape[1]), inv.ravel()), fw.ravel())
        Rr = R[rows]
        if self.mode == "bitwise":
            adm = ~bank.locked[F]
            Fa, Aa = F[adm], A[:, adm]
            blocked = (Aa.sum(1) <= 0)
            if len(Fa) == 0:
                dV = None
            else:
                dV = self._solve(Aa, Rr)
        elif self.mode == "nullspace":
            Fa = F
            Q = self._constraint_basis(F)
            Aa = A if Q is None else A - (A @ Q) @ Q.T
            blocked = (np.sqrt((Aa * Aa).sum(1)) <= 1e-9 * np.sqrt((A * A).sum(1)))
            dV = self._solve(Aa, Rr)
            if Q is not None:          # re-project the result (removes the round-off component along the constraints)
                dV = dV - Q @ (Q.T @ dV)
        else:
            Fa, Aa = F, A
            blocked = np.zeros(len(rows), bool)
            dV = self._solve(Aa, Rr)
        if dV is not None:
            bank.V[Fa] += dV
            bank.written[Fa] = True
            self._cur_written.update((Fa + (len(self.banks) - 1) * bank.addr.N).tolist())
        nb = int(blocked.sum()) + int((~open_).sum())
        self.stats["writes"] += 1
        self.stats["rows_written"] += len(rows)
        self.stats["rows_blocked"] += int(blocked.sum())
        self._task_blocked += nb
        self._task_rows += len(X)
        m = Aa.shape[1] if Aa.ndim == 2 else 0
        self.train_flops += 2.0 * len(rows) * m * (len(rows) + self.out_dim) + len(rows) ** 3 / 3.0
        return R

    def _solve(self, Aa: np.ndarray, R: np.ndarray) -> np.ndarray:
        if self.write_rule == "sgd":
            return self.sgd_lr * Aa.T @ R / max(1, len(R))
        G = Aa @ Aa.T
        G[np.diag_indices_from(G)] += self.lam
        Z = np.linalg.solve(G, R)
        return self.eta * (Aa.T @ Z)

    def _constraint_basis(self, F: np.ndarray) -> Optional[np.ndarray]:
        pos = {int(s): i for i, s in enumerate(F)}
        probes = set()
        for s in F.tolist():
            lst = self.slot2probes.get(s)
            if lst:
                probes.update(lst)
        if not probes:
            return None
        C = np.zeros((len(probes), len(F)))
        for r, p in enumerate(sorted(probes)):
            for s, wt in zip(self.cons_idx[p].tolist(), self.cons_w[p].tolist()):
                j = pos.get(s)
                if j is not None:
                    C[r, j] += wt
        _, S, Vt = np.linalg.svd(C, full_matrices=False)
        r = int((S > 1e-10 * max(S[0], 1e-300)).sum())
        return Vt[:r].T.copy() if r > 0 else None

    # -- learner API -----------------------------------------------------------------------------------------------
    def observe(self, x, y, task_id=None):
        X = np.asarray(x, np.float64)
        Y = self._targets(y)
        R = self._write(X, Y)
        self._buf_x.append(X)
        self._buf_y.append(Y)
        self._buf_err.append(np.sqrt((R * R).sum(1)))
        self.n_observed += len(X)
        self._since += len(X)
        if self.protect_every and self._since >= self.protect_every:
            self.consolidate()

    def end_task(self, task_id=None):
        if not self.protect_every:
            self.consolidate()

    def consolidate(self) -> None:
        """Slow timescale: refit on the current buffer, protect verified probes, grow if saturated, clear buffer."""
        self._since = 0
        if not self._buf_x:
            return
        X = np.concatenate(self._buf_x)
        Y = np.concatenate(self._buf_y)
        E0 = np.concatenate(self._buf_err)
        for _ in range(self.refit_sweeps):
            for s in range(0, len(X), 64):
                self._write(X[s:s + 64], Y[s:s + 64])
        self.version += 1
        self._protect(X, Y, E0)
        self.stats["blocked_by_task"].append(self._task_blocked / max(1, self._task_rows))
        self.stats["locked_frac_by_task"].append(float(self.banks[-1].locked.mean()))
        self.task_write_sets.append(np.array(sorted(self._cur_written), np.int64))
        self._cur_written = set()
        self._task_blocked = 0
        self._task_rows = 0
        self._buf_x, self._buf_y, self._buf_err = [], [], []
        self._since_seal = getattr(self, "_since_seal", 0) + 1
        due = self.banks[-1].locked.mean() > self.rho_seal or (self.seal_every and self._since_seal >= self.seal_every)
        if self.grow and self.mode == "bitwise" and len(self.banks) < self.max_banks and due:
            self._since_seal = 0
            self.banks[-1].sealed = True
            self._new_bank()
            self.stats["grow_events"].append({"version": self.version, "n_observed": self.n_observed})

    def _protect(self, X: np.ndarray, Y: np.ndarray, E0: np.ndarray) -> None:
        if self.mode == "none" or self.protect_policy == "nothing":
            self.last_protected = None
            return
        yhat, gates, addrs = self._forward(X, need_addr=True)
        keep = np.ones(len(X), bool)
        if self.protect_policy in ("verified", "novel_verified"):
            if self.classification:
                ok = yhat.argmax(1) == Y.argmax(1)
            else:
                ok = np.sqrt(((yhat - Y) ** 2).sum(1)) <= self.verify_tol
            self.stats["protect_skipped_unverified"] += int((~ok).sum())
            keep &= ok
        if self.protect_policy == "novel_verified":
            nov = E0 > self.novel_tol
            self.stats["protect_skipped_not_novel"] += int((keep & ~nov).sum())
            keep &= nov
        keep &= gates[:, -1]                     # only inputs that read the newest bank can lock it
        rows = np.where(keep)[0]
        if self.protect_budget and len(rows) > self.protect_budget:
            rows = rows[np.linspace(0, len(rows) - 1, self.protect_budget).astype(int)]
        bank = self.banks[-1]
        idx, w, _ = addrs[-1]
        if self.mode == "bitwise":
            fi = idx[rows].reshape(len(rows), self.heads * self.k).ravel()
            newly = fi[~bank.locked[fi]]
            bank.locked[fi] = True
            bank.lock_ver[newly] = self.version
            if self.gate in ("sig", "sigwm") and len(rows):
                bank.add_sigs(footprint_sig(idx[rows]))
        else:  # nullspace: register one linear constraint per probe (per output dim implicitly)
            for r in rows.tolist():
                ii = idx[r].ravel().copy()
                ww = w[r].ravel().copy()
                p = len(self.cons_idx)
                self.cons_idx.append(ii)
                self.cons_w.append(ww)
                for s in set(ii.tolist()):
                    self.slot2probes.setdefault(s, []).append(p)
        self.stats["protected"] += len(rows)
        self.last_protected = (X[rows].copy(), yhat[rows].copy())

    # -- certificates ----------------------------------------------------------------------------------------------
    def certified(self, X: np.ndarray) -> np.ndarray:
        """True where the output is guaranteed bit-stable under all future learning (bitwise mode): either the input's
        gate closes before the newest bank (it reads only sealed banks), or it reads the newest bank and its footprint
        there is fully locked. (Sufficient condition; Corollary 1 in PROPOSAL.md.)"""
        if self.mode != "bitwise":
            return np.zeros(len(X), bool)
        _, gates, addrs = self._forward(X, need_addr=True)
        cert = np.zeros(len(X), bool)
        nb = len(self.banks)
        for bi in range(nb - 1):                 # reads only sealed banks 0..bi (gate closes at bi+1): frozen
            cert |= gates[:, bi] & ~gates[:, bi + 1]
        cert |= gates[:, nb - 1] & self.banks[-1].fully_locked(addrs[-1][0])
        return cert

    # -- persistence -----------------------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        sd = {"cfg": json.dumps(self.cfg), "version": self.version, "n_banks": len(self.banks)}
        for bi, bank in enumerate(self.banks):
            sd[f"b{bi}_addr_hash"] = bank.addr.content_hash()
            sd[f"b{bi}_V"] = bank.V
            sd[f"b{bi}_locked"] = np.packbits(bank.locked)
            sd[f"b{bi}_lock_ver"] = bank.lock_ver
            sd[f"b{bi}_written"] = np.packbits(bank.written)
            sd[f"b{bi}_sealed"] = bank.sealed
            sd[f"b{bi}_sigs"] = bank.sigs
            if bank.addr.learned_query:
                for li, (W, b) in enumerate(bank.addr.layers):
                    sd[f"b{bi}_q{li}_W"], sd[f"b{bi}_q{li}_b"] = W, b
            if bank.addr.in_shift is not None:
                sd[f"b{bi}_in_shift"], sd[f"b{bi}_in_scale"] = bank.addr.in_shift, bank.addr.in_scale
        if self.cons_idx:
            sd["cons_idx"] = np.stack(self.cons_idx)
            sd["cons_w"] = np.stack(self.cons_w)
        return sd

    def load_state_dict(self, sd: dict) -> None:
        cfg = json.loads(str(sd["cfg"]))
        assert all(self.cfg.get(k) == v for k, v in cfg.items()), "config mismatch"
        self.version = int(sd["version"])
        nb = int(sd["n_banks"])
        self.banks = []
        for bi in range(nb):
            if f"b{bi}_q0_W" in sd:
                layers, li = [], 0
                while f"b{bi}_q{li}_W" in sd:
                    layers.append((sd[f"b{bi}_q{li}_W"], sd[f"b{bi}_q{li}_b"]))
                    li += 1
                self._query_layers = layers
            if f"b{bi}_in_shift" in sd:
                self._in_shift, self._in_scale = sd[f"b{bi}_in_shift"], sd[f"b{bi}_in_scale"]
            self._new_bank()
            bank = self.banks[-1]
            if bank.addr.content_hash() != str(sd[f"b{bi}_addr_hash"]):
                raise RuntimeError("address map regenerated with a different content hash: refusing to load")
            N = bank.addr.N
            bank.V = np.array(sd[f"b{bi}_V"], np.float64)
            bank.locked = np.unpackbits(sd[f"b{bi}_locked"])[:N].astype(bool)
            bank.lock_ver = np.array(sd[f"b{bi}_lock_ver"], np.int32)
            bank.written = np.unpackbits(sd[f"b{bi}_written"])[:N].astype(bool)
            bank.sealed = bool(sd[f"b{bi}_sealed"])
            bank.sigs = np.array(sd[f"b{bi}_sigs"], np.uint64)
        self.cons_idx, self.cons_w, self.slot2probes = [], [], {}
        if "cons_idx" in sd:
            for p, (ii, ww) in enumerate(zip(np.asarray(sd["cons_idx"]), np.asarray(sd["cons_w"]))):
                self.cons_idx.append(ii.copy())
                self.cons_w.append(ww.copy())
                for s in set(ii.tolist()):
                    self.slot2probes.setdefault(s, []).append(p)

    def locked_digest(self) -> str:
        """sha256 over everything a protected computation can read: address-map hashes, lock masks, locked values,
        gate signature sets, sealed flags. Equal digests => equal protected state (stronger than probe checks,
        which can miss a perturbation that rounds away in w * V)."""
        h = hashlib.sha256()
        for bank in self.banks:
            h.update(bank.addr.content_hash().encode())
            h.update(np.packbits(bank.locked).tobytes())
            h.update(np.ascontiguousarray(bank.V[bank.locked]).tobytes())
            h.update(bank.sigs.tobytes())
            h.update(bytes([int(bank.sealed)]))
        return h.hexdigest()

    def save(self, path: str) -> None:
        np.savez(path, **self.state_dict())

    @staticmethod
    def load(path: str, **override) -> "SlotMemLearner":
        sd = dict(np.load(path, allow_pickle=False))
        cfg = json.loads(str(sd["cfg"]))
        cfg.update(override)
        ql = None
        if "b0_q0_W" in sd:
            ql, li = [], 0
            while f"b0_q{li}_W" in sd:
                ql.append((sd[f"b0_q{li}_W"], sd[f"b0_q{li}_b"]))
                li += 1
        shift = sd.get("b0_in_shift")
        scale = sd.get("b0_in_scale")
        m = SlotMemLearner(query_layers=ql, in_shift=shift, in_scale=scale, **cfg)
        m.load_state_dict(sd)
        return m

    # -- resources -------------------------------------------------------------------------------------------------
    def resources(self) -> dict:
        nb = len(self.banks)
        N = self.banks[0].addr.N
        out = self.out_dim
        addr_p = sum(b.addr.n_params() for b in self.banks)
        learned_addr_bytes = sum(8 * sum(W.size + bb.size for W, bb in b.addr.layers)
                                 for b in self.banks if b.addr.learned_query)
        V_dense = nb * N * out * 8
        n_written = int(sum(b.written.sum() for b in self.banks))
        V_sparse = n_written * (out * 8 + 8)
        masks = nb * (2 * N // 8 + 4 * N)          # locked + written bitmaps + lock_ver int32
        cons = len(self.cons_idx) * self.heads * self.k * 16 + sum(8 * len(b.sigs) for b in self.banks)
        fl = self.banks[0].addr.flops_per_row()
        act_flops = nb * (fl["query"] + fl["keys"] + 2 * self.heads * self.k * out)
        return {"n_params_total": nb * N * out + addr_p,
                "n_params_active": nb * (self.heads * self.k * out + self.banks[0].addr.n_params()),
                "persistent_bytes": V_dense + masks + cons + learned_addr_bytes,
                "persistent_bytes_sparse": V_sparse + masks + cons + learned_addr_bytes,
                "stored_samples": 0, "train_flops": self.train_flops,
                "active_flops": act_flops, "sort_compares": nb * fl["sort_compares"],
                "n_banks": nb, "locked_frac_newest": float(self.banks[-1].locked.mean()),
                "locked_slots_total": int(sum(b.locked.sum() for b in self.banks)),
                "written_slots_total": n_written, "n_constraints": len(self.cons_idx),
                "protected_probes": self.stats["protected"], "rows_blocked": self.stats["rows_blocked"],
                "rows_gate_closed": self.stats["rows_gate_closed"],
                "notes": "address maps regenerated from seed + content hash; V dense float64"}
