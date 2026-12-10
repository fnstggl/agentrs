"""EGL v1 — Explain-then-Grow Library with MDL decisions, an explicit error model and pooled evidence (card H-C4).

Differences from v0 (learner/egl.py):
  * a module is a cumulative SUFFICIENT STATISTIC: count table N_j[w, y] over radius-1 windows w (V^3 x V); its
    function is argmax_y N_j[w, y] (unseen window -> unknown). On one-hot tapes this is exactly a radius-1 module
    (v0's neural module fits such a table to 0.996). Evidence from later tasks that use module j as their LAST step
    (with a fully known prefix) is added to N_j: monotone refinement.
  * every decision compares code lengths in bits (no accuracy thresholds):
        CL(Y | P)   = -sum log2 p(y | prediction) under a symmetric-noise model with ML rate eps_hat
                      (+ 0.5 log2 N for eps); tokens predicted "unknown" cost log2 V
        explain     = CL(Y | program) + |program| log2(|symbols| + 1)
        grow        = cross-validated CL with a new table after prefix pi + prior + DL(module) = V^3 log2 V
        defer       = N log2 V
  * pooled growth: one new module may be paid for by several deferred tasks whose prefix-window tables agree.
Few-shot adaptation = explain only. The learner never sees programs, depths or the number of primitives.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np

LOG2 = math.log2


def win_codes(T: np.ndarray, V: int) -> np.ndarray:
    """(n, L) int tokens (-1 = unknown) -> (n, L) window codes (-1 if any token unknown)."""
    a, b, c = np.roll(T, 1, axis=1), T, np.roll(T, -1, axis=1)
    code = (a * V + b) * V + c
    return np.where((a < 0) | (b < 0) | (c < 0), -1, code)


def table_fn(N: np.ndarray) -> np.ndarray:
    """count table (V^3, V) -> function (V^3,) with -1 for unseen windows."""
    f = N.argmax(1)
    return np.where(N.sum(1) > 0, f, -1)


def apply_fn(f: np.ndarray, T: np.ndarray, V: int) -> np.ndarray:
    w = win_codes(T, V)
    out = np.full(T.shape, -1, np.int64)
    k = w >= 0
    out[k] = f[w[k]]
    return out


def counts(w: np.ndarray, y: np.ndarray, V: int) -> np.ndarray:
    k = w >= 0
    N = np.zeros((V ** 3, V), np.int64)
    np.add.at(N, (w[k], y[k]), 1)
    return N


def code_length(P: np.ndarray, Y: np.ndarray, V: int) -> float:
    """bits to transmit Y given predictions P (-1 = unknown) under a symmetric-noise model with ML rate."""
    known = P >= 0
    nk = int(known.sum())
    nu = P.size - nk
    bits = nu * LOG2(V)
    if nk:
        k = int((P[known] != Y[known]).sum())
        eps = min(max(k / nk * V / (V - 1), 0.5 / nk), 1 - 1.0 / V)
        p_ok = 1 - eps + eps / V
        bits += -((nk - k) * LOG2(p_ok) + k * LOG2(eps / V)) + 0.5 * LOG2(nk + 1)
    return bits


class EGL1:
    def __init__(self, V, L, d_max=3, use_macros=True, macro_min=3, mem_cap=1536, agree_min=0.6, co_min=12,
                 refine=True, pooled=True, invert=False, seed=0):
        self.V, self.L, self.d_max = V, L, d_max
        self.use_macros, self.macro_min, self.mem_cap = use_macros, macro_min, mem_cap
        self.agree_min, self.co_min, self.refine, self.pooled = agree_min, co_min, refine, pooled
        self.invert = invert      # v1.1: NEW-before-known-suffix hypotheses by exact preimage of the suffix table
        self.rng = np.random.default_rng(seed)
        self.N: list = []                 # module count tables
        self.F: list = []                 # module functions (cached argmax)
        self.macros: list = []
        self.progs: dict = {}
        self.pending: dict = {}           # ctx -> (X, Y)
        self.partial: dict = {}
        self.events: list = []
        self.n_scored = 0
        self.dl_module = V ** 3 * LOG2(V)

    # ------------------------------------------------------------------ programs
    def _symbols(self):
        s = [(i,) for i in range(len(self.N))]
        return s + ([tuple(m) for m in self.macros] if self.use_macros else [])

    def _programs(self):
        best = {}
        syms = self._symbols()
        for k in range(1, self.d_max + 1):
            for combo in itertools.product(syms, repeat=k):
                prog = tuple(itertools.chain(*combo))
                if len(prog) > self.d_max + (1 if self.use_macros else 0):
                    continue
                if prog not in best or best[prog] > k:
                    best[prog] = k
        return list(best.items())

    def _run(self, prog, X, cache=None):
        T = X
        key = ()
        for j in prog:
            nk = key + (j,)
            if cache is not None and nk in cache:
                T = cache[nk]
            else:
                T = apply_fn(self.F[j], T, self.V)
                if cache is not None:
                    cache[nk] = T
            key = nk
        return T

    def _prior(self, nsym):
        return nsym * LOG2(len(self._symbols()) + 1)

    def _explain(self, X, Y):
        """(program, bits) minimising CL + prior; (None, inf) when the library is empty."""
        if not self.N:
            return None, math.inf
        cache, best = {}, (None, math.inf)
        for prog, k in self._programs():
            self.n_scored += 1
            b = code_length(self._run(prog, X, cache), Y, self.V) + self._prior(k)
            if b < best[1]:
                best = (prog, b)
        return best

    # ------------------------------------------------------------------ growth candidates (prefix + NEW)
    def _prefixes(self):
        m = range(len(self.N))
        return [p for k in range(self.d_max) for p in itertools.product(m, repeat=k)]

    def _cv_bits(self, w, y, extra=None, folds=None):
        """2-fold cross-validated code length of y from a window table (optionally pooled with `extra` counts)."""
        n = w.shape[0]
        if folds is None:
            folds = np.arange(n) % 2
        bits = 0.0
        for f in (0, 1):
            tr, te = folds != f, folds == f
            N = counts(w[tr], y[tr], self.V)
            if extra is not None:
                N = N + extra
            fn = table_fn(N)
            wt = w[te]
            P = np.where(wt >= 0, fn[np.maximum(wt, 0)], -1)
            bits += code_length(P, y[te], self.V)
        return bits

    def _candidates(self, X, Y):
        """per prefix: window codes, count table, single-task CV bits."""
        cache, out = {}, {}
        folds = self.rng.permutation(len(X)) % 2
        for pre in self._prefixes():
            T = self._run(pre, X, cache) if pre else X
            w = win_codes(T, self.V)
            out[pre] = (w, counts(w, Y, self.V), self._cv_bits(w, Y, folds=folds[:, None].repeat(self.L, 1)))
        return out, folds

    # ------------------------------------------------------------------ inversion (NEW + known suffix)
    def _preimage(self, fn, Y, cap=3):
        """per tape, the input tapes Z with fn(Z) == Y (radius-1, cyclic), by depth-first search; positions where
        the (<= cap) solutions disagree, or tapes with no solution, are -1."""
        V, L = self.V, self.L
        Z = np.full(Y.shape, -1, np.int64)
        for t in range(len(Y)):
            y = Y[t]
            sols = []
            for z0 in range(V):
                for z1 in range(V):
                    stack = [[z0, z1]]
                    while stack and len(sols) <= cap:
                        z = stack.pop()
                        k = len(z)
                        if k == L:
                            if (y[L - 1] < 0 or fn[(z[L - 2] * V + z[L - 1]) * V + z[0]] == y[L - 1]) and \
                                    (y[0] < 0 or fn[(z[L - 1] * V + z[0]) * V + z[1]] == y[0]):
                                sols.append(z)
                            continue
                        base = (z[k - 2] * V + z[k - 1]) * V
                        for c in range(V):
                            if y[k - 1] < 0 or fn[base + c] == y[k - 1]:
                                stack.append(z + [c])
            if sols:
                S = np.array(sols)
                agree = (S == S[0]).all(0)
                Z[t] = np.where(agree, S[0], -1)
        return Z

    def _inv_candidates(self, X, Y):
        """best (bits, prefix, suffix module, count table) over hypotheses prefix + NEW + (j,)."""
        if not self.invert or not self.N:
            return math.inf, None, None, None
        folds = (self.rng.permutation(len(X)) % 2)[:, None].repeat(self.L, 1)
        best = (math.inf, None, None, None)
        cache = {}
        m = range(len(self.N))
        pre_cache = {}
        suffixes = [(j,) for j in m] + ([(j1, j2) for j1 in m for j2 in m]
                                        if self.d_max >= 3 and int(self.invert) >= 2 else [])
        for suf in suffixes:
            if suf[-1] not in pre_cache:
                pre_cache[(suf[-1],)] = self._preimage(self.F[suf[-1]], Y)
            Zs = pre_cache[(suf[-1],)]
            if len(suf) == 2:
                if (Zs >= 0).mean() < 0.5:
                    continue
                if suf not in pre_cache:
                    pre_cache[suf] = self._preimage(self.F[suf[0]], Zs)
                Zs = pre_cache[suf]
            if (Zs >= 0).mean() < 0.5:
                continue
            for pre in [p for k in range(self.d_max - len(suf)) for p in itertools.product(m, repeat=k)]:
                T = self._run(pre, X, cache) if pre else X
                w = win_codes(T, self.V)
                bits = 0.0
                for f in (0, 1):
                    tr, te = folds != f, folds == f
                    k = tr & (Zs >= 0)
                    fn_new = table_fn(counts(w[k], Zs[k], self.V))
                    P = np.where(w >= 0, fn_new[np.maximum(w, 0)], -1)
                    for jj in suf:
                        P = apply_fn(self.F[jj], P, self.V)
                    bits += code_length(P[te], Y[te], self.V)
                bits += self.dl_module + self._prior(len(pre) + 1 + len(suf))
                if bits < best[0]:
                    k = Zs >= 0
                    best = (bits, pre, suf, counts(w[k], Zs[k], self.V))
        return best

    # ------------------------------------------------------------------ decisions
    def _raw(self, Y):
        return Y.size * LOG2(self.V)

    def _accept_program(self, ctx, prog, X, Y, how, bits):
        self.progs[ctx] = tuple(prog)
        self.partial.pop(ctx, None)
        self.events.append((how, ctx, tuple(prog), round(bits / Y.size, 3)))
        if self.refine and len(prog) >= 1:
            pre, j = tuple(prog[:-1]), prog[-1]
            T = self._run(pre, X) if pre else X
            add = counts(win_codes(T, self.V), Y, self.V)
            before = self.F[j].copy()
            self.N[j] = self.N[j] + add
            self.F[j] = table_fn(self.N[j])
            ch = int((before != self.F[j]).sum())
            if ch:
                self.events.append(("refine", j, ch))

    def _new_module(self, N):
        self.N.append(N.copy())
        self.F.append(table_fn(N))
        return len(self.N) - 1

    def _decide(self, ctx, X, Y):
        """explain / grow (single task) / defer by code length. Returns True if accepted."""
        raw = self._raw(Y)
        prog, b_exp = self._explain(X, Y)
        cands, folds = self._candidates(X, Y)
        b_grow, pre_g = math.inf, None
        for pre, (w, N, cvb) in cands.items():
            b = cvb + self.dl_module + self._prior(len(pre) + 1)
            if b < b_grow:
                b_grow, pre_g = b, pre
        b_inv, pre_i, j_i, N_i = math.inf, None, None, None
        if self.invert and min(b_exp, b_grow) >= raw * 0.5:     # only when nothing cheap explains the task
            b_inv, pre_i, j_i, N_i = self._inv_candidates(X, Y)
        best = min(b_exp, b_grow, b_inv, raw)
        if best == b_inv and b_inv < raw:
            k = self._new_module(N_i)
            prog = tuple(pre_i) + (k,) + tuple(j_i)
            self.events.append(("grow-inverted", ctx, prog, round(b_inv / Y.size, 3)))
            self.progs[ctx] = prog
            self.partial.pop(ctx, None)
            return True
        if best == b_exp and b_exp < raw:
            self._accept_program(ctx, prog, X, Y, "explain", b_exp)
            return True
        if best == b_grow and b_grow < raw:
            j = self._new_module(cands[pre_g][1])
            self.events.append(("grow", ctx, tuple(pre_g) + (j,), round(b_grow / Y.size, 3), 1))
            self.progs[ctx] = tuple(pre_g) + (j,)
            self.partial.pop(ctx, None)
            return True
        self.partial[ctx] = prog
        return False

    def _pooled_growth(self):
        """one new module paid for by several pending tasks whose prefix-window tables agree."""
        if not self.pooled or len(self.pending) < 2:
            return False
        info = {}
        for ctx, (X, Y) in self.pending.items():
            cands, folds = self._candidates(X, Y)
            info[ctx] = (cands, folds, self._raw(Y))
        seeds = []
        for ctx, (cands, folds, raw) in info.items():
            for pre, (w, N, cvb) in cands.items():
                seeds.append((raw - cvb, ctx, pre))
        seeds.sort(key=lambda t: -t[0])
        best = None
        for gain0, c0, p0 in seeds[:12]:
            group = [(c0, p0)]
            pooled = info[c0][0][p0][1].copy()
            for ctx, (cands, folds, raw) in info.items():
                if ctx == c0:
                    continue
                pf = table_fn(pooled)
                bestj = None
                for pre, (w, N, cvb) in cands.items():
                    fj = table_fn(N)
                    co = (pf >= 0) & (fj >= 0)
                    if co.sum() < self.co_min:
                        continue
                    ag = float((pf[co] == fj[co]).mean())
                    if ag >= self.agree_min and (bestj is None or ag > bestj[0]):
                        bestj = (ag, pre, N)
                if bestj is not None:
                    group.append((ctx, bestj[1]))
                    pooled = pooled + bestj[2]
            if len(group) < 2:
                continue
            # pooled MDL: each member coded with the table fitted on the other members + the other fold of itself
            net = -self.dl_module
            members = []
            for ctx, pre in group:
                cands, folds, raw = info[ctx]
                w, N, _ = cands[pre]
                others = pooled - N
                b = self._cv_bits(w, self.pending[ctx][1], extra=others,
                                  folds=folds[:, None].repeat(self.L, 1)) + self._prior(len(pre) + 1)
                if raw - b > 0:
                    net += raw - b
                    members.append((ctx, pre))
            if len(members) >= 2 and net > 0 and (best is None or net > best[0]):
                best = (net, members, sum(info[c][0][p][1] for c, p in members))
        if best is None:
            return False
        net, members, N = best
        j = self._new_module(N)
        for ctx, pre in members:
            self.progs[ctx] = tuple(pre) + (j,)
            self.partial.pop(ctx, None)
            del self.pending[ctx]
        self.events.append(("grow-pooled", j, [(c, tuple(p)) for c, p in members], round(net, 1)))
        return True

    def _settle(self):
        """after a library change: retry pending tasks, then pooled growth, until nothing changes."""
        changed = True
        while changed:
            changed = False
            for ctx in list(self.pending):
                X, Y = self.pending[ctx]
                n0 = len(self.N)
                if self._decide(ctx, X, Y):
                    del self.pending[ctx]
                    changed = True
                    if len(self.N) > n0:
                        break
            if not changed and self._pooled_growth():
                changed = True
        self._mine_macros()

    def _mine_macros(self):
        if not self.use_macros:
            return
        cnt = Counter()
        for prog in self.progs.values():
            cnt.update({tuple(prog[i:i + 2]) for i in range(len(prog) - 1)})
        for sub, c in cnt.items():
            if c >= self.macro_min and sub not in self.macros:
                self.macros.append(sub)
                self.events.append(("macro", sub, c))

    # ------------------------------------------------------------------ protocol
    def learn(self, ctx, x, y):
        X, Y = np.asarray(x, np.int64), np.asarray(y, np.int64)
        if ctx in self.progs:                             # recurrence: keep if still the best explanation
            prog, b = self._explain(X, Y)
            if prog is not None and b < self._raw(Y):
                self._accept_program(ctx, prog, X, Y, "recur", b)
                self._settle()
                return
            del self.progs[ctx]
        if ctx in self.pending:
            X0, Y0 = self.pending.pop(ctx)
            X, Y = np.concatenate([X0, X]), np.concatenate([Y0, Y])
        if not self._decide(ctx, X, Y):
            self.pending[ctx] = (X, Y)
            while sum(len(v[0]) for v in self.pending.values()) > self.mem_cap:
                old = next(iter(self.pending))
                self.events.append(("drop-pending", old))
                del self.pending[old]
        self._settle()

    def adapt(self, ctx, x, y):
        prog, _ = self._explain(np.asarray(x, np.int64), np.asarray(y, np.int64))
        if prog is not None:
            self.progs[ctx] = prog

    def predict(self, ctx, x):
        prog = self.progs.get(ctx) or self.partial.get(ctx)
        X = np.asarray(x, np.int64)
        if not prog:
            return np.zeros(X.shape, np.int64)
        P = self._run(prog, X)
        return np.where(P >= 0, P, 0)

    def program(self, ctx):
        return self.progs.get(ctx)

    def stats(self):
        return {"total_params": int(len(self.N) * self.V ** 3), "n_modules": len(self.N),
                "n_macros": len(self.macros), "pending": len(self.pending),
                "stored_sequences": int(sum(len(v[0]) for v in self.pending.values())),
                "state_counts": int(sum(int(n.sum()) for n in self.N)), "programs_scored": self.n_scored}
