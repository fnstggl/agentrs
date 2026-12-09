"""MechLearner — label-free discovery of reusable local mechanisms with versioning, change detection and recurrence
(RES-E, DIRECTIVE Part 5 §15; workstream E).

For every output variable j (or a group of typed outputs that share one library, e.g. E-B4 slots) the learner keeps a
LIBRARY of mechanism VERSIONS. A version is a conjugate NIG linear model over an immutable feature map of a learned
sparse parent set (clr.mech.structure), with evidence statistics, an uncertainty model (Student-t predictive),
lineage (root / parent version), a context model (which public context values co-occur with it, learned) and a
verification history. Nothing privileged is read: no task ids, boundaries, mechanism ids, parent sets (unless a level
declares them publicly and the caller passes them), context codes' meaning or generator seeds. ``end_task`` is a no-op.

Online inference per output (rows processed in stream order):
  * the ACTIVE version scores every new row (robust Student-t log predictive, dof capped);
  * a FreshTracker scores the row under fresh models started at every position of the uncommitted window;
  * monitors (GLR / BOCPD / CUSUM / PPC, clr.mech.detect) raise alarms; the configured one triggers a decision;
  * the decision follows the six-step failure protocol of §15 on the window with an exact change point:
      1 observation reliability  — "same mean, inflated noise / outliers" (scale-mixture of the active predictive)
      2 uncertainty              — the Student-t predictive already contains epistemic variance; extrapolation that
                                   is explained by a revision of the active version is routed to step 6
      3 existing mechanisms      — switch to (re-activate) a stored version: clipped log-LR over the suffix plus a
                                   CRP prior over activation counts (sticky; recurrence re-uses, never relearns)
      4 new regime               — spawn a PROVISIONAL version only if the clipped evidence (<= c nats per row, i.e.
                                   repeated evidence) beats staying by tau_new AND every switch AND steps 1 and 6
      5 feature expansion        — at confirmation / doubling a version re-runs the parent-set search (exact backfill
                                   from the evidence log), which can add parents / features
      6 old model was wrong      — exact Bayes factor of "revised active" (prior centred at the active posterior)
                                   vs "fresh": a revision creates a CHILD version in the same lineage; the old version
                                   is preserved bit-for-bit (directive: versioning, not overwriting)
  * rows are committed to a version only after a lag (fixed-lag smoothing); a provisional version is CONFIRMED after
    n_confirm rows if it survives an exact merge test against every confirmed version (else it is retracted = merged:
    a counted false discovery); periodic exact merge rounds; after a reactivation episode an exact re-split test
    detects incorrect reuse (R2-ROUTE O3);
  * context association: for each output the learner tests which public context chunk (if any) is informative about
    its inferred version (likelihood-ratio test on the evidence log); thereafter the context enters routing per row
    (mixed batches and single examples work, novel combinations route per variable);
  * history routing: when the observation carries the previous transition, each version's likelihood of that
    transition is legitimate action-outcome evidence for routing a single query.

Prediction (query rows, no targets): per output, responsibilities over versions from (prior: current active vs usage)
x (context likelihood) x (history likelihood); with no per-row evidence the active version is used (silent switches
are only identifiable from the stream, ROUTING_IMPOSSIBILITY Thm R1). An "unknown context" component falls back to
the usage-weighted mixture and is counted.

The raw evidence log (archive) is used only for exact backfill (structure changes, re-splits, merges across feature
maps) and for audits; prediction never reads it (no episodic retrieval). It is counted in persistent memory.
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Optional

import numpy as np
from scipy import stats as sst
from scipy.special import logsumexp

from .detect import PPC, Cusum, bocpd_change_prob, glr_stat
from .features import FeatureBank, Standardizer
from .nig import NIG, FreshTracker, t_logpdf
from .structure import select_parents


@dataclasses.dataclass
class MechConfig:
    n_rff: int = 128
    n_rff_det: int = 24            # detection (fresh-model) feature width: cheap, less flexible than versions
    ls: float = 1.5
    alpha: float = 1e-2
    a0: float = 3.0
    b0_frac: float = 0.01          # b0 = a0 * b0_frac * var(y_j) on the first n_std rows (frozen empirical Bayes)
    n_std: int = 16
    dof_cap: Optional[float] = 4.0  # None = Gaussian-like scoring (X3-style, non-robust)
    clip: Optional[float] = 4.0     # per-row cap on log-LR contributions (None = unclipped)
    tau_new: float = 12.0
    tau_switch: float = 6.0
    tau_rel: float = 2.0
    min_suffix: int = 6
    lag: int = 32
    lag_ambiguous: int = 128        # extended window while the reliability (noise) explanation is competitive
    detector: str = "glr"           # glr | bocpd | cusum | ppc
    hazard: float = 1e-3
    bocpd_p: float = 0.5
    test_every: int = 16            # rows between safety tests for non-glr detectors
    crp_alpha: float = 1.0
    n_confirm: int = 48
    merge_every: int = 256
    tau_merge: float = 0.0
    struct: bool = True
    struct_max_rows: int = 1200
    max_parents: int = 6
    alpha_rev: float = 1.0
    revise: bool = True
    reliability: bool = True
    resplit: bool = True
    lam_cur: float = 0.5            # prior weight of the current active version for a query with per-row evidence
    ctx_every: int = 256
    tau_ctx: float = 30.0
    ctx_var_floor: float = 1e-4
    unknown_ctx: bool = True
    seed: int = 0


class Version:
    def __init__(self, vid: int, P: tuple, stats: NIG, t: int, root: Optional[int] = None,
                 parent: Optional[int] = None, status: str = "provisional"):
        self.vid, self.P, self.stats = int(vid), tuple(int(p) for p in P), stats
        self.status = status
        self.root = self.vid if root is None else int(root)
        self.parent = parent
        self.created = int(t)
        self.prov: list = []            # [(rows int64 array, j, weights float array)]
        self.history: list = []
        self.n_act = 0
        self.ctx_s1 = None
        self.ctx_s2 = None
        self.ctx_n = 0.0
        self.n_struct = 0.0
        self.struct_info: dict = {}

    def log(self, t, kind, **kw):
        self.history.append({"t": int(t), "kind": kind, **{k: _js(v) for k, v in kw.items()}})


def _js(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, tuple):
        return list(v)
    return v


class Library:
    def __init__(self, lid: int, outputs: list, d_al: int, cand: list):
        self.lid, self.outputs, self.d_al, self.cand = lid, list(outputs), int(d_al), list(cand)
        self.versions: dict[int, Version] = {}
        self.next_id = 0
        self.std = Standardizer()
        self.b0 = None
        self.n_activations = 0


class OutState:
    def __init__(self, j: int, lib: int, cols: np.ndarray, declared_P: Optional[tuple]):
        self.j, self.lib, self.cols, self.declared_P = j, lib, np.asarray(cols, int), declared_P
        self.active: Optional[int] = None
        self.buf: list = []
        self.ll: list = []
        self.cs_clip = np.zeros(0)
        self.cs_raw = np.zeros(0)
        self.tracker: Optional[FreshTracker] = None
        self.cusum = Cusum()
        self.ppc = PPC()
        self.alarm_counts = {"glr": 0, "bocpd": 0, "cusum": 0, "ppc": 0}
        self.since_test = 0
        self.ep_start = 0
        self.ctx_chunk: Optional[int] = None
        self.ctx_declared = False
        self.wt: dict = {}
        self.rel_logged = False


class MechLearner:
    """clr Learner contract: observe(x, y), predict(x), end_task (no-op), state_dict / load_state_dict, resources,
    diagnostics. ``layout`` (optional, public information only):
      inputs     : candidate parent columns (default: all columns not in ctx)
      ctx_chunks : list of column lists (public context block split into chunks); ctx_map: declared chunk per output
      shared     : list (per output) of aligned input columns -> ONE library shared by all outputs (typed slots)
      parents    : declared parents per output (list of column lists; fixes the parent set: E-B10 L1/L2)
      hist       : {"o": cols, "a": cols, "lags": [{"o": cols, "a": cols}, ...]} previous transitions in x
    """

    def __init__(self, in_dim: int, out_dim: int, layout: Optional[dict] = None, name: str = "mech", **cfg):
        self.in_dim, self.out_dim = int(in_dim), int(out_dim)
        self.cfg = MechConfig(**cfg)
        self.layout = copy.deepcopy(layout or {})
        self.name = name
        L = self.layout
        ctx_cols = sorted({c for ch in (L.get("ctx_chunks") or []) for c in ch})
        self.ctx_chunks = [np.asarray(ch, int) for ch in (L.get("ctx_chunks") or [])]
        inputs = L.get("inputs") or [c for c in range(self.in_dim) if c not in set(ctx_cols)]
        self.fb = FeatureBank(self.cfg.n_rff, self.cfg.ls, seed=self.cfg.seed)
        self.fbd = FeatureBank(self.cfg.n_rff_det, self.cfg.ls, seed=self.cfg.seed + 7919)
        self.libs: list[Library] = []
        self.out: list[OutState] = []
        declared = L.get("parents")
        if L.get("shared"):
            shared = [np.asarray(c, int) for c in L["shared"]]
            d = len(shared[0])
            lib = Library(0, list(range(self.out_dim)), d, list(range(d)))
            self.libs.append(lib)
            for j in range(self.out_dim):
                dp = None
                if declared is not None:
                    dp = tuple(sorted(list(shared[j]).index(c) for c in declared[j]))
                self.out.append(OutState(j, 0, shared[j], dp))
        else:
            cols = np.asarray(inputs, int)
            for j in range(self.out_dim):
                lib = Library(j, [j], len(cols), list(range(len(cols))))
                self.libs.append(lib)
                dp = None
                if declared is not None:
                    dp = tuple(sorted(list(cols).index(c) for c in declared[j] if c in set(cols)))
                self.out.append(OutState(j, j, cols, dp))
        cmap = L.get("ctx_map")
        if cmap is not None:
            for j, c in enumerate(cmap):
                if c is not None:
                    self.out[j].ctx_chunk, self.out[j].ctx_declared = int(c), True
        self.hist = L.get("hist")
        self.X: list = []
        self.Y: list = []
        self._Xa = np.zeros((0, self.in_dim))
        self._Ya = np.zeros((0, self.out_dim))
        self.n_rows = 0
        self.ready = False
        self.events: list = []
        self.counts = {k: 0 for k in ("spawn", "switch", "revise", "reliability", "confirm", "retract", "merge",
                                      "resplit", "struct_change", "tests")}
        self.unknown_ctx_queries = 0
        self._last_merge = 0
        self._last_ctx = 0
        self._ymean = np.zeros(self.out_dim)

    # =================================================================================================================
    # archive
    # =================================================================================================================
    def _archive_add(self, X, Y) -> np.ndarray:
        r0 = self.n_rows
        self.X.append(np.asarray(X, float))
        self.Y.append(np.asarray(Y, float))
        self.n_rows += len(X)
        self._Xa = None
        return np.arange(r0, self.n_rows)

    @property
    def XA(self) -> np.ndarray:
        if self._Xa is None or len(self._Xa) != self.n_rows:
            self._Xa = np.concatenate(self.X) if self.X else np.zeros((0, self.in_dim))
            self._Ya = np.concatenate(self.Y) if self.Y else np.zeros((0, self.out_dim))
            self.X, self.Y = [self._Xa], [self._Ya]
        return self._Xa

    @property
    def YA(self) -> np.ndarray:
        _ = self.XA
        return self._Ya

    def _al(self, j: int, X: np.ndarray) -> np.ndarray:
        st = self.out[j]
        return self.libs[st.lib].std(np.asarray(X)[:, st.cols])

    def _phi(self, j: int, X: np.ndarray, P: tuple) -> np.ndarray:
        return self.fb(self._al(j, X), P)

    # =================================================================================================================
    # contract
    # =================================================================================================================
    def end_task(self, task_id=None):
        return None

    def observe(self, x, y, task_id=None):
        X = np.asarray(x, float).reshape(-1, self.in_dim)
        Y = np.asarray(y, float).reshape(len(X), -1)
        rows = self._archive_add(X, Y)
        if not self.ready:
            if self.n_rows >= self.cfg.n_std:
                self._initialize()
            return
        for j in range(self.out_dim):
            self._process(j, rows)
        self._periodic()

    def observe_event(self, ev: dict):
        self.observe(ev["x"], ev["y"])

    # =================================================================================================================
    # initialisation
    # =================================================================================================================
    def _initialize(self):
        XA, YA = self.XA, self.YA
        self._ymean = YA.mean(0)
        for lib in self.libs:
            Xal = np.concatenate([XA[:, self.out[j].cols] for j in lib.outputs], 0)
            lib.std.fit(Xal)
            v = float(np.mean([np.var(YA[:, j]) for j in lib.outputs]))
            lib.b0 = self.cfg.a0 * self.cfg.b0_frac * max(v, 1e-8)
        rows = np.arange(self.n_rows)
        for j in range(self.out_dim):
            st = self.out[j]
            lib = self.libs[st.lib]
            P = st.declared_P if st.declared_P is not None else tuple(lib.cand)
            # every output starts with its own version (sharing is decided later by exact merge tests with more
            # evidence; sharing on 64 rows absorbed different mechanisms in the tuning run)
            vid = None
            if vid is None:
                vid = self._new_version(lib, P, t=0)
            self._commit(j, rows, vid)
            self._activate(j, vid, 0)
        self.ready = True

    def _stats(self, lib: Library, F: int, m0=None, alpha=None) -> NIG:
        return NIG(F, self.cfg.alpha if alpha is None else alpha, self.cfg.a0, lib.b0, m0)

    def _new_version(self, lib: Library, P: tuple, t: int, root=None, parent=None, m0=None) -> int:
        vid = lib.next_id
        lib.next_id += 1
        F = self.fb.dim(P)
        v = Version(vid, P, self._stats(lib, F, m0, self.cfg.alpha_rev if m0 is not None else None), t, root, parent)
        v.log(t, "created", P=P, parent=parent, root=v.root)
        lib.versions[vid] = v
        return vid

    def _activate(self, j: int, vid: int, start_row: int):
        st = self.out[j]
        lib = self.libs[st.lib]
        st.active = vid
        st.ep_start = int(start_row)
        lib.versions[vid].n_act += 1
        lib.n_activations += 1
        self._reset_window(j)

    def _reset_window(self, j: int):
        st = self.out[j]
        lib = self.libs[st.lib]
        v = lib.versions[st.active]
        st.buf, st.ll = [], []
        st.wt, st.rel_logged = {}, False
        st.cs_clip, st.cs_raw = np.zeros(0), np.zeros(0)
        st.tracker = FreshTracker(self.fbd.dim(v.P), self.cfg.alpha, self.cfg.a0, lib.b0, self.cfg.dof_cap)
        st.cusum.reset()
        st.ppc.reset()
        st.since_test = 0

    # =================================================================================================================
    # per-row terms
    # =================================================================================================================
    def _ctx_vals(self, j: int, X: np.ndarray) -> Optional[np.ndarray]:
        st = self.out[j]
        if st.ctx_chunk is None:
            return None
        return np.asarray(X)[:, self.ctx_chunks[st.ctx_chunk]]

    def _ctx_var(self, lib: Library) -> Optional[np.ndarray]:
        num, den = None, 0.0
        for v in lib.versions.values():
            if v.status in ("merged",) or v.ctx_n < 2:
                continue
            ss = v.ctx_s2 - v.ctx_s1 ** 2 / v.ctx_n
            num = ss if num is None else num + ss
            den += v.ctx_n - 1
        if num is None or den <= 0:
            return None
        return np.maximum(num / den, self.cfg.ctx_var_floor)

    def _ctx_pool(self, lib: Library):
        s1 = s2 = None
        n = 0.0
        for v in lib.versions.values():
            if v.status == "merged" or v.ctx_n <= 0:
                continue
            s1 = v.ctx_s1 if s1 is None else s1 + v.ctx_s1
            s2 = v.ctx_s2 if s2 is None else s2 + v.ctx_s2
            n += v.ctx_n
        if s1 is None or n < 2:
            return None
        mu = s1 / n
        var = np.maximum(s2 / n - mu ** 2, self.cfg.ctx_var_floor)
        return mu, var

    def _ctx_logpdf(self, lib: Library, v: Version, C: np.ndarray) -> np.ndarray:
        var = self._ctx_var(lib)
        pool = self._ctx_pool(lib)
        if var is None or pool is None:
            return np.zeros(len(C))
        if v.ctx_n >= 2:
            mu = v.ctx_s1 / v.ctx_n
            vv = var * (1.0 + 1.0 / v.ctx_n)
        else:
            mu, vv = pool
        return _gauss_diag(C, mu, vv)

    def _ctx_pool_logpdf(self, lib: Library, C: np.ndarray) -> np.ndarray:
        pool = self._ctx_pool(lib)
        if pool is None:
            return np.zeros(len(C))
        return _gauss_diag(C, pool[0], pool[1])

    def _hist_pairs(self, j: int, X: np.ndarray):
        """(x_prev rows (n, in_dim), y_prev (n,), valid (n,)) for output j from the history block, or None."""
        H = self.hist
        if not H or not H.get("lags"):
            return None
        X = np.asarray(X, float)
        lags = [{"o": np.asarray(g["o"], int), "a": np.asarray(g["a"], int)} for g in H["lags"]]
        o, a = np.asarray(H["o"], int), np.asarray(H["a"], int)
        Xp = X.copy()
        Xp[:, o] = X[:, lags[0]["o"]]
        Xp[:, a] = X[:, lags[0]["a"]]
        for li in range(len(lags)):
            src = lags[li + 1] if li + 1 < len(lags) else None
            for key in ("o", "a"):
                Xp[:, lags[li][key]] = X[:, src[key]] if src is not None else 0.0
        yprev = X[:, o[j]] - X[:, lags[0]["o"][j]]
        valid = np.abs(X[:, np.concatenate([lags[0]["o"], lags[0]["a"]])]).sum(1) > 0
        return Xp, yprev, valid

    def _hist_logpdf(self, j: int, v: Version, hp) -> np.ndarray:
        Xp, yp, valid = hp
        out = np.zeros(len(yp))
        if valid.any():
            Phi = self._phi(j, Xp[valid], v.P)
            out[valid] = v.stats.logpred(Phi, yp[valid], self.cfg.dof_cap)
        return out

    # =================================================================================================================
    # online processing
    # =================================================================================================================
    def _process(self, j: int, rows: np.ndarray):
        cfg = self.cfg
        st = self.out[j]
        lib = self.libs[st.lib]
        v = lib.versions[st.active]
        XA, YA = self.XA, self.YA
        X, y = XA[rows], YA[rows, j]
        Phi = self._phi(j, X, v.P)
        loc, s2, dof = v.stats.predictive(Phi)
        dof_s = dof if cfg.dof_cap is None else min(dof, cfg.dof_cap)
        ll = t_logpdf(y, loc, s2, dof_s)
        zt = (y - loc) / np.sqrt(s2)
        pit = sst.t.cdf(zt, dof_s)
        z = sst.norm.ppf(np.clip(pit, 1e-12, 1 - 1e-12))
        dnew = np.zeros(len(rows))
        C = self._ctx_vals(j, X)
        if C is not None:
            dnew += self._ctx_pool_logpdf(lib, C) - self._ctx_logpdf(lib, v, C)
        Phid = self.fbd(self._al(j, X), v.P)
        for i in range(len(rows)):
            st.buf.append(int(rows[i]))
            st.ll.append(float(ll[i]))
            lp = st.tracker.step(Phid[i], y[i])
            diff = lp - ll[i] + dnew[i]
            st.cs_raw = np.concatenate([st.cs_raw, [0.0]]) + diff
            st.cs_clip = np.concatenate([st.cs_clip, [0.0]]) + (diff if cfg.clip is None else np.minimum(diff, cfg.clip))
        # monitors (all are run; the configured one triggers decisions)
        alarms = {"cusum": st.cusum.update(z), "ppc": st.ppc.update(pit)}
        n = len(st.buf)
        g, _ = glr_stat(st.cs_clip, n, cfg.min_suffix)
        alarms["glr"] = bool(g > cfg.tau_new or g > cfg.tau_switch)
        pc, _ = bocpd_change_prob(np.asarray(st.ll), st.cs_raw, cfg.hazard)
        alarms["bocpd"] = bool(pc > cfg.bocpd_p)
        for k_, a_ in alarms.items():
            st.alarm_counts[k_] += int(a_)
        st.since_test += len(rows)
        trigger = alarms.get(cfg.detector, False) or (cfg.detector != "glr" and st.since_test >= cfg.test_every)
        if cfg.detector == "glr":
            trigger = True
        if trigger and n >= cfg.min_suffix:
            st.since_test = 0
            self._decide(j)
        self._commit_lagged(j)

    def _commit_lagged(self, j: int):
        st = self.out[j]
        extra = len(st.buf) - (self.cfg.lag_ambiguous if st.rel_logged else self.cfg.lag)
        if extra <= 0:
            return
        rows = np.asarray(st.buf[:extra], int)
        w = np.array([st.wt.pop(int(r), 1.0) for r in rows])
        self._commit(j, rows, st.active, w=w)
        st.buf, st.ll = st.buf[extra:], st.ll[extra:]
        st.tracker.drop(extra)
        st.cs_clip, st.cs_raw = st.cs_clip[extra:], st.cs_raw[extra:]
        # the dropped rows' contributions remain inside the surviving runs' sums only for runs that started later
        # (runs are aligned with rows, so the surviving runs never contained the dropped rows): nothing to correct.

    def _commit(self, j: int, rows: np.ndarray, vid: int, w=None):
        rows = np.asarray(rows, int)
        if len(rows) == 0:
            return
        st = self.out[j]
        lib = self.libs[st.lib]
        v = lib.versions[vid]
        XA, YA = self.XA, self.YA
        Phi = self._phi(j, XA[rows], v.P)
        ww = np.ones(len(rows)) if w is None else np.broadcast_to(np.asarray(w, float), (len(rows),)).copy()
        v.stats.add(Phi, YA[rows, j], ww)
        v.prov.append((rows.copy(), int(j), ww))
        C = self._ctx_vals(j, XA[rows])
        if C is not None:
            self._ctx_add(v, C)

    def _ctx_add(self, v: Version, C: np.ndarray, sign: float = 1.0):
        if v.ctx_s1 is None:
            v.ctx_s1, v.ctx_s2, v.ctx_n = np.zeros(C.shape[1]), np.zeros(C.shape[1]), 0.0
        v.ctx_s1 = v.ctx_s1 + sign * C.sum(0)
        v.ctx_s2 = v.ctx_s2 + sign * (C ** 2).sum(0)
        v.ctx_n += sign * len(C)

    # =================================================================================================================
    # the six-step decision
    # =================================================================================================================
    def _decide(self, j: int):
        cfg = self.cfg
        st = self.out[j]
        lib = self.libs[st.lib]
        cur = lib.versions[st.active]
        self.counts["tests"] += 1
        n = len(st.buf)
        rows = np.asarray(st.buf, int)
        XA, YA = self.XA, self.YA
        Xb, yb = XA[rows], YA[rows, j]
        ll_act = np.asarray(st.ll)
        clipf = (lambda d: d) if cfg.clip is None else (lambda d: np.minimum(d, cfg.clip))
        hi = n - cfg.min_suffix + 1
        N = lib.n_activations + cfg.crp_alpha
        # -- step 4 candidate: new regime (fresh model since tau) ------------------------------------------------------
        g_new, tau_new = glr_stat(st.cs_clip, n, cfg.min_suffix)
        lo_new = np.log(cfg.crp_alpha / N)
        # -- step 3 candidates: existing versions ---------------------------------------------------------------------
        C = self._ctx_vals(j, Xb)
        cact = self._ctx_logpdf(lib, cur, C) if C is not None else 0.0
        hp = self._hist_pairs(j, Xb)
        hact = self._hist_logpdf(j, cur, hp) if hp is not None else 0.0
        best_sw, best_k, best_tau_k = -np.inf, None, -1
        diffs = {}
        for k, v in lib.versions.items():
            if k == st.active or v.status == "merged" or v.stats.n < cfg.min_suffix:
                continue
            llk = v.stats.logpred(self._phi(j, Xb, v.P), yb, cfg.dof_cap)
            d = llk - ll_act
            if C is not None:
                d = d + self._ctx_logpdf(lib, v, C) - cact
            if hp is not None:
                d = d + self._hist_logpdf(j, v, hp) - hact
            diffs[k] = d
            cs = np.cumsum(clipf(d)[::-1])[::-1]
            if hi <= 0:
                continue
            r = int(np.argmax(cs[:hi]))
            sc = float(cs[r]) + np.log(max(v.n_act, 1) / N)
            if sc > best_sw:
                best_sw, best_k, best_tau_k = sc, k, r
        sc_new = g_new + lo_new if tau_new >= 0 else -np.inf
        # CHANGE DETECTION on clipped evidence (robust: <= c nats per row, i.e. repeated evidence)
        trig_new = sc_new > cfg.tau_new
        trig_sw = best_sw > cfg.tau_switch
        if not (trig_new or trig_sw):
            return
        tau = tau_new if (trig_new and (sc_new >= best_sw or not trig_sw)) else best_tau_k
        # CHOICE among explanations on UNCLIPPED evidence over the same suffix [tau, n): once a change is detected,
        # every alternative is better than the (wrong) active version by more than the cap, so clipped scores tie and
        # would favour whichever is tested first (the incorrect-reuse failure observed on E-B4 tuning seed 100)
        raw = {"new": float(st.cs_raw[tau]) + lo_new}
        for k, d in diffs.items():
            raw[k] = float(d[tau:].sum()) + np.log(max(lib.versions[k].n_act, 1) / N)
        win = max(raw, key=raw.get)
        trig_raw = raw[win]
        if win != "new" and trig_raw <= cfg.tau_switch:
            return
        if win == "new" and trig_raw <= cfg.tau_new:
            return
        # -- step 1: observation reliability (same mean, inflated noise / outliers) -----------------------------------
        if cfg.reliability:
            loc, s2, dof = cur.stats.predictive(self._phi(j, Xb, cur.P))
            dof = dof if cfg.dof_cap is None else min(dof, cfg.dof_cap)
            scales = (1.5, 2.0, 3.0, 5.0, 10.0)
            sums = []
            for sc in scales:
                d = t_logpdf(yb[tau:], loc[tau:], s2[tau:] * sc * sc, dof) - ll_act[tau:]
                sums.append(float(d.sum()))
            s_noise = float(logsumexp(sums) - np.log(len(scales)))
            if s_noise >= trig_raw - cfg.tau_rel:
                smap = scales[int(np.argmax(sums))]
                self._apply_reliability(j, tau, smap, s_noise, trig_raw)
                return
        # -- step 3: existing mechanism (re-activation) -----------------------------------------------------------------
        if win != "new":
            self._apply_switch(j, win, tau, trig_raw)
            return
        sc_new = trig_raw
        # -- steps 6 / 4: revision of the active version vs a new version ---------------------------------------------
        Phi_s = self._phi(j, Xb[tau:], cur.P)
        fresh = self._stats(lib, Phi_s.shape[1])
        fresh.add(Phi_s, yb[tau:])
        l_fresh = fresh.lml()
        if cfg.revise and cur.stats.n > 0:
            rev = self._stats(lib, Phi_s.shape[1], m0=cur.stats.post()["m"], alpha=cfg.alpha_rev)
            rev.add(Phi_s, yb[tau:])
            l_rev = rev.lml()
            if l_rev >= l_fresh:
                self._apply_spawn(j, tau, sc_new, revise=True, bf=l_rev - l_fresh)
                return
        self._apply_spawn(j, tau, sc_new, revise=False, bf=0.0)

    def _split_window(self, j: int, tau: int):
        st = self.out[j]
        rows = np.asarray(st.buf, int)
        return rows[:tau], rows[tau:]

    def _end_episode(self, j: int, new_start: int):
        """Called before the active version of output j changes: re-split test on reactivation episodes."""
        cfg = self.cfg
        st = self.out[j]
        if not cfg.resplit:
            return
        lib = self.libs[st.lib]
        v = lib.versions[st.active]
        if v.status == "merged" or v.created >= st.ep_start:
            return                                     # not a reactivation (the version was born in this episode)
        ep_rows, ep_w = self._episode_rows(v, j, st.ep_start, new_start)
        if len(ep_rows) < cfg.n_confirm or v.stats.n - len(ep_rows) < cfg.n_confirm:
            return
        XA, YA = self.XA, self.YA
        Phi = self._phi(j, XA[ep_rows], v.P)
        E = self._stats(lib, Phi.shape[1])
        E.add(Phi, YA[ep_rows, j], ep_w)
        rest = v.stats.copy().iadd_stats(E, -1.0)
        bf = rest.lml() + E.lml() - v.stats.lml()
        if bf > cfg.tau_new:
            nv = self._new_version(lib, v.P, self.n_rows)
            nvv = lib.versions[nv]
            nvv.stats = E
            nvv.status = "confirmed"
            v.stats = rest
            # move provenance
            keep = []
            for (r, jj, w) in v.prov:
                if jj == j:
                    m = (r >= st.ep_start) & (r < new_start)
                    if m.any():
                        nvv.prov.append((r[m], jj, w[m]))
                    if (~m).any():
                        keep.append((r[~m], jj, w[~m]))
                else:
                    keep.append((r, jj, w))
            v.prov = keep
            self._rebuild_ctx(lib, v)
            self._rebuild_ctx(lib, nvv)
            v.log(self.n_rows, "resplit", into=nv, bf=bf, rows=len(ep_rows))
            nvv.log(self.n_rows, "resplit_from", source=v.vid, bf=bf)
            self.counts["resplit"] += 1
            self.events.append({"t": self.n_rows, "j": j, "kind": "resplit", "from": v.vid, "to": nv, "bf": bf})

    def _episode_rows(self, v: Version, j: int, r0: int, r1: int):
        rr, ww = [], []
        for (r, jj, w) in v.prov:
            if jj != j:
                continue
            m = (r >= r0) & (r < r1)
            if m.any():
                rr.append(r[m])
                ww.append(w[m])
        if not rr:
            return np.zeros(0, int), np.zeros(0)
        return np.concatenate(rr), np.concatenate(ww)

    def _apply_switch(self, j: int, k: int, tau: int, score: float):
        st = self.out[j]
        lib = self.libs[st.lib]
        pre, suf = self._split_window(j, tau)
        old = st.active
        self._commit(j, pre, old, w=np.array([st.wt.get(int(r), 1.0) for r in pre]))
        start = int(suf[0]) if len(suf) else self.n_rows
        self._end_episode(j, start)
        self._commit(j, suf, k)
        lib.versions[k].log(self.n_rows, "reactivated", output=j, at_row=start, score=score, from_version=old)
        self.counts["switch"] += 1
        self.events.append({"t": self.n_rows, "j": j, "kind": "switch", "from": old, "to": k, "at_row": start,
                            "score": score})
        self._activate(j, k, start)

    def _apply_spawn(self, j: int, tau: int, score: float, revise: bool, bf: float):
        st = self.out[j]
        lib = self.libs[st.lib]
        cur = lib.versions[st.active]
        pre, suf = self._split_window(j, tau)
        old = st.active
        self._commit(j, pre, old, w=np.array([st.wt.get(int(r), 1.0) for r in pre]))
        start = int(suf[0]) if len(suf) else self.n_rows
        self._end_episode(j, start)
        if revise:
            nv = self._new_version(lib, cur.P, self.n_rows, root=cur.root, parent=cur.vid, m0=cur.stats.post()["m"])
            kind = "revise"
        else:
            nv = self._new_version(lib, cur.P, self.n_rows)
            kind = "spawn"
        self._commit(j, suf, nv)
        lib.versions[nv].log(self.n_rows, kind, output=j, at_row=start, score=score, bf_revise_vs_fresh=bf,
                             from_version=old)
        self.counts[kind] += 1
        self.events.append({"t": self.n_rows, "j": j, "kind": kind, "from": old, "to": nv, "at_row": start,
                            "score": score})
        self._activate(j, nv, start)

    def _apply_reliability(self, j: int, tau: int, s: float, s_noise: float, trig: float):
        """Step 1 outcome: the window is explained by the active mean with inflated noise / outliers. No version is
        allocated and nothing is committed early: the suffix rows are only marked for down-weighted commitment
        (weight 1/s^2) and stay in the window, so a genuine change keeps accumulating evidence."""
        st = self.out[j]
        lib = self.libs[st.lib]
        pre, suf = self._split_window(j, tau)
        for r in suf:
            st.wt[int(r)] = 1.0 / (s * s)
        if not st.rel_logged:
            lib.versions[st.active].log(self.n_rows, "reliability", output=j, scale=s, s_noise=s_noise,
                                        trigger=trig, rows=len(suf))
            self.counts["reliability"] += 1
            self.events.append({"t": self.n_rows, "j": j, "kind": "reliability", "version": st.active, "scale": s,
                                "at_row": int(suf[0]) if len(suf) else self.n_rows})
            st.rel_logged = True

    # =================================================================================================================
    # periodic: confirmation, structure, merges, context association
    # =================================================================================================================
    def _periodic(self):
        cfg = self.cfg
        for lib in self.libs:
            for k in list(lib.versions):
                v = lib.versions.get(k)
                if v is None or v.status == "merged":
                    continue
                if v.status == "provisional" and v.stats.n >= cfg.n_confirm:
                    self._confirm(lib, v)
                elif v.status == "confirmed" and cfg.struct and v.stats.n >= 2 * max(v.n_struct, 1) and \
                        v.n_struct < cfg.struct_max_rows:
                    self._structure(lib, v)
        if self.n_rows - self._last_merge >= cfg.merge_every:
            self._last_merge = self.n_rows
            for lib in self.libs:
                self._merge_round(lib)
        if self.ctx_chunks and self.n_rows - self._last_ctx >= cfg.ctx_every:
            self._last_ctx = self.n_rows
            self._ctx_association()

    def _rows_of(self, v: Version, max_rows: Optional[int] = None):
        if not v.prov:
            return [], np.zeros(0)
        out = []
        for (r, jj, w) in v.prov:
            out.append((r, jj, w))
        if max_rows is not None:
            tot = sum(len(r) for r, _, _ in out)
            if tot > max_rows:   # keep the most recent rows (exact subset of the evidence log)
                keep, acc = [], 0
                for (r, jj, w) in reversed(out):
                    take = min(len(r), max_rows - acc)
                    if take <= 0:
                        break
                    keep.append((r[-take:], jj, w[-take:]))
                    acc += take
                out = list(reversed(keep))
        return out

    def _design(self, lib: Library, v: Version, P: tuple, max_rows=None):
        XA, YA = self.XA, self.YA
        Xs, ys, ws = [], [], []
        for (r, jj, w) in self._rows_of(v, max_rows):
            Xs.append(self._al(jj, XA[r]))
            ys.append(YA[r, jj])
            ws.append(w)
        if not Xs:
            return np.zeros((0, lib.d_al)), np.zeros(0), np.zeros(0)
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)

    def _rebuild(self, lib: Library, v: Version, P: tuple):
        Xs, y, w = self._design(lib, v, P)
        F = self.fb.dim(P)
        s = NIG(F, v.stats.alpha, v.stats.a0, v.stats.b0, None if v.stats.m0 is None or P == v.P else None)
        if v.stats.m0 is not None and P == v.P:
            s.m0 = v.stats.m0.copy()
        s.add(self.fb(Xs, P), y, w)
        v.stats = s
        v.P = tuple(P)

    def _structure(self, lib: Library, v: Version):
        cfg = self.cfg
        decl = {self.out[j].declared_P for j in lib.outputs}
        v.n_struct = v.stats.n
        if len(decl) == 1 and None not in decl:
            return
        Xs, y, w = self._design(lib, v, v.P, cfg.struct_max_rows)
        if len(y) < cfg.min_suffix * 2:
            return
        res = select_parents(self.fb, Xs, y, lib.cand, cfg.alpha, cfg.a0, lib.b0, w, cfg.max_parents)
        v.struct_info = {"P": list(res["P"]), "score": res["score"], "marginal": {str(k): float(x) for k, x in
                                                                                  res["marginal"].items()},
                         "n": int(len(y))}
        if tuple(res["P"]) != v.P:
            old = v.P
            self._rebuild(lib, v, tuple(res["P"]))
            v.log(self.n_rows, "structure", old=old, new=v.P, n=len(y))
            self.counts["struct_change"] += 1
            for j in lib.outputs:
                if self.out[j].active == v.vid:
                    self._replay_window(j)

    def _replay_window(self, j: int):
        """Rebuild the window statistics of output j after its active version's feature map changed."""
        st = self.out[j]
        rows = list(st.buf)
        ep, wt, rl = st.ep_start, dict(st.wt), st.rel_logged
        self._reset_window(j)
        st.ep_start, st.wt, st.rel_logged = ep, wt, rl
        if not rows:
            return
        cfg = self.cfg
        lib = self.libs[st.lib]
        v = lib.versions[st.active]
        X, y = self.XA[rows], self.YA[rows, j]
        Phi = self._phi(j, X, v.P)
        Phid = self.fbd(self._al(j, X), v.P)
        ll = v.stats.logpred(Phi, y, cfg.dof_cap)
        for i, r in enumerate(rows):
            st.buf.append(int(r))
            st.ll.append(float(ll[i]))
            lp = st.tracker.step(Phid[i], y[i])
            diff = lp - ll[i]
            st.cs_raw = np.concatenate([st.cs_raw, [0.0]]) + diff
            st.cs_clip = np.concatenate([st.cs_clip, [0.0]]) + (diff if cfg.clip is None else
                                                               np.minimum(diff, cfg.clip))

    def _union_stats(self, lib: Library, a: Version, b: Version):
        """Stats of a and b on a common feature map (exact refit from the evidence log when the maps differ)."""
        if a.P == b.P:
            return a.stats, b.stats
        P = tuple(sorted(set(a.P) | set(b.P)))
        out = []
        for v in (a, b):
            Xs, y, w = self._design(lib, v, P)
            s = NIG(self.fb.dim(P), self.cfg.alpha, self.cfg.a0, lib.b0)
            s.add(self.fb(Xs, P), y, w)
            out.append(s)
        return out[0], out[1]

    def _ctx_lml(self, lib: Library, v: Version, s1=None, s2=None, n=None) -> float:
        """log marginal likelihood of a version's context values: N(mu, var) per dim with the pooled within-version
        variance (plug-in) and a conjugate N(pool mean, pool var) prior on mu."""
        var = self._ctx_var(lib)
        pool = self._ctx_pool(lib)
        s1 = v.ctx_s1 if s1 is None else s1
        s2 = v.ctx_s2 if s2 is None else s2
        n = v.ctx_n if n is None else n
        if var is None or pool is None or s1 is None or n < 1:
            return 0.0
        mu0, t2 = pool
        xb = s1 / n
        ss = np.maximum(s2 - s1 ** 2 / n, 0.0)
        return float((-0.5 * n * np.log(2 * np.pi * var) + 0.5 * np.log(var / (var + n * t2)) - ss / (2 * var)
                      - n * (xb - mu0) ** 2 / (2 * (var + n * t2))).sum())

    def _merge_bf(self, lib: Library, a: Version, b: Version) -> float:
        ctx = 0.0
        if a.ctx_s1 is not None and b.ctx_s1 is not None and a.ctx_n >= 1 and b.ctx_n >= 1:
            ctx = self._ctx_lml(lib, a, a.ctx_s1 + b.ctx_s1, a.ctx_s2 + b.ctx_s2, a.ctx_n + b.ctx_n) - \
                self._ctx_lml(lib, a) - self._ctx_lml(lib, b)
        return self._merge_bf_fn(lib, a, b) + ctx

    def _merge_bf_fn(self, lib: Library, a: Version, b: Version) -> float:
        sa, sb = self._union_stats(lib, a, b)
        if sa.m0 is not None or sb.m0 is not None:
            sa = NIG.from_state({**sa.state(), "m0": None}) if sa.m0 is not None else sa
            sb = NIG.from_state({**sb.state(), "m0": None}) if sb.m0 is not None else sb
            sa.m0 = sb.m0 = None
        return sa.merged(sb).lml() - sa.lml() - sb.lml()

    def _confirm(self, lib: Library, v: Version):
        cfg = self.cfg
        if cfg.struct:
            self._structure(lib, v)
        best, bk = -np.inf, None
        for k, o in lib.versions.items():
            if k == v.vid or o.status != "confirmed":
                continue
            bf = self._merge_bf(lib, o, v)
            if bf > best:
                best, bk = bf, k
        if bk is not None and best > cfg.tau_merge:
            self._merge(lib, bk, v.vid, best, retract=True)
        else:
            v.status = "confirmed"
            v.log(self.n_rows, "confirmed", n=v.stats.n, best_merge_bf=best if bk is not None else None)
            self.counts["confirm"] += 1

    def _merge(self, lib: Library, keep: int, gone: int, bf: float, retract: bool = False):
        a, b = lib.versions[keep], lib.versions[gone]
        b.status = "merged"
        a.prov.extend(b.prov)
        if a.P == b.P and (a.stats.m0 is None) == (b.stats.m0 is None):
            a.stats = a.stats.merged(b.stats)
        else:
            self._rebuild(lib, a, a.P)
        self._rebuild_ctx(lib, a)
        a.n_act += b.n_act
        a.log(self.n_rows, "absorbed", other=gone, bf=bf, retract=retract)
        b.log(self.n_rows, "merged_into", other=keep, bf=bf, retract=retract)
        self.counts["retract" if retract else "merge"] += 1
        self.events.append({"t": self.n_rows, "kind": "retract" if retract else "merge", "keep": keep, "gone": gone,
                            "lib": lib.lid, "bf": bf})
        for j in lib.outputs:
            st = self.out[j]
            if st.active == gone:
                st.active = keep
                self._replay_window(j)
            elif st.active == keep:
                self._replay_window(j)

    def _merge_round(self, lib: Library):
        cfg = self.cfg
        changed = True
        while changed:
            changed = False
            vs = [v for v in lib.versions.values() if v.status != "merged" and v.stats.n >= cfg.min_suffix]
            best = (cfg.tau_merge, None, None)
            for i in range(len(vs)):
                for k in range(i + 1, len(vs)):
                    a, b = vs[i], vs[k]
                    if a.P != b.P:
                        continue
                    bf = self._merge_bf(lib, a, b)
                    if bf > best[0]:
                        best = (bf, a.vid, b.vid)
            if best[1] is not None:
                keep, gone = (best[1], best[2]) if lib.versions[best[1]].created <= lib.versions[best[2]].created \
                    else (best[2], best[1])
                retract = lib.versions[gone].status == "provisional"
                self._merge(lib, keep, gone, best[0], retract=retract)
                changed = True

    def _rebuild_ctx(self, lib: Library, v: Version):
        v.ctx_s1 = v.ctx_s2 = None
        v.ctx_n = 0.0
        XA = self.XA
        for (r, jj, w) in v.prov:
            C = self._ctx_vals(jj, XA[r])
            if C is not None:
                self._ctx_add(v, C)

    def _ctx_association(self):
        """Which public context chunk (if any) carries information about each output's inferred version?"""
        cfg = self.cfg
        XA = self.XA
        for j in range(self.out_dim):
            st = self.out[j]
            if st.ctx_declared:
                continue
            lib = self.libs[st.lib]
            vs = [v for v in lib.versions.values() if v.status != "merged"]
            rows, labels = [], []
            for v in vs:
                for (r, jj, w) in v.prov:
                    if jj == j:
                        rows.append(r)
                        labels.append(np.full(len(r), v.vid))
            if len(vs) < 2 or not rows:
                continue
            rows, labels = np.concatenate(rows), np.concatenate(labels)
            if len(rows) > 3000:
                sel = np.random.default_rng(self.n_rows).choice(len(rows), 3000, replace=False)
                rows, labels = rows[sel], labels[sel]
            ks = np.unique(labels)
            if len(ks) < 2:
                continue
            best, bc = -np.inf, None
            scores = []
            for c, cols in enumerate(self.ctx_chunks):
                Cv = XA[rows][:, cols]
                mu_p, var_p = Cv.mean(0), np.maximum(Cv.var(0), cfg.ctx_var_floor)
                lp_pool = _gauss_diag(Cv, mu_p, var_p).sum()
                ss = np.zeros(len(cols))
                mus = {}
                for k in ks:
                    m = labels == k
                    mus[k] = Cv[m].mean(0)
                    ss += ((Cv[m] - mus[k]) ** 2).sum(0)
                var_w = np.maximum(ss / max(len(rows) - len(ks), 1), cfg.ctx_var_floor)
                lp = sum(_gauss_diag(Cv[labels == k], mus[k], var_w).sum() for k in ks)
                lr = float(lp - lp_pool - 0.5 * (len(ks) - 1) * len(cols) * np.log(len(rows)))
                scores.append(lr)
                if lr > best:
                    best, bc = lr, c
            if bc is not None and best > cfg.tau_ctx and bc != st.ctx_chunk:
                st.ctx_chunk = bc
                for v in lib.versions.values():
                    self._rebuild_ctx(lib, v)
                self.events.append({"t": self.n_rows, "j": j, "kind": "ctx_association", "chunk": bc, "lr": best,
                                    "scores": scores})

    # =================================================================================================================
    # prediction
    # =================================================================================================================
    def _route_weights(self, j: int, X: np.ndarray):
        """(versions list, weights (n, K), unknown mask (n,)) for query rows of output j."""
        cfg = self.cfg
        st = self.out[j]
        lib = self.libs[st.lib]
        vs = [v for v in lib.versions.values() if v.status != "merged" and (v.stats.n >= cfg.min_suffix or
                                                                             v.vid == st.active)]
        n = len(X)
        C = self._ctx_vals(j, X)
        hp = self._hist_pairs(j, X) if self.hist else None
        evid = C is not None or (hp is not None and hp[2].any())
        if not evid or len(vs) == 1:
            W = np.array([[1.0 if v.vid == st.active else 0.0 for v in vs]] * n)
            return vs, W, np.zeros(n, bool)
        tot = sum(max(v.stats.n, 0.0) for v in vs)
        prior = np.array([cfg.lam_cur * (v.vid == st.active) + (1 - cfg.lam_cur) * max(v.stats.n, 0.0) / tot
                          for v in vs])
        LW = np.repeat(np.log(np.maximum(prior, 1e-300))[None], n, 0)
        unknown = np.zeros(n, bool)
        if C is not None:
            LC = np.stack([self._ctx_logpdf(lib, v, C) for v in vs], 1)
            LW = LW + LC
            if cfg.unknown_ctx:
                lpool = self._ctx_pool_logpdf(lib, C)
                # an "unknown context" component: a broad (pooled) context density with prior weight 1/(K+1)
                unknown = lpool + np.log(1.0 / (len(vs) + 1)) > logsumexp(LC + np.log(prior)[None], axis=1)
        if hp is not None:
            LH = np.stack([self._hist_logpdf(j, v, hp) for v in vs], 1)
            LW = LW + LH
        W = np.exp(LW - logsumexp(LW, axis=1, keepdims=True))
        if unknown.any():
            u = np.array([max(v.stats.n, 0.0) / tot for v in vs])
            W[unknown] = u[None]
        return vs, W, unknown

    def predict(self, x, task_id=None):
        X = np.asarray(x, float).reshape(-1, self.in_dim)
        n = len(X)
        if not self.ready:
            return np.repeat(self._mean_y()[None], n, 0)
        out = np.zeros((n, self.out_dim))
        for j in range(self.out_dim):
            vs, W, unk = self._route_weights(j, X)
            self.unknown_ctx_queries += int(unk.sum())
            for k, v in enumerate(vs):
                m = W[:, k] > 1e-9
                if m.any():
                    out[m, j] += W[m, k] * v.stats.mean(self._phi(j, X[m], v.P))
        return out

    def predict_assigned(self, x, assign) -> np.ndarray:
        """Prediction with an externally chosen version id per (row, output) (e.g. an agent's own online
        identification from its action-outcome history); unknown ids fall back to the default routing."""
        X = np.asarray(x, float).reshape(-1, self.in_dim)
        assign = np.asarray(assign, int)
        out = np.zeros((len(X), self.out_dim))
        if not self.ready:
            return np.repeat(self._mean_y()[None], len(X), 0)
        for j in range(self.out_dim):
            lib = self.libs[self.out[j].lib]
            done = np.zeros(len(X), bool)
            for k in np.unique(assign[:, j]):
                v = lib.versions.get(int(k))
                if v is None or v.status == "merged":
                    continue
                m = assign[:, j] == k
                out[m, j] = v.stats.mean(self._phi(j, X[m], v.P))
                done |= m
            if (~done).any():
                vs, W, _ = self._route_weights(j, X[~done])
                acc = np.zeros(int((~done).sum()))
                for q, v in enumerate(vs):
                    mm = W[:, q] > 1e-9
                    if mm.any():
                        acc[mm] += W[mm, q] * v.stats.mean(self._phi(j, X[~done][mm], v.P))
                out[~done, j] = acc
        return out

    def route(self, x) -> np.ndarray:
        """clr.evalx routing diagnostic: ONE label per query row = the tuple of per-output MAP version ids encoded as
        an int (mixed radix). Per-output ids: ``route_outputs``."""
        R = self.route_outputs(x)
        base = 1 + max([max(lib.versions) for lib in self.libs if lib.versions] or [0])
        code = np.zeros(len(R), np.int64)
        for j in range(R.shape[1]):
            code = code * (base + 1) + (R[:, j] + 1)
        return code

    def route_outputs(self, x) -> np.ndarray:
        """MAP version id per (row, output) for query rows (diagnostic; evaluator maps ids to truth)."""
        X = np.asarray(x, float).reshape(-1, self.in_dim)
        R = np.full((len(X), self.out_dim), -1, int)
        if not self.ready:
            return R
        for j in range(self.out_dim):
            vs, W, _ = self._route_weights(j, X)
            ids = np.array([v.vid for v in vs])
            R[:, j] = ids[W.argmax(1)]
        return R

    def _mean_y(self):
        return self.YA.mean(0) if self.n_rows else np.zeros(self.out_dim)

    # =================================================================================================================
    # accounting, diagnostics, persistence
    # =================================================================================================================
    def library_summary(self) -> list:
        out = []
        for lib in self.libs:
            vs = []
            for v in lib.versions.values():
                vs.append({"vid": v.vid, "status": v.status, "P": list(v.P), "n": float(v.stats.n), "root": v.root,
                           "parent": v.parent, "n_act": v.n_act, "created": v.created,
                           "noise_sd": float(np.sqrt(v.stats.noise_var())) if v.stats.n > 0 else None,
                           "struct": v.struct_info, "history": v.history})
            out.append({"lib": lib.lid, "outputs": lib.outputs, "versions": vs})
        return out

    def n_modules(self, which: str = "confirmed") -> int:
        tot = 0
        for lib in self.libs:
            for v in lib.versions.values():
                if which == "confirmed" and v.status == "confirmed":
                    tot += 1
                elif which == "all" and v.status != "merged":
                    tot += 1
        return tot

    def n_lineages(self) -> int:
        return sum(len({v.root for v in lib.versions.values() if v.status == "confirmed"}) for lib in self.libs)

    def diagnostics(self) -> dict:
        return {"n_modules_confirmed": self.n_modules("confirmed"), "n_modules_all": self.n_modules("all"),
                "n_lineages": self.n_lineages(), "counts": dict(self.counts),
                "alarms": [dict(st.alarm_counts) for st in self.out],
                "active": [st.active for st in self.out], "ctx_chunk": [st.ctx_chunk for st in self.out],
                "unknown_ctx_queries": int(self.unknown_ctx_queries)}

    def resources(self) -> dict:
        stats_floats = 0
        n_act = 0
        for lib in self.libs:
            for v in lib.versions.values():
                if v.status == "merged":
                    continue
                F = v.stats.F
                stats_floats += F * F + F + 2
                n_act += 1
        arch = self.n_rows * (self.in_dim + self.out_dim)
        feat = sum(f.params["W"].size + f.params["b"].size for f in self.fb.fams.values())
        return {"n_params_total": int(stats_floats + feat), "n_params_active": int(stats_floats),
                "persistent_bytes": int(8 * (stats_floats + feat + arch)), "archive_bytes": int(8 * arch),
                "stored_samples": int(self.n_rows), "n_versions": int(n_act)}

    def state_dict(self) -> dict:
        libs = []
        for lib in self.libs:
            vs = []
            for v in lib.versions.values():
                vs.append({"vid": v.vid, "P": list(v.P), "stats": v.stats.state(), "status": v.status,
                           "root": v.root, "parent": -1 if v.parent is None else int(v.parent), "created": v.created,
                           "n_act": v.n_act, "n_struct": float(v.n_struct),
                           "ctx": None if v.ctx_s1 is None else {"s1": v.ctx_s1, "s2": v.ctx_s2, "n": v.ctx_n},
                           "prov_rows": [r for r, _, _ in v.prov], "prov_j": [int(j) for _, j, _ in v.prov],
                           "prov_w": [w for _, _, w in v.prov]})
            libs.append({"versions": vs, "next_id": lib.next_id, "mu": lib.std.mu, "sd": lib.std.sd,
                         "b0": lib.b0, "n_activations": lib.n_activations})
        outs = [{"active": -1 if st.active is None else st.active, "buf": np.asarray(st.buf, np.int64),
                 "ep_start": st.ep_start, "ctx_chunk": -1 if st.ctx_chunk is None else st.ctx_chunk}
                for st in self.out]
        return {"X": self.XA, "Y": self.YA, "ready": self.ready, "libs": libs, "outs": outs, "fb": self.fb.state(),
                "fbd": self.fbd.state(),
                "counts": dict(self.counts), "last_merge": self._last_merge, "last_ctx": self._last_ctx}

    def load_state_dict(self, sd: dict) -> None:
        self.X, self.Y = [np.asarray(sd["X"], float)], [np.asarray(sd["Y"], float)]
        self.n_rows = len(self.X[0])
        self._Xa = None
        self.ready = bool(sd["ready"])
        self.fb = FeatureBank.from_state(sd["fb"])
        self.fbd = FeatureBank.from_state(sd["fbd"])
        for lib, ls in zip(self.libs, sd["libs"]):
            lib.versions = {}
            lib.next_id = int(ls["next_id"])
            lib.std = Standardizer(ls["mu"], ls["sd"])
            lib.b0 = None if ls["b0"] is None else float(ls["b0"])
            lib.n_activations = int(ls["n_activations"])
            for vd in ls["versions"]:
                v = Version(int(vd["vid"]), tuple(vd["P"]), NIG.from_state(vd["stats"]), int(vd["created"]),
                            int(vd["root"]), None if int(vd["parent"]) < 0 else int(vd["parent"]), vd["status"])
                v.n_act, v.n_struct = int(vd["n_act"]), float(vd["n_struct"])
                if vd["ctx"] is not None:
                    v.ctx_s1, v.ctx_s2, v.ctx_n = (np.asarray(vd["ctx"]["s1"], float), np.asarray(vd["ctx"]["s2"],
                                                                                               float),
                                                   float(vd["ctx"]["n"]))
                v.prov = [(np.asarray(r, np.int64), int(j), np.asarray(w, float)) for r, j, w in
                          zip(vd["prov_rows"], vd["prov_j"], vd["prov_w"])]
                lib.versions[v.vid] = v
        for st, os_ in zip(self.out, sd["outs"]):
            st.active = None if int(os_["active"]) < 0 else int(os_["active"])
            st.ctx_chunk = None if int(os_["ctx_chunk"]) < 0 else int(os_["ctx_chunk"])
            if st.active is not None:
                buf = [int(r) for r in np.asarray(os_["buf"])]
                self._reset_window(st.j)
                st.buf = buf
                self._replay_window(st.j)
                st.ep_start = int(os_["ep_start"])
        self.counts.update(sd.get("counts", {}))
        self._last_merge, self._last_ctx = int(sd["last_merge"]), int(sd["last_ctx"])
        if self.n_rows:
            self._ymean = self.YA.mean(0)


def _gauss_diag(C, mu, var):
    C = np.asarray(C, float)
    return -0.5 * (((C - mu[None]) ** 2) / var[None] + np.log(2 * np.pi * var[None])).sum(1)
