"""Task-agnostic routers over a shared module library (DIRECTIVE Part 5 §16, Component D; RES-F).

One learner class, `RoutedLearner(router=...)`, implementing the §16 router families on the same module type
(clr.routing.modules.NIGModule on a fixed RFF map of the mechanism input) so that differences are due to routing:

  global      no routing: one cumulative module on features of the whole public input (reference).
  fixed       fixed deterministic content-addressed routing: sign pattern of b fixed random projections of the public
              input -> one module per cell (X1 tiles / H2 product keys / H1 LSH style; RI Cor R1.3 applies).
  sparse      sparse learned x-only gate: softmax gate on features of the public input, top-1 at prediction; trained
              online toward the module that best explains each sample (per-sample hard EM, spawn on unexplained
              samples). No temporal context.
  bayes       contextual Bayesian responsibilities p(k | history) ∝ p(history | k) p(k | previous context): a sticky
              HMM over modules + a "new" state (prior predictive), fixed-lag smoothing for committing samples, spawn on
              confident novelty, Bayes merges; queries combine the evidence of the query's own history window and
              cue with the usage prior (independent queries) or with the filtered stream belief (current queries),
              prediction = posterior mixture.
  prederr     prediction-error-driven: active module = lowest recent (EWMA) error; switch / spawn on persistent error;
              queries use the module with the lowest error on the query's own history window.
  history     history-conditioned learned router: the bayes library, but the map from history evidence (per-module
              window log-likelihoods, cue, usage) to a module is a softmax classifier trained online on the learner's
              own committed assignments (self-supervised, no labels).
  comp        compositional multi-module selection: an independent bayes router per output channel; a prediction
              composes per-channel modules (a combination never seen jointly is served if its parts were seen).
  unc         uncertainty-aware: bayes + an explicit UNKNOWN output (route -1) when P(new | evidence) > p_unknown or
              the best module's posterior < p_min; the prediction then falls back to the mixture including "new".
  versioned   bayes + versioned modules: a module is sealed when the stream leaves it; later data routed to it goes
              into a copy-on-write child version, the parent stays immutable and selectable (no merges).
  protected   versioned + protected routing paths: at sealing, routing probes (the module's own recent windows) and
              their decisions are registered; any later change that would flip a protected decision is countered by
              a log-prior offset on the intruding module (frozen acceptance regions, RG Thm 4(d)); routing state is
              exposed for checksumming (Component E).
  oracle      DIAGNOSTIC UPPER BOUND ONLY: modules indexed by the evaluator's true regime, supplied out-of-band by the
              harness (`observe_oracle` / `predict_oracle`); never used end-to-end.

The learner never receives task labels, boundaries, seeds or mechanism ids. What it may know (declared per benchmark,
public): `layout` = which input columns are the mechanism input x, an observed cue (+ presence mask) and the history
pairs (x_h, y_h) embedded in the query, and `query_mode` = "independent" (each evaluation query is its own episode)
or "current" (queries ask about the current environment, E-B6).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..core import BaseLearner
from .modules import RFF, NIGModule, fresh_loglik, logsumexp, merge_gain, softmax

ROUTERS = ("global", "fixed", "sparse", "bayes", "prederr", "history", "comp", "unc", "versioned", "protected",
           "oracle")
UNKNOWN = -1


class Layout:
    def __init__(self, in_dim: int, out_dim: int, layout: Optional[dict]):
        lay = dict(layout or {})
        self.in_dim, self.k = int(in_dim), int(out_dim)
        self.x = tuple(lay.get("x", (0, in_dim)))
        self.cue = tuple(lay["cue"]) if lay.get("cue") else None
        self.mask = lay.get("mask")
        self.hist = dict(lay["hist"]) if lay.get("hist") else None          # {"start", "H"}
        self.query_mode = lay.get("query_mode", "independent")
        self.dx = self.x[1] - self.x[0]

    def split(self, X: np.ndarray):
        xm = X[:, self.x[0]:self.x[1]]
        cue = X[:, self.cue[0]:self.cue[1]] if self.cue else None
        present = None
        if cue is not None:
            present = (X[:, int(self.mask)] > 0.5) if self.mask is not None else np.ones(len(X), bool)
        hx = hy = None
        if self.hist:
            H, s = int(self.hist["H"]), int(self.hist["start"])
            blk = X[:, s:s + H * (self.dx + self.k)].reshape(len(X), H, self.dx + self.k)
            hx, hy = blk[:, :, :self.dx], blk[:, :, self.dx:]
        return xm, cue, present, hx, hy


class CueModel:
    """Diagonal Gaussian of the observed cue per module (only samples where the cue is present)."""

    def __init__(self, dc: int):
        self.n, self.s, self.ss = 0.0, np.zeros(dc), np.zeros(dc)

    def update(self, c):
        self.n += 1
        self.s += c
        self.ss += c * c

    def loglik(self, C: np.ndarray) -> np.ndarray:
        n0, v0 = 2.0, 1.0                                      # weak prior: mean 0, var 1, 2 pseudo-observations
        n = self.n + n0
        mu = self.s / n
        var = np.maximum((self.ss + n0 * v0) / n - mu * mu, 1e-4)
        return -0.5 * (((C - mu) ** 2) / var + np.log(2 * np.pi * var)).sum(1)

    @staticmethod
    def prior_loglik(C: np.ndarray) -> np.ndarray:
        return -0.5 * (C ** 2 + np.log(2 * np.pi)).sum(1)

    def state(self):
        return {"n": self.n, "s": self.s.copy(), "ss": self.ss.copy()}

    @staticmethod
    def from_state(sd):
        c = CueModel(len(sd["s"]))
        c.n, c.s, c.ss = float(sd["n"]), np.array(sd["s"]), np.array(sd["ss"])
        return c


class Engine:
    """Latent-cause module library for one group of output channels (all channels, or one channel for `comp`)."""

    def __init__(self, k: int, D: int, dc: int, mode: str, hp: dict):
        self.k, self.D, self.dc, self.mode, self.hp = k, D, dc, mode, hp
        self.mods: list = []
        self.uids: list = []                         # persistent module identities (survive index shifts)
        self.root: list = []                         # lineage root uid (versions of one mechanism share it)
        self.next_uid = 0
        self.seen = 0                                # stream samples observed by this engine
        self.commit_log: list = []                   # (stream index, uid) per committed sample (evaluator use)
        self.cues: list = []
        self.offset: list = []                       # protected router: log-prior offsets per module
        self.sealed: list = []
        self.alpha_prev = None                       # log belief (K+1) before the first pending sample
        self.win: list = []                          # pending samples: dicts phi, y, cue, present, ll (K+1)
        self.last_commit: Optional[int] = None
        self.n_commit = 0
        self.events = {"spawn": 0, "merge": 0, "fork": 0, "switch": 0, "protect_offsets": 0, "conflicts": 0}
        self.assign_log: list = []                   # module id per committed sample (stream order)
        self.archive: list = []
        self.probes: list = []                       # protected: (hx_phi, hy, cue, present, module)
        self.child_of: dict = {}                     # versioned: sealed parent -> live child version
        self._probe_dirty = False
        self.forked_from: Optional[int] = None
        # prederr
        self.ewma: list = []
        self.active = None
        self.unexpl: list = []
        # sparse gate / learned history router
        self.gate_W = None
        self.hist_a = np.array([1.0, 1.0])          # learned weights on (window evidence, log usage prior)
        self.hist_c: list = []                       # per-module bias
        self.hist_u: list = []                       # per-module cue weights

    # ------------------------------------------------------------------------------------------------- modules
    def K(self) -> int:
        return len(self.mods)

    def _new_module(self) -> int:
        hp = self.hp
        m = NIGModule(self.D, self.k, hp["alpha"], hp["a0"], hp["b0"], mid=len(self.mods),
                      refresh_every=8 if self.mode in ("sparse", "prederr") else 1)
        self.mods.append(m)
        self.uids.append(self.next_uid)
        self.root.append(self.next_uid)
        self.next_uid += 1
        self.cues.append(CueModel(self.dc) if self.dc else None)
        self.offset.append(0.0)
        self.sealed.append(False)
        self.ewma.append(None)
        self.hist_c.append(0.0)
        self.hist_u.append(np.zeros(self.dc))
        if self.gate_W is not None:
            self.gate_W = np.concatenate([self.gate_W, np.zeros((self.gate_W.shape[0], 1))], 1)
        self.events["spawn"] += 1
        self._probe_dirty = True
        if hasattr(self, "_born"):
            self._born.append((self.uids[-1], None))
        return len(self.mods) - 1

    def lls(self, phi, y, cue=None, present=None) -> np.ndarray:
        """(n, K+1) log-likelihoods under every module and under 'new' (last column)."""
        hp = self.hp
        cols = [m.loglik(phi, y) if m.n > 0 else fresh_loglik(phi, y, self.k, hp["alpha"], hp["a0"], hp["b0"])
                for m in self.mods]
        cols.append(fresh_loglik(phi, y, self.k, hp["alpha"], hp["a0"], hp["b0"]))
        L = np.stack(cols, 1)
        if cue is not None and self.dc:
            cl = np.stack([c.loglik(cue) for c in self.cues] + [CueModel.prior_loglik(cue)], 1)
            L = L + np.where(present[:, None], cl, 0.0)
        return L

    def logT(self, K: int) -> np.ndarray:
        """(K+1, K+1) log transition matrix over modules + 'new' (index K)."""
        h, pn = self.hp["hazard"], self.hp["p_new"]
        T = np.zeros((K + 1, K + 1))
        if K == 0:
            T[0, 0] = 1.0
        else:
            for j in range(K):
                T[j, j] = 1 - h
                if K > 1:
                    T[j, :K][np.arange(K) != j] = h * (1 - pn) / (K - 1)
                    T[j, K] = h * pn
                else:
                    T[j, K] = h
            T[K, K] = 1 - h
            T[K, :K] = h / K
        with np.errstate(divide="ignore"):
            return np.log(T)

    def _init_belief(self, K: int) -> np.ndarray:
        a = np.full(K + 1, -np.inf)
        a[K] = 0.0 if K == 0 else np.log(self.hp["p_new"])
        if K:
            a[:K] = np.log((1 - self.hp["p_new"]) / K)
        return a

    def filtered(self) -> np.ndarray:
        """Normalised log belief over (modules, new) after the last observed sample."""
        K = self.K()
        a = self.alpha_prev if self.alpha_prev is not None and len(self.alpha_prev) == K + 1 else self._init_belief(K)
        lt = self.logT(K)
        for w in self.win:
            a = w["ll"] + logsumexp(a[:, None] + lt, axis=0)
        return a - logsumexp(a)

    # --------------------------------------------------------------------------------------------- HMM training
    def observe_hmm(self, phi, y, cue, present) -> None:
        L, off = self.lls(phi, y, cue, present), 0
        for i in range(len(phi)):
            if L.shape[1] != self.K() + 1:                           # library changed inside the batch
                L = self.lls(phi[i:], y[i:], None if cue is None else cue[i:],
                             None if present is None else present[i:])
                off = i
            self.win.append({"phi": phi[i:i + 1], "y": y[i:i + 1], "cue": None if cue is None else cue[i],
                             "present": None if present is None else bool(present[i]), "ll": L[i - off].copy(),
                             "idx": self.seen})
            self.seen += 1
            if len(self.win) > self.hp["lag"]:
                self._commit_oldest()

    def flush(self) -> None:
        while self.win:
            self._commit_oldest()

    def _forward(self, K):
        lt = self.logT(K)
        a = self.alpha_prev if self.alpha_prev is not None and len(self.alpha_prev) == K + 1 else self._init_belief(K)
        alphas = []
        for w in self.win:
            a = w["ll"] + logsumexp(a[:, None] + lt, axis=0)
            alphas.append(a)
        return alphas, lt

    def _commit_oldest(self) -> None:
        K = self.K()
        alphas, lt = self._forward(K)
        b = np.zeros(K + 1)
        for u in range(len(self.win) - 1, 0, -1):
            b = logsumexp(lt + (self.win[u]["ll"] + b)[None, :], axis=1)
        post = alphas[0] + b
        post = post - logsumexp(post)
        p = np.exp(post)
        s = self.win[0]
        uids_before = list(self.uids)
        self._born = []                                              # (uid, parent uid or None) created now
        self._succ = {}                                              # retired uid -> successor uid
        target = int(np.argmax(p))
        if target == K:                                              # 'new' is the smoothed state of this sample
            ev = sum(max(0.0, w["ll"][K] - (w["ll"][:K].max() if K else -np.inf)) for w in self.win)
            if K == 0 or ev >= self.hp["tau_new"]:
                target = self._spawn_from(post)
            else:
                target = int(np.argmax(p[:K]))
        target = self._maybe_fork(target)
        self._commit(s, target)
        # advance: alpha_prev becomes the filtered belief at s, carried over to the (possibly changed) library by uid
        K2 = self.K()
        a_old = alphas[0]
        old_idx = {u: i for i, u in enumerate(uids_before)}
        new_idx = {u: j for j, u in enumerate(self.uids)}
        a = np.full(K2 + 1, -np.inf)
        a[K2] = a_old[K]
        for u, j in new_idx.items():
            if u in old_idx:
                a[j] = a_old[old_idx[u]]
        for u, par in self._born:
            if u not in new_idx:
                continue
            j = new_idx[u]
            if par is not None and par in old_idx:                   # forked child takes its parent's mass
                a[j] = np.logaddexp(a[j], a_old[old_idx[par]])
                if par in new_idx:
                    a[new_idx[par]] = a_old[old_idx[par]] + np.log(self.hp["p_new"])
            else:                                                    # spawned: takes the 'new' mass
                a[j] = np.logaddexp(a[j], a_old[K])
                a[K2] = a_old[K] + np.log(self.hp["p_new"])
        for u, succ in self._succ.items():                           # retired version: mass to its successor
            if u in old_idx and succ in new_idx:
                a[new_idx[succ]] = np.logaddexp(a[new_idx[succ]], a_old[old_idx[u]])
        self.alpha_prev = a - logsumexp(a)
        self.forked_from = None
        self.win.pop(0)
        if K2 != K or self._born or self._succ or self.hp.get("refresh_window", False):
            self._recompute_window()
        if self.hp["merge_every"] and self.mode in ("bayes", "unc", "history", "comp") \
                and self.n_commit % self.hp["merge_every"] == 0:
            self._merge_round()

    def _spawn_from(self, post) -> int:
        return self._new_module()

    def _maybe_fork(self, target: int) -> int:
        """versioned / protected: data routed to a sealed module goes into a child version."""
        if self.mode not in ("versioned", "protected"):
            return target
        if self.last_commit is not None and target != self.last_commit \
                and self.root[target] == self.root[self.last_commit] and not self.sealed[self.last_commit]:
            return self.last_commit                                   # same lineage: keep writing the live version
        if self.last_commit is not None and target != self.last_commit and not self.sealed[self.last_commit] \
                and self.mods[self.last_commit].n >= self.hp["n_seal"]:
            tu = self.uids[target]
            self._seal(self.last_commit)
            if tu not in self.uids:                                  # target was retired into its successor
                tu = self._succ.get(tu, tu)
            target = self.uids.index(tu)
        if self.sealed[target]:
            live = self.child_of.get(target)
            if live is not None and live < self.K() and not self.sealed[live]:
                return live                                           # this visit's child version already exists
            child = self._new_module()
            self.child_of[target] = child
            self.events["spawn"] -= 1
            self.events["fork"] += 1
            src = self.mods[target]
            m = src.copy(child)
            m.parent = self.uids[target]
            m.version = src.version + 1
            self.mods[child] = m
            self.root[child] = self.root[target]
            self._born[-1] = (self.uids[child], self.uids[target])
            if self.cues[target] is not None:
                self.cues[child] = CueModel.from_state(self.cues[target].state())
            self.forked_from = target
            return child
        return target

    def _seal(self, k: int) -> None:
        self.sealed[k] = True
        self.mods[k].frozen = True
        if self.mode == "protected":
            self._register_probes(k)
            self._probe_dirty = True
        par = self.mods[k].parent
        if par is not None:
            pi = next((i for i, u in enumerate(self.uids) if u == par), None)
            if pi is not None and pi != k:
                delta = self.mods[k].copy(-1)                         # evidence added during this visit
                pm = self.mods[pi]
                delta.A, delta.B, delta.yy, delta.n = (delta.A - pm.A, delta.B - pm.B, delta.yy - pm.yy,
                                                       delta.n - pm.n)
                if delta.n > 0 and merge_gain(pm, delta) > self.hp["tau_merge"]:
                    # same mechanism: the new version supersedes the parent, which is archived (immutable, recoverable)
                    self.archive.append({"retired_uid": int(par), "superseded_by": int(self.uids[k]),
                                         "at_commit": self.n_commit, "stats": pm.state()})
                    self.events["retire"] = self.events.get("retire", 0) + 1
                    if hasattr(self, "_succ"):
                        self._succ[int(par)] = int(self.uids[k])
                    self._delete(pi, into=k)
                else:
                    self.events["new_version"] = self.events.get("new_version", 0) + 1

    def _commit(self, s, target: int) -> None:
        if self.last_commit is not None and target != self.last_commit:
            self.events["switch"] += 1
        self.mods[target].update(s["phi"], s["y"])
        if s["cue"] is not None and s["present"] and self.cues[target] is not None:
            self.cues[target].update(s["cue"])
        self.last_commit = target
        self.n_commit += 1
        self.assign_log.append(target)
        self.commit_log.append((int(s.get("idx", -1)), int(self.uids[target])))
        self._recent.append((s, target))
        if len(self._recent) > 64:
            self._recent.pop(0)
        if self.mode == "history":
            self._train_history_router(s, target)
        if self.mode == "protected" and (self.n_commit % self.hp["probe_every"] == 0 or self._probe_dirty):
            self._enforce_probes()
            self._probe_dirty = False

    @property
    def _recent(self) -> list:
        if not hasattr(self, "_recent_"):
            self._recent_ = []
        return self._recent_

    def _recompute_window(self) -> None:
        if not self.win:
            return
        phi = np.concatenate([w["phi"] for w in self.win])
        y = np.concatenate([w["y"] for w in self.win])
        cue = None if self.win[0]["cue"] is None else np.stack([w["cue"] for w in self.win])
        present = None if self.win[0]["present"] is None else np.array([w["present"] for w in self.win])
        L = self.lls(phi, y, cue, present)
        for i, w in enumerate(self.win):
            w["ll"] = L[i]

    def _merge_round(self) -> None:
        K = self.K()
        if K < 2:
            return
        best = None
        for a in range(K):
            for b in range(a + 1, K):
                if self.mods[a].n == 0 or self.mods[b].n == 0:
                    continue
                g = merge_gain(self.mods[a], self.mods[b])
                if g > self.hp["tau_merge"] and (best is None or g > best[0]):
                    best = (g, a, b)
        if best is None:
            return
        _, a, b = best
        self.archive.append({"absorbed": b, "into": a, "at_commit": self.n_commit, "stats": self.mods[b].state()})
        self.mods[a].absorb(self.mods[b])
        if self.cues[a] is not None:
            cb = self.cues[b]
            self.cues[a].n += cb.n
            self.cues[a].s += cb.s
            self.cues[a].ss += cb.ss
        self._delete(b, into=a)
        self.events["merge"] += 1
        self._recompute_window()

    def _delete(self, b: int, into: int) -> None:
        for lst in (self.mods, self.uids, self.root, self.cues, self.offset, self.sealed, self.ewma, self.hist_c,
                    self.hist_u):
            lst.pop(b)
        for i, m in enumerate(self.mods):
            m.mid = i
        remap = lambda j: (into if j == b else j) - (1 if (into if j == b else j) > b else 0)  # noqa: E731
        self.assign_log = [remap(j) for j in self.assign_log]
        self._recent_ = [(s, remap(j)) for s, j in self._recent]
        if self.last_commit is not None:
            self.last_commit = remap(self.last_commit)
        if self.alpha_prev is not None:
            a = self.alpha_prev
            keep = [j for j in range(len(a)) if j != b]
            a2 = a[keep].copy()
            ai = into - (1 if into > b else 0)
            a2[ai] = np.logaddexp(a2[ai], a[b])
            self.alpha_prev = a2
        if self.gate_W is not None:
            self.gate_W = np.delete(self.gate_W, b, axis=1)
        if self.active is not None:
            self.active = remap(self.active)
        for pr in self.probes:
            pr["module"] = remap(pr["module"])
        self.child_of = {remap(a): remap(c) for a, c in self.child_of.items() if a != b}

    # ------------------------------------------------------------------------------------------ query posterior
    def window_ll(self, fmap, hx, hy) -> np.ndarray:
        """(n, K+1) summed log-likelihood of each query's history pairs."""
        n, H = hx.shape[0], hx.shape[1]
        phi = fmap(hx.reshape(n * H, -1))
        L = self.lls(phi, hy.reshape(n * H, -1))
        return L.reshape(n, H, -1).sum(1)

    def usage_logprior(self) -> np.ndarray:
        K = self.K()
        n = np.array([m.n for m in self.mods] + [0.0])
        p = (n + 1.0) / (n.sum() + K + 1.0)
        p[K] = self.hp["p_new_query"]
        p[:K] *= (1 - self.hp["p_new_query"]) / max(p[:K].sum(), 1e-300)
        return np.log(p)

    def query_logpost(self, fmap, xm, cue, present, hx, hy, query_mode: str) -> np.ndarray:
        K = self.K()
        n = len(xm)
        if query_mode == "current":
            prior = self.filtered()
            prior = logsumexp(prior[:, None] + self.logT(K), axis=0)
            lp = np.repeat(prior[None], n, 0)
        else:
            lp = np.repeat(self.usage_logprior()[None], n, 0)
        if hx is not None:
            lp = lp + self.window_ll(fmap, hx, hy)
        if cue is not None and self.dc:
            cl = np.stack([c.loglik(cue) for c in self.cues] + [CueModel.prior_loglik(cue)], 1)
            lp = lp + np.where(present[:, None], cl, 0.0)
        if self.mode == "protected":
            lp[:, :K] = lp[:, :K] + np.array(self.offset)[None]
        return lp - logsumexp(lp, axis=1)[:, None]

    def means(self, phi) -> np.ndarray:
        """(n, K, k) predictive means."""
        return np.stack([m.mean(phi) for m in self.mods], 1) if self.mods else np.zeros((len(phi), 0, self.k))

    # ---------------------------------------------------------------------------------------------- protected
    def _register_probes(self, k: int) -> None:
        rk = self.root[k]
        self.probes = [p for p in self.probes if self.root[p["module"]] != rk]   # newest probes per lineage
        own = [s for s, j in self._recent if j == k][-self.hp["probe_H"] * self.hp["n_probes"]:]
        H = self.hp["probe_H"]
        for i in range(0, len(own) - H + 1, H):
            chunk = own[i:i + H]
            self.probes.append({"phi": np.concatenate([c["phi"] for c in chunk]),
                                "y": np.concatenate([c["y"] for c in chunk]),
                                "cue": None if chunk[0]["cue"] is None else chunk[-1]["cue"][None],
                                "present": None if chunk[0]["present"] is None else np.array([chunk[-1]["present"]]),
                                "module": k})

    def _probe_scores(self, pr) -> np.ndarray:
        K = self.K()
        L = self.lls(pr["phi"], pr["y"]).sum(0)
        lp = self.usage_logprior() + L
        if pr["cue"] is not None and self.dc and pr["present"][0]:
            lp = lp + np.array([c.loglik(pr["cue"])[0] for c in self.cues] + [CueModel.prior_loglik(pr["cue"])[0]])
        lp[:K] = lp[:K] + np.array(self.offset)
        return lp

    def _enforce_probes(self) -> None:
        """Keep every protected routing decision: penalise intruding (unsealed) modules by a log-prior offset."""
        margin = self.hp["probe_margin"]
        for _ in range(3):
            changed = False
            for pr in self.probes:
                lp = self._probe_scores(pr)
                k = pr["module"]
                same = np.array([r == self.root[k] for r in self.root])
                lp_k = np.logaddexp.reduce(lp[:self.K()][same])          # mass of the protected lineage
                lp2 = lp[:self.K()].copy()
                lp2[same] = -np.inf
                j = int(np.argmax(lp2))
                if lp2[j] > lp_k - margin:
                    if self.sealed[j]:
                        self.events["conflicts"] += 1
                        continue
                    self.offset[j] -= (lp2[j] - lp_k + margin)
                    self.events["protect_offsets"] += 1
                    changed = True
            if not changed:
                break

    def probe_decisions(self) -> list:
        """Lineage root uid chosen for every protected probe (a decision is kept if the root is unchanged)."""
        return [int(self.root[int(np.argmax(self._probe_scores(pr)[:self.K()]))]) for pr in self.probes]

    # ----------------------------------------------------------------------------------------- history router
    def _hist_features(self, s_list) -> tuple:
        """Evidence of the window preceding (and including) a committed sample: per-module loglik sum, cue."""
        phi = np.concatenate([s["phi"] for s in s_list])
        y = np.concatenate([s["y"] for s in s_list])
        L = self.lls(phi, y).sum(0)[:self.K()]
        cue = s_list[-1]["cue"] if (s_list[-1]["cue"] is not None and s_list[-1]["present"]) else None
        return L, cue

    def hist_scores(self, Lwin: np.ndarray, cue: Optional[np.ndarray]) -> np.ndarray:
        K = self.K()
        ev = Lwin - Lwin.max()
        up = self.usage_logprior()[:K]
        sc = self.hist_a[0] * ev + self.hist_a[1] * up + np.array(self.hist_c)
        if cue is not None and self.dc:
            sc = sc + np.array([u @ cue for u in self.hist_u])
        return sc

    def _train_history_router(self, s, target: int) -> None:
        recent = [r for r, _ in self._recent[-self.hp["hist_W"] - 1:-1]]
        K = self.K()
        if len(recent) < 2 or K < 2:
            return
        if all(len(r["ll"]) == K + 1 for r in recent):
            L = np.sum([r["ll"][:K] for r in recent], 0)
            cue = s["cue"] if (s["cue"] is not None and s["present"]) else None
        else:
            L, cue = self._hist_features(recent + [s])
            L = L - self.lls(s["phi"], s["y"])[0][:K]
        sc = self.hist_scores(L, cue)
        p = softmax(sc)
        g = p.copy()
        g[target] -= 1.0                                          # d CE / d score
        lr = self.hp["hist_lr"]
        ev = L - L.max()
        up = self.usage_logprior()[:self.K()]
        self.hist_a -= lr * np.array([g @ ev, g @ up]) / 10.0
        for j in range(self.K()):
            self.hist_c[j] -= lr * g[j]
            if cue is not None and self.dc:
                self.hist_u[j] = self.hist_u[j] - lr * g[j] * cue

    # ------------------------------------------------------------------------------------------- state
    def state(self) -> dict:
        def sd_sample(w):
            return {"phi": w["phi"], "y": w["y"], "cue": w["cue"], "present": w["present"],
                    "ll": w.get("ll", np.zeros(0)), "idx": int(w.get("idx", -1))}
        return {"k": self.k, "D": self.D, "dc": self.dc, "mode": self.mode,
                "mods": [m.state() for m in self.mods], "uids": [int(u) for u in self.uids],
                "root": [int(u) for u in self.root],
                "next_uid": int(self.next_uid), "seen": int(self.seen),
                "commit_log": np.array(self.commit_log, int).reshape(-1, 2),
                "cues": [None if c is None else c.state() for c in self.cues],
                "offset": [float(o) for o in self.offset], "sealed": [bool(b) for b in self.sealed],
                "alpha_prev": None if self.alpha_prev is None else self.alpha_prev.copy(),
                "n_commit": int(self.n_commit), "events_json": __import__("json").dumps(self.events),
                "assign_log": np.array(self.assign_log, int),
                "hist_a": self.hist_a.copy(), "hist_c": [float(c) for c in self.hist_c],
                "hist_u": [u.copy() for u in self.hist_u],
                "gate_W": None if self.gate_W is None else self.gate_W.copy(),
                "active": -1 if self.active is None else int(self.active),
                "last_commit": -1 if self.last_commit is None else int(self.last_commit),
                "ewma": [(-1.0 if e is None else float(e)) for e in self.ewma],
                "child_of": {str(k): int(v) for k, v in self.child_of.items()},
                "win": [sd_sample(w) for w in self.win],
                "recent": [sd_sample(r) for r, _ in self._recent], "recent_m": [int(j) for _, j in self._recent],
                "probes": [{"phi": p["phi"], "y": p["y"], "cue": p["cue"], "present": p["present"],
                            "module": int(p["module"])} for p in self.probes],
                "unexpl": [[np.asarray(a) for a in u] for u in self.unexpl]}

    @staticmethod
    def from_state(sd: dict, hp: dict) -> "Engine":
        import json
        e = Engine(int(sd["k"]), int(sd["D"]), int(sd["dc"]), sd["mode"], hp)
        e.mods = [NIGModule.from_state(m) for m in sd["mods"]]
        e.uids = [int(u) for u in sd["uids"]]
        e.root = [int(u) for u in sd["root"]]
        e.next_uid, e.seen = int(sd["next_uid"]), int(sd["seen"])
        e.commit_log = [tuple(int(v) for v in r) for r in np.asarray(sd["commit_log"]).reshape(-1, 2).tolist()]
        e.cues = [None if c is None else CueModel.from_state(c) for c in sd["cues"]]
        e.offset = [float(o) for o in sd["offset"]]
        e.sealed = [bool(b) for b in sd["sealed"]]
        e.alpha_prev = None if sd["alpha_prev"] is None else np.array(sd["alpha_prev"])
        e.n_commit = int(sd["n_commit"])
        e.events = json.loads(sd["events_json"])
        e.assign_log = [int(j) for j in np.asarray(sd["assign_log"]).tolist()]
        e.hist_a = np.array(sd["hist_a"])
        e.hist_c = [float(c) for c in sd["hist_c"]]
        e.hist_u = [np.array(u) for u in sd["hist_u"]]
        e.gate_W = None if sd["gate_W"] is None else np.array(sd["gate_W"])
        e.active = None if int(sd["active"]) < 0 else int(sd["active"])
        e.last_commit = None if int(sd["last_commit"]) < 0 else int(sd["last_commit"])
        e.ewma = [None if float(v) < 0 else float(v) for v in sd["ewma"]]
        e.child_of = {int(k): int(v) for k, v in sd["child_of"].items()}

        def ld(w):
            return {"phi": np.array(w["phi"]), "y": np.array(w["y"]),
                    "cue": None if w["cue"] is None else np.array(w["cue"]),
                    "present": None if w["present"] is None else bool(w["present"]), "ll": np.array(w["ll"]),
                    "idx": int(w.get("idx", -1))}
        e.win = [ld(w) for w in sd["win"]]
        e._recent_ = [(ld(r), int(j)) for r, j in zip(sd["recent"], sd["recent_m"])]
        e.probes = [{"phi": np.array(p["phi"]), "y": np.array(p["y"]),
                     "cue": None if p["cue"] is None else np.array(p["cue"]),
                     "present": None if p["present"] is None else np.array(p["present"]),
                     "module": int(p["module"])} for p in sd["probes"]]
        e.unexpl = [tuple(np.array(a) for a in u) for u in sd["unexpl"]]
        return e


class RoutedLearner(BaseLearner):
    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", router: str = "bayes",
                 layout: Optional[dict] = None, F: int = 256, ell: float = 1.0, alpha: float = 1e-2,
                 a0: float = 2.0, b0: float = 0.01, hazard: float = 0.02, p_new: float = 0.05,
                 p_new_query: float = 0.02, lag: int = 8, tau_new: float = 8.0, tau_merge: float = 0.0,
                 merge_every: int = 400, n_seal: int = 32, n_probes: int = 4, probe_H: int = 4,
                 probe_margin: float = 1.0, hist_W: int = 4, hist_lr: float = 0.05, p_unknown: float = 0.5,
                 p_min: float = 0.0, fixed_bits: int = 2, gate_F: int = 128, gate_lr: float = 0.2,
                 err_decay: float = 0.7, err_theta: float = 16.0, n_spawn: int = 8, predict: str = "mixture",
                 probe_every: int = 16,
                 seed: int = 0, name: Optional[str] = None):
        super().__init__()
        if router not in ROUTERS:
            raise ValueError(router)
        if kind != "regression":
            raise ValueError("RoutedLearner supports regression (E-B5 / E-B6)")
        self.router = router
        self.lay = Layout(in_dim, out_dim, layout)
        self.k = int(out_dim)
        self.name = name or f"routed[{router}]"
        self.hp = dict(alpha=alpha, a0=a0, b0=b0, hazard=hazard, p_new=p_new, p_new_query=p_new_query, lag=int(lag),
                       tau_new=tau_new, tau_merge=tau_merge, merge_every=int(merge_every), n_seal=n_seal,
                       n_probes=n_probes, probe_H=probe_H, probe_margin=probe_margin, hist_W=hist_W,
                       hist_lr=hist_lr, p_unknown=p_unknown, p_min=p_min, err_decay=err_decay, err_theta=err_theta,
                       n_spawn=n_spawn, probe_every=probe_every)
        self.cfg = dict(router=router, layout=layout, F=F, ell=ell, fixed_bits=fixed_bits, gate_F=gate_F,
                        gate_lr=gate_lr, predict=predict, seed=seed, **self.hp)
        self.fmap = RFF(self.lay.dx, F, ell, seed=seed)
        self.D = self.fmap.dim
        dc = (self.lay.cue[1] - self.lay.cue[0]) if self.lay.cue else 0
        self.dc = dc
        r = np.random.default_rng(seed + 1)
        if router == "global":
            self.gmap = RFF(in_dim, F, ell * math.sqrt(max(in_dim / max(self.lay.dx, 1), 1.0)), seed=seed + 2)
            self.gmod = NIGModule(self.gmap.dim, self.k, alpha, a0, b0)
        elif router == "fixed":
            self.proj = r.standard_normal((in_dim, int(fixed_bits)))
            self.cells = {}
        elif router == "oracle":
            self.omods = {}
        if router == "comp":
            self.engines = [Engine(1, self.D, dc, "comp", self.hp) for _ in range(self.k)]
        elif router not in ("global", "fixed", "oracle"):
            self.engines = [Engine(self.k, self.D, dc, router, self.hp)]
        else:
            self.engines = []
        if router == "sparse":
            self.gmap = RFF(in_dim, gate_F, 1.0 * math.sqrt(max(in_dim / max(self.lay.dx, 1), 1.0)), seed=seed + 3)
            self.engines[0].gate_W = np.zeros((self.gmap.dim, 0))
        self.unknown_log: list = []        # stream-level P(new) after each event (unc), evaluator diagnostics

    # ---------------------------------------------------------------------------------------------- training
    def observe(self, x, y, task_id=None) -> None:
        X = np.asarray(x, np.float64)
        Y = np.asarray(y, np.float64).reshape(len(X), self.k)
        xm, cue, present, _, _ = self.lay.split(X)
        rt = self.router
        if rt == "global":
            self.gmod.update(self.gmap(X), Y)
        elif rt == "fixed":
            cell = self._cells(X)
            phi = self.fmap(xm)
            for c in np.unique(cell):
                if c not in self.cells:
                    self.cells[c] = NIGModule(self.D, self.k, self.hp["alpha"], self.hp["a0"], self.hp["b0"], int(c))
                self.cells[c].update(phi[cell == c], Y[cell == c])
        elif rt == "oracle":
            raise RuntimeError("oracle router: use observe_oracle (diagnostic harness only)")
        elif rt == "sparse":
            self._observe_sparse(X, xm, Y)
        elif rt == "prederr":
            self._observe_prederr(xm, Y)
        elif rt == "comp":
            phi = self.fmap(xm)
            for j, e in enumerate(self.engines):
                e.observe_hmm(phi, Y[:, j:j + 1], cue, present)
        else:
            self.engines[0].observe_hmm(self.fmap(xm), Y, cue, present)
        if rt == "unc":
            self.unknown_log.append(float(np.exp(self.engines[0].filtered()[-1])))
        self.n_observed += len(X)

    def _cells(self, X) -> np.ndarray:
        bits = (X @ self.proj > 0).astype(int)
        return (bits * (2 ** np.arange(bits.shape[1]))).sum(1)

    def _observe_sparse(self, X, xm, Y) -> None:
        e = self.engines[0]
        phi = self.fmap(xm)
        G = self.gmap(X)
        for i in range(len(X)):
            idx = e.seen
            e.seen += 1
            K = e.K()
            L = e.lls(phi[i:i + 1], Y[i:i + 1])[0]
            lg = np.log(softmax(G[i] @ e.gate_W) + 1e-12) if K else np.zeros(0)
            sc = np.concatenate([lg + L[:K], [np.log(self.hp["p_new"]) + L[K]]])
            t = int(np.argmax(sc))
            if t == K:
                e.unexpl.append((phi[i:i + 1], Y[i:i + 1], G[i], np.array([idx])))
                e.unexpl = e.unexpl[-32:]
                if len(e.unexpl) >= self.hp["n_spawn"] or K == 0:
                    j = e._new_module()
                    for p_, y_, g_, ix in e.unexpl:
                        e.mods[j].update(p_, y_)
                        self._gate_step(e, g_, j)
                        e.commit_log.append((int(ix[0]), e.uids[j]))
                    e.assign_log.extend([j] * len(e.unexpl))
                    e.unexpl = []
                continue
            e.mods[t].update(phi[i:i + 1], Y[i:i + 1])
            e.assign_log.append(t)
            e.commit_log.append((idx, e.uids[t]))
            self._gate_step(e, G[i], t)

    def _gate_step(self, e, g, t) -> None:
        p = softmax(g @ e.gate_W)
        p[t] -= 1.0
        e.gate_W -= self.cfg["gate_lr"] * np.outer(g, p)

    def _observe_prederr(self, xm, Y) -> None:
        e = self.engines[0]
        hp = self.hp
        phi = self.fmap(xm)
        for i in range(len(xm)):
            idx = e.seen
            e.seen += 1
            K = e.K()
            if K == 0:
                e.active = e._new_module()
            errs = np.array([m.sq_err(phi[i:i + 1], Y[i:i + 1])[0] if m.n > 0 else np.inf for m in e.mods])
            for j in range(e.K()):
                e.ewma[j] = errs[j] if e.ewma[j] is None or not np.isfinite(e.ewma[j]) else \
                    hp["err_decay"] * e.ewma[j] + (1 - hp["err_decay"]) * errs[j]
            a = e.active
            nv = float(np.mean(e.mods[a].noise_var())) * self.k if e.mods[a].n > 8 else np.inf
            if e.mods[a].n > 8 and errs[a] > hp["err_theta"] * nv:
                e.unexpl.append((phi[i:i + 1], Y[i:i + 1], np.array([idx])))
            else:
                e.unexpl = []
            ew = np.array([v if v is not None else np.inf for v in e.ewma])
            b = int(np.argmin(ew))
            if b != a and ew[b] < 0.5 * ew[a]:
                e.active = b
                e.events["switch"] += 1
                e.unexpl = []
            elif len(e.unexpl) >= hp["n_spawn"]:
                good = [j for j in range(e.K()) if e.mods[j].n > 8
                        and ew[j] <= hp["err_theta"] * float(np.mean(e.mods[j].noise_var())) * self.k]
                if not good:
                    j = e._new_module()
                    for p_, y_, ix in e.unexpl:
                        e.mods[j].update(p_, y_)
                        e.commit_log.append((int(ix[0]), e.uids[j]))
                    e.assign_log.extend([j] * len(e.unexpl))
                    e.ewma[j] = None
                    e.active = j
                    e.unexpl = []
                    continue
            if not e.unexpl:
                e.mods[e.active].update(phi[i:i + 1], Y[i:i + 1])
                e.assign_log.append(e.active)
                e.commit_log.append((idx, e.uids[e.active]))

    # ------------------------------------------------------------------------------------------------ oracle
    def observe_oracle(self, x, y, regime: np.ndarray) -> None:
        X = np.asarray(x, np.float64)
        Y = np.asarray(y, np.float64).reshape(len(X), self.k)
        xm = self.lay.split(X)[0]
        phi = self.fmap(xm)
        for r in np.unique(regime):
            if r not in self.omods:
                self.omods[r] = NIGModule(self.D, self.k, self.hp["alpha"], self.hp["a0"], self.hp["b0"], int(r))
            self.omods[r].update(phi[regime == r], Y[regime == r])

    def predict_oracle(self, x, regime: np.ndarray) -> np.ndarray:
        X = np.asarray(x, np.float64)
        phi = self.fmap(self.lay.split(X)[0])
        out = np.zeros((len(X), self.k))
        for r in np.unique(regime):
            if r in self.omods:
                out[regime == r] = self.omods[r].mean(phi[regime == r])
        return out

    # ----------------------------------------------------------------------------------------------- predict
    def _engine_post(self, e: Engine, X) -> np.ndarray:
        xm, cue, present, hx, hy = self.lay.split(X)
        return e.query_logpost(self.fmap, xm, cue, present, hx, hy, self.lay.query_mode)

    def predict(self, x, task_id=None) -> np.ndarray:
        X = np.asarray(x, np.float64)
        rt = self.router
        if rt == "global":
            return self.gmod.mean(self.gmap(X))
        xm, cue, present, hx, hy = self.lay.split(X)
        phi = self.fmap(xm)
        if rt == "fixed":
            out = np.zeros((len(X), self.k))
            cell = self._cells(X)
            for c in np.unique(cell):
                if c in self.cells:
                    out[cell == c] = self.cells[c].mean(phi[cell == c])
            return out
        if rt == "oracle":
            raise RuntimeError("oracle router: use predict_oracle (diagnostic harness only)")
        if rt == "comp":
            return np.concatenate([self._predict_engine(e, X, phi) for e in self.engines], 1)
        return self._predict_engine(self.engines[0], X, phi)

    def _predict_engine(self, e: Engine, X, phi) -> np.ndarray:
        K = e.K()
        if K == 0:
            return np.zeros((len(X), e.k))
        M = e.means(phi)                                              # n, K, k
        if self.router in ("sparse", "prederr", "history"):
            r = self._route_engine(e, X)
            return M[np.arange(len(X)), r]
        lp = self._engine_post(e, X)
        P = np.exp(lp)
        if self.cfg["predict"] == "map":
            r = np.argmax(P[:, :K], 1)
            return M[np.arange(len(X)), r]
        return (P[:, :K, None] * M).sum(1)                           # 'new' contributes its prior mean 0

    def _route_engine(self, e: Engine, X) -> np.ndarray:
        K = e.K()
        if K == 0:
            return np.zeros(len(X), int)
        rt = self.router
        xm, cue, present, hx, hy = self.lay.split(X)
        if rt == "sparse":
            return np.argmax(self.gmap(X) @ e.gate_W, 1)
        if rt == "prederr":
            if hx is not None:
                n, H = hx.shape[:2]
                ph = self.fmap(hx.reshape(n * H, -1))
                err = np.stack([m.sq_err(ph, hy.reshape(n * H, -1)).reshape(n, H).sum(1) for m in e.mods], 1)
                return np.argmin(err, 1)
            return np.full(len(X), e.active if e.active is not None else 0)
        if rt == "history":
            n = len(X)
            if hx is not None:
                Lw = e.window_ll(self.fmap, hx, hy)[:, :K]
            else:
                recent = [r for r, _ in e._recent[-self.hp["hist_W"]:]] + \
                         [{"phi": w["phi"], "y": w["y"], "cue": w["cue"], "present": w["present"]} for w in e.win]
                recent = recent[-self.hp["hist_W"]:]
                Lw = np.repeat(e._hist_features(recent)[0][None], n, 0) if recent else np.zeros((n, K))
            out = np.zeros(n, int)
            for i in range(n):
                c = cue[i] if (cue is not None and present[i]) else None
                out[i] = int(np.argmax(e.hist_scores(Lw[i], c)))
            return out
        lp = self._engine_post(e, X)
        P = np.exp(lp)
        r = np.argmax(P[:, :K], 1)
        if rt == "unc":
            unk = (P[:, K] > self.hp["p_unknown"]) | (P[:, :K].max(1) < self.hp["p_min"])
            r = np.where(unk, UNKNOWN, r)
        return r

    def route(self, x) -> np.ndarray:
        X = np.asarray(x, np.float64)
        rt = self.router
        if rt == "global":
            return np.zeros(len(X), int)
        if rt == "fixed":
            return self._cells(X)
        if rt == "comp":
            R = np.stack([self._route_engine(e, X) for e in self.engines], 1)
            return R
        return self._route_engine(self.engines[0], X)

    def query(self, x) -> tuple:
        """(prediction, route uid, P(new)) from ONE posterior evaluation (evaluator harness convenience)."""
        X = np.asarray(x, np.float64)
        rt = self.router
        if rt in ("global", "fixed", "oracle", "comp", "sparse", "prederr", "history"):
            return self.predict(X), self.route_uid(X), self.p_new(X)
        e = self.engines[0]
        K = e.K()
        if K == 0:
            return np.zeros((len(X), self.k)), np.zeros(len(X), int), np.ones(len(X))
        xm = self.lay.split(X)[0]
        M = e.means(self.fmap(xm))
        P = np.exp(self._engine_post(e, X))
        if self.cfg["predict"] == "map":
            pred = M[np.arange(len(X)), np.argmax(P[:, :K], 1)]
        else:
            pred = (P[:, :K, None] * M).sum(1)
        r = np.argmax(P[:, :K], 1)
        if rt == "unc":
            unk = (P[:, K] > self.hp["p_unknown"]) | (P[:, :K].max(1) < self.hp["p_min"])
            r = np.where(unk, UNKNOWN, r)
        u = np.array(e.uids + [-1])
        return pred, np.where(r >= 0, u[np.maximum(r, 0)], -1), P[:, K]

    def route_uid(self, x) -> np.ndarray:
        """Routes as persistent module uids (UNKNOWN stays -1); (n,) or (n, channels) for comp. Evaluator use."""
        r = np.asarray(self.route(x))
        if not self.engines or self.router in ("global", "fixed"):
            return r
        if r.ndim == 2:
            return np.stack([np.where(r[:, j] >= 0, np.array(e.uids + [-1])[np.maximum(r[:, j], 0)], -1)
                             for j, e in enumerate(self.engines)], 1)
        u = np.array(self.engines[0].uids + [-1])
        return np.where(r >= 0, u[np.maximum(r, 0)], -1)

    def p_new(self, x) -> np.ndarray:
        """Posterior mass on the 'new / unknown' hypothesis per query (bayes family)."""
        X = np.asarray(x, np.float64)
        if not self.engines or self.router in ("sparse", "prederr"):
            return np.zeros(len(X))
        e = self.engines[0]
        return np.exp(self._engine_post(e, X)[:, e.K()])

    # ------------------------------------------------------------------------------------------- bookkeeping
    def n_modules(self) -> int:
        if self.router == "global":
            return 1
        if self.router == "fixed":
            return len(self.cells)
        if self.router == "oracle":
            return len(self.omods)
        return int(sum(e.K() for e in self.engines))

    def diagnostics(self, x=None) -> dict:
        d = {"router": self.router, "n_modules": self.n_modules()}
        if self.engines:
            d["events"] = [dict(e.events) for e in self.engines]
            d["module_sizes"] = [[float(m.n) for m in e.mods] for e in self.engines]
        return d

    def state_dict(self) -> dict:
        sd = {"cfg_json": __import__("json").dumps(self.cfg, sort_keys=True, default=str),
              "fmap": self.fmap.state(), "engines": [e.state() for e in self.engines],
              "unknown_log": np.array(self.unknown_log)}
        if self.router == "global":
            sd["gmod"] = self.gmod.state()
            sd["gmap"] = self.gmap.state()
        if self.router == "fixed":
            sd["proj"] = self.proj.copy()
            sd["cells"] = {str(c): m.state() for c, m in self.cells.items()}
        if self.router == "sparse":
            sd["gmap"] = self.gmap.state()
        return sd

    def load_state_dict(self, sd: dict) -> None:
        import json
        cfg = json.loads(sd["cfg_json"])
        if cfg != json.loads(json.dumps(self.cfg, sort_keys=True, default=str)):
            raise ValueError("refusing to load: router configuration differs")
        self.fmap = RFF.from_state(sd["fmap"])
        self.engines = [Engine.from_state(e, self.hp) for e in sd["engines"]]
        if self.router == "global":
            self.gmod = NIGModule.from_state(sd["gmod"])
            self.gmap = RFF.from_state(sd["gmap"])
        if self.router == "fixed":
            self.proj = np.array(sd["proj"])
            self.cells = {int(c): NIGModule.from_state(m) for c, m in sd["cells"].items()}
        if self.router == "sparse":
            self.gmap = RFF.from_state(sd["gmap"])

    def resources(self) -> dict:
        nb = 0
        for e in self.engines:
            nb += sum(m.A.nbytes + m.B.nbytes for m in e.mods)
        if self.router == "global":
            nb = self.gmod.A.nbytes + self.gmod.B.nbytes
        if self.router == "fixed":
            nb = sum(m.A.nbytes + m.B.nbytes for m in self.cells.values())
        return {"n_params_total": int(nb // 8), "n_params_active": int(self.D * self.k),
                "persistent_bytes": int(nb), "stored_samples": 0, "train_flops": 0.0,
                "notes": f"{self.n_modules()} modules"}


def routing_closure(learner: "RoutedLearner"):
    """Component E view of a protected routing path: a ClosureManifest over the sealed (immutable) module versions,
    the routing offsets, the protected probes and the router configuration. Any change to a sealed version, an
    offset, a probe or a threshold makes `manifest.verify(routing_closure(learner))` refuse."""
    from ..protect.closure import ClosureManifest
    values, cfg = {}, {"router": learner.cfg}
    for j, e in enumerate(learner.engines):
        for i, m in enumerate(e.mods):
            if e.sealed[i]:
                for k in ("A", "B", "yy"):
                    values[f"e{j}.uid{e.uids[i]}.{k}"] = getattr(m, k)
        values[f"e{j}.offset"] = np.array(e.offset)
        values[f"e{j}.sealed_uids"] = np.array([u for u, sd in zip(e.uids, e.sealed) if sd], int)
        for q, pr in enumerate(e.probes):
            values[f"e{j}.probe{q}.phi"] = pr["phi"]
            values[f"e{j}.probe{q}.y"] = pr["y"]
            cfg[f"e{j}.probe{q}.root"] = int(e.root[pr["module"]])
    values["fmap.Om"] = learner.fmap.Om
    values["fmap.b"] = learner.fmap.b
    return ClosureManifest.build(values, cfg, include_env=False)
