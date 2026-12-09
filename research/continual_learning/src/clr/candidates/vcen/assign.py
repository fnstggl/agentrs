"""VCEN V1 per-slot assignment operator and generative routing on RES-F's label-free Bayesian router.

``SlotEngine`` subclasses ``clr.routing.routers.Engine`` (RES-F, mode "bayes") and keeps its machinery unchanged:
sticky HMM over {versions, new} (``logT``), forward filter (``filtered`` / ``_forward``), fixed-lag smoothed commit
with the belief carried across library changes by uid (``_commit_oldest``), usage prior (``usage_logprior``) and the
stream/independent query prior (``query_logpost``). VCEN-specific pieces replace the module layer and the spawn rule
(SYN-VCEN DESIGN §1.3 as amended by §9 A1-A3 and Round 4):

* steps are EVENTS (one public batch), so the design's units apply literally: hazard h = 1/64 per event,
  beta = p_new = 0.5, fixed lag L_f = 2 events, persistence m_p = 2 events, tau = 10 nats (ADV-MATH O1.4: units);
* modules are VCEN ``Version`` objects (RES-G LinearEvidence over registry features, per-family type-II-ML priors);
* hypothesis log-likelihoods: robust Student-t (nu <= 4) + NIW cue predictive of the version's CUE GROUP;
* "new" = BOCPD run-length mixture (A1): log-mean-exp over fresh candidate versions started at each of the last
  ``R_new`` event boundaries (r = 0 is the prior predictive), each accumulating from its start, with an empirical-Bayes
  noise prior centred on the median noise posterior of the slot's versions; computed prequentially at arrival;
* drift alternative removed (A2); reliability alternative not built (A3: ablation only; see README);
* decision order (DESIGN §1.3 step 3): (2) rank growth -> cur; (3) recurrence -> existing v; (4) spawn only if new
  dominates with summed log-BF >= tau over m_p consecutive window events AND routable(new); (5) otherwise cur,
  "capacity" flag recorded (V3 admission not built);
* routability = a HEURISTIC design rule [HYP] (ADV-MATH O1), implemented with the Round-4 corrections: cross-fitted
  held-out cue-separation estimate with a one-sided 95% margin (never the plug-in on the triggering window),
  prior-corrected misrouting bound sqrt(pi_other / pi_new) exp(-D_B) with the query mode's actual prior, explicit units
  (events) and the stream rule (R-b) only in stream mode; every decision is logged; a blocked spawn keeps the window's
  raw rows (bounded, version-tagged) and is counted as a potential irreversible-pooling event (TX 2.8);
* cue groups (ADV-MATH O2: "cue-law equality test before cue evidence is used"): a version admitted only through
  (R-b) joins the cue group of its nearest version, so their cue likelihoods coincide and cue evidence cannot route
  between versions whose cue laws were never shown to differ.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from ...routing.modules import logsumexp
from ...routing.routers import Engine
from .substrate import LAM_INIT, PRIOR_GRID, SolverFailure, factor, lam_vector, quad, solve
from .version import CueNIW, Version, robust_t_loglik

Z95 = 1.6448536269514722


def _gauss_logpdf(C: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = len(mu)
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(cov + 1e-9 * np.eye(d) * max(1.0, float(np.trace(cov)) / max(d, 1)))
    V = np.linalg.solve(L, (C - mu).T)
    return -0.5 * (V * V).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * math.log(2 * math.pi)


class SlotEngine(Engine):
    """One slot's version library + assignment + routing (see module docstring)."""

    def __init__(self, slot: int, k: int, D: int, dc: int, slices: list, cfg: dict,
                 featurize: Callable[[np.ndarray], np.ndarray]):
        hp = dict(alpha=1.0, a0=cfg["a0"], b0=cfg["b0"], hazard=cfg["hazard"], p_new=cfg["beta"],
                  p_new_query=1e-6, lag=int(cfg["L_f"]), tau_new=cfg["tau"], tau_merge=0.0, merge_every=0,
                  n_seal=0, n_probes=0, probe_H=1, probe_margin=0.0, hist_W=4, hist_lr=0.0, p_unknown=1.0,
                  p_min=0.0, err_decay=0.0, err_theta=0.0, n_spawn=0, probe_every=1 << 30, refresh_window=False)
        super().__init__(int(k), int(D), 0, "bayes", hp)   # dc = 0: RES-F's diagonal CueModel is off; VCEN NIW below
        self.slot, self.vdc, self.slices, self.cfg = int(slot), int(dc), list(slices), dict(cfg)
        self.featurize = featurize
        self.recent: list = []                 # last R_new - 1 committed-or-pending events: {"x","y","cue"}
        self.next_group = 0
        self.assign_ev: list = []              # (event idx, version uid) per committed event
        self.blocked: list = []                # bounded buffer of blocked-spawn events (raw rows, owner uid)
        self.decisions = {"rank_growth": 0, "recurrence": 0, "spawn": 0, "blocked_unroutable": 0,
                          "not_persistent": 0, "capacity_flag": 0, "stay": 0, "potential_tx28": 0}
        self.route_log: list = []              # one record per routability decision (bounded)
        self.seal_log: list = []
        self._spawn_group: Optional[int] = None
        self._just_spawned = False
        self._prov = None

    # ============================================================================================ versions (modules)
    def _lam_for_new(self) -> list:
        cur = self.last_commit
        if cur is not None and cur < self.K():
            return list(self.mods[cur].lam_f)
        return [LAM_INIT] * len(self.slices)

    def _new_module(self) -> int:
        idx = super()._new_module()                          # RES-F bookkeeping (uids, roots, events, _born)
        g = self._spawn_group if self._spawn_group is not None else self.next_group
        if g >= self.next_group:
            self.next_group = g + 1
        c = self.cfg
        v = Version(self.uids[idx], self.D, self.k, self.vdc, self.slices, self._lam_for_new(), c["a0"], c["b0"],
                    c["accumulation"], c["canonical"], self.seen, g, name=f"s{self.slot}v{self.uids[idx]}")
        v.mid = idx
        self.mods[idx] = v
        self._spawn_group = None
        return idx

    def _groups(self) -> dict:
        out: dict = {}
        for v in self.mods:
            out.setdefault(v.cue_group, []).append(v.cue)
        return {g: CueNIW.pooled(ms) for g, ms in out.items()}

    # ================================================================================================ likelihoods
    def lls(self, phi, y, cue=None, present=None) -> np.ndarray:
        """(n, K+1): robust-t + cue-group predictive per version; last column = fresh prior predictive (+ cue prior
        predictive). The window's 'new' value is the BOCPD mixture stored at arrival (see observe_event)."""
        Z = np.asarray(phi, np.float64)
        Y = np.asarray(y, np.float64).reshape(len(Z), self.k)
        cols = [v.loglik(Z, Y) for v in self.mods]
        if self.vdc and cue is not None:
            gl = {g: m.logpdf(cue) for g, m in self._groups().items()}
            cols = [c + gl[v.cue_group] for c, v in zip(cols, self.mods)]
        cols.append(self._candidate_ll(Z, Y, cue, []))
        return np.stack(cols, 1)

    def _noise_prior(self) -> tuple:
        """Empirical Bayes (DESIGN §1.3 step 1, THEORY-R2 C1): noise prior centred on the MEDIAN noise posterior
        mean of the slot's versions; (a0, b0) of the configuration while the slot has no version."""
        if not self.mods:
            return self.cfg["a0"], self.cfg["b0"]
        med = float(np.median([float(np.mean(v.noise_var())) for v in self.mods]))
        a = 2.0
        return a, max(med, 1e-12) * (a - 1.0)

    def _candidate_ll(self, Z, Y, C, past: list) -> np.ndarray:
        """Row-wise log predictive of (Y, C) under a fresh version trained on the events in ``past``."""
        lam = lam_vector(self.slices, self._lam_for_new())
        a0, b0 = self._noise_prior()
        D = Z.shape[1]
        if past:
            Zp = np.concatenate([p["phi"] for p in past])
            Yp = np.concatenate([p["y"] for p in past])
            S, B = Zp.T @ Zp, Zp.T @ Yp
            syy, sw = (Yp * Yp).sum(0), float(len(Zp))
            fac = factor(S, lam)
            W = solve(fac, B)
            an = a0 + 0.5 * sw
            bn = b0 + 0.5 * np.maximum(syy - (B * W).sum(0), 0.0)
            q = quad(fac, Z)
            mu = Z @ W
        else:
            an, bn = a0, np.full(self.k, b0)
            q = (Z * Z / lam[None, :D]).sum(1)
            mu = np.zeros((len(Z), self.k))
        s2 = (bn / an)[None, :] * (1.0 + q)[:, None]
        ll = robust_t_loglik(Y, mu, s2, min(2.0 * an, 4.0))
        if self.vdc and C is not None:
            cm = CueNIW(self.vdc)
            for p in past:
                cm.update(p["cue"])
            ll = ll + cm.logpdf(C)
        return ll

    def _bocpd_new(self, Z, Y, C) -> float:
        """A1: event log-likelihood of 'new' = log-mean-exp over candidates started r = 0..R-1 events ago."""
        R = int(self.cfg["R_new"])
        past = self.recent[-(R - 1):] if R > 1 else []
        vals = []
        for r in range(0, len(past) + 1):
            sub = past[len(past) - r:] if r else []
            try:
                vals.append(float(self._candidate_ll(Z, Y, C, sub).sum()))
            except SolverFailure:
                continue
        return float(logsumexp(np.array(vals)) - math.log(len(vals)))

    # ============================================================================================ training stream
    def observe_event(self, X: np.ndarray, Z: np.ndarray, Y: np.ndarray, C: Optional[np.ndarray], eid: str) -> None:
        self._prov = None
        K = self.K()
        new_ll = self._bocpd_new(Z, Y, C)
        if K:
            L = self.lls(Z, Y, C)
            ll = np.concatenate([L[:, :K].sum(0), [new_ll]])
        else:
            ll = np.array([new_ll])
        ent = {"x": X, "phi": Z, "y": Y, "cue": C, "present": None, "ll": ll, "new_ll": new_ll, "eid": eid,
               "idx": self.seen}
        self.win.append(ent)
        self.recent.append({"x": X, "phi": Z, "y": Y, "cue": C})
        keep = max(int(self.cfg["R_new"]) - 1, 0)
        self.recent = self.recent[-keep:] if keep else []
        self.seen += 1
        if len(self.win) > self.hp["lag"]:
            self._commit_oldest()

    def _recompute_window(self) -> None:
        if not self.win:
            return
        K = self.K()
        for w in self.win:
            L = self.lls(w["phi"], w["y"], w["cue"])
            w["ll"] = np.concatenate([L[:, :K].sum(0), [w["new_ll"]]])

    def _rank_growth(self, s, cur: int) -> bool:
        """Step (2): the event lies in a still-unexplored direction of cur (mean z^T Lambda^-1 z > theta_u) and its
        residuals are inside cur's predictive band (>= 90% of rows inside the two-sided 99% Student-t band)."""
        from scipy import stats as sst
        v = self.mods[cur]
        mu, s2, nu, q = v.predictive(s["phi"])
        if not float(np.mean(q)) > self.cfg["theta_u"]:
            return False
        z = np.abs(s["y"] - mu) / np.sqrt(s2)
        inside = float(np.mean(np.all(z <= sst.t.ppf(0.995, nu), axis=1)))
        return inside >= 0.9

    def _spawn_from(self, post) -> int:
        """Called by RES-F's _commit_oldest when 'new' is the smoothed MAP of the oldest event and the window's
        summed evidence for 'new' >= tau. Applies steps (2), (4), (5) of DESIGN §1.3."""
        s = self.win[0]
        K = self.K()
        self._just_spawned = False
        if K == 0:
            self._spawn_group = self.next_group
            self._just_spawned = True
            self.decisions["spawn"] += 1
            return self._new_module()
        cur = self.last_commit if self.last_commit is not None else int(np.argmax(post[:K]))
        if self._rank_growth(s, cur):
            self.decisions["rank_growth"] += 1
            return cur
        m = min(int(self.cfg["m_p"]), len(self.win))
        margins = [float(w["ll"][K] - np.max(w["ll"][:K])) for w in self.win[:m]]
        if m < int(self.cfg["m_p"]) or min(margins) <= 0.0 or sum(margins) < self.cfg["tau"]:
            self.decisions["not_persistent"] += 1
            return int(np.argmax(post[:K]))
        moves = self._blocked_matches(self.win[:m])
        cand = list(self.win[:m]) + [self.blocked[i] for i in moves]
        ok, group, info = self._routable(cand, cur)
        info.update({"event": int(s["idx"]), "margins": margins, "blocked_rows_joined": len(moves)})
        self.route_log = (self.route_log + [info])[-64:]      # bounded diagnostic tail (persisted, counted)
        if not ok:
            self.decisions["blocked_unroutable"] += 1
            self.decisions["capacity_flag"] += 1
            self.decisions["potential_tx28"] += 1
            self.blocked.append({"x": s["x"], "phi": s["phi"], "y": s["y"], "cue": s["cue"],
                                 "owner": int(self.uids[cur]), "idx": int(s["idx"]), "eid": s["eid"]})
            self.blocked = self.blocked[-int(self.cfg["blocked_keep"]):] if self.cfg["blocked_keep"] else []
            return cur
        self._spawn_group = group
        self._just_spawned = True
        self._to_move = [self.blocked[i] for i in moves]
        self.blocked = [b for i, b in enumerate(self.blocked) if i not in set(moves)]
        self.decisions["spawn"] += 1
        return self._new_module()

    def _blocked_matches(self, entries: list) -> list:
        """ADV-MATH O1(v): blocked-spawn events kept as raw rows join a later candidate when the candidate (fitted on
        the triggering window) explains them better than the version that absorbed them (y + cue log-likelihood).
        Their rows then count toward the candidate's usage prior and, if it spawns, are moved by EXACT retraction
        from the absorbing version (RES-G LinearEvidence.retract) into the new one."""
        if not self.blocked:
            return []
        Zc = np.concatenate([e["phi"] for e in entries])
        Yc = np.concatenate([e["y"] for e in entries])
        out = []
        groups = self._groups() if self.vdc else {}
        for i, b in enumerate(self.blocked):
            if b["owner"] not in self.uids:
                continue
            o = self.mods[self.uids.index(b["owner"])]
            if self.vdc and b["cue"] is not None:          # routing is about the cue: join on cue evidence
                cm = CueNIW(self.vdc)
                for e in entries:
                    cm.update(e["cue"])
                ll_c = float(cm.logpdf(b["cue"]).sum())
                ll_o = float(groups[o.cue_group].logpdf(b["cue"]).sum())
            else:
                try:
                    ll_c = float(self._candidate_ll(b["phi"], b["y"], None, entries).sum())
                except SolverFailure:
                    continue
                ll_o = float(o.loglik(b["phi"], b["y"]).sum())
            if ll_c > ll_o:
                out.append(i)
        del Zc, Yc
        return out

    def _move_blocked(self, target: int) -> None:
        v = self.mods[target]
        for b in getattr(self, "_to_move", []):
            if b["owner"] not in self.uids:
                continue
            o = self.mods[self.uids.index(b["owner"])]
            o.ev.retract(b["eid"], b["phi"], b["y"])
            o.ev.commit_update()
            if self.vdc and b["cue"] is not None:
                o.cue.update(b["cue"], w=-1.0)
            o.n_events -= 1
            v.add_event(b["phi"], b["y"], b["cue"], b["eid"], self.cfg["prior_growth"], PRIOR_GRID,
                        self.cfg["prior_sweeps"])
            self.assign_ev.append((int(b["idx"]), int(v.uid)))
            self.decisions["moved_from_blocked"] = self.decisions.get("moved_from_blocked", 0) + 1
            self.decisions["potential_tx28"] -= 1
        self._to_move = []

    def _maybe_fork(self, target: int) -> int:
        """Hook called by RES-F's _commit_oldest after the target is chosen: step (2) precedes step (3) — an event
        in an unexplored direction of cur that cur's band explains stays in cur even if another version wins."""
        cur = self.last_commit
        if self._just_spawned:
            self._just_spawned = False
            return target
        if cur is not None and target != cur and target < self.K() and cur < self.K():
            if self._rank_growth(self.win[0], cur):
                self.decisions["rank_growth"] += 1
                return cur
            self.decisions["recurrence"] += 1
        elif target == cur:
            self.decisions["stay"] += 1
        return target

    def _commit(self, s, target: int) -> None:
        if self.last_commit is not None and target != self.last_commit:
            self.events["switch"] += 1
        v = self.mods[target]
        info = v.add_event(s["phi"], s["y"], s["cue"], s["eid"], self.cfg["prior_growth"], PRIOR_GRID,
                           self.cfg["prior_sweeps"])
        if self.cfg["seal"]:
            snap = v.maybe_seal(s["phi"], s["y"], int(s["idx"]))
            if snap is not None:
                self.seal_log = (self.seal_log + [snap])[-64:]
        self.last_commit = target
        self.n_commit += 1
        self.assign_ev.append((int(s["idx"]), int(v.uid)))
        if getattr(self, "_to_move", None):
            self._move_blocked(target)
        if info.get("prior_epoch"):
            self.events["prior_epochs"] = self.events.get("prior_epochs", 0) + 1

    # ---------------------------------------------------------------------------------------------- routability
    def _routable(self, entries: list, cur: int) -> tuple:
        """[HYP] design rule (ADV-MATH O1), corrected per Round 4. Returns (routable, cue group for the new version,
        log record)."""
        eps = float(self.cfg["eps_r"])
        mode = self.cfg["query_mode"]
        C = np.concatenate([e["cue"] for e in entries]) if (self.vdc and entries[0]["cue"] is not None) else None
        Z = np.concatenate([e["phi"] for e in entries])
        Y = np.concatenate([e["y"] for e in entries])
        info: dict = {"mode": mode, "rule": "HYP heuristic (not a theorem)"}
        ok_a, best_g = False, None
        if C is not None and len(C) >= 4:
            A, Bh = C[0::2], C[1::2]
            groups = self._groups()
            n_tot = sum(v.n for v in self.mods)
            best = None
            for g, gm in groups.items():
                mu_g, cov_g = gm.gaussian()
                r = []
                for fit, ev in ((A, Bh), (Bh, A)):
                    nf = len(fit)
                    nu_s = self.vdc + 2.0                              # shrink toward the group's covariance
                    mu_c = fit.mean(0)
                    Sc = (fit - mu_c).T @ (fit - mu_c)
                    cov_c = (nu_s * cov_g + Sc) / (nu_s + nf)
                    r.append(_gauss_logpdf(ev, mu_c, cov_c) - gm.logpdf(ev))
                r = np.concatenate(r)
                k_hat = float(r.mean())
                se = float(r.std(ddof=1) / math.sqrt(len(r))) if len(r) > 1 else float("inf")
                db = max(k_hat - Z95 * se, 0.0) / 4.0                  # D_B = KL/4 for equal-covariance Gaussians
                n_g = sum(v.n for v in self.mods if v.cue_group == g)
                if mode == "stream":
                    ratio = 1.0
                else:                                                  # usage prior of the query mode
                    ratio = (n_g + 1.0) / (len(C) + 1.0)
                eps_hat = min(1.0, math.sqrt(ratio) * math.exp(-db))
                if best is None or eps_hat > best[0]:
                    best = (eps_hat, g, db, k_hat, se)
            eps_hat, best_g, db, k_hat, se = best
            ok_a = eps_hat <= eps
            info.update({"R_a": {"eps_hat": eps_hat, "D_B_lcb": db, "KL_hat": k_hat, "se": se,
                                 "nearest_group": int(best_g), "n_rows": int(len(C)), "n_total": float(n_tot)}})
        ok_b = False
        if mode == "stream" and len(Z) >= 4:
            v = self.mods[cur]
            ia, ib = np.arange(0, len(Z), 2), np.arange(1, len(Z), 2)
            dbs = []
            for fa, fb in ((ia, ib), (ib, ia)):
                try:
                    lam = lam_vector(self.slices, self._lam_for_new())
                    a0, b0 = self._noise_prior()
                    S, B = Z[fa].T @ Z[fa], Z[fa].T @ Y[fa]
                    fac = factor(S, lam)
                    W = solve(fac, B)
                    an = a0 + 0.5 * len(fa)
                    bn = b0 + 0.5 * np.maximum((Y[fa] * Y[fa]).sum(0) - (B * W).sum(0), 0.0)
                    s1 = (bn / an)[None, :] * (1.0 + quad(fac, Z[fb]))[:, None]
                    m1 = Z[fb] @ W
                except SolverFailure:
                    continue
                m2, s2, _, _ = v.predictive(Z[fb])
                db_rows = ((m1 - m2) ** 2 / (4 * (s1 + s2)) + 0.5 * np.log((s1 + s2) / (2 * np.sqrt(s1 * s2)))).sum(1)
                dbs.append(db_rows)
            if dbs:
                d_sample = float(np.concatenate(dbs).mean())
                b_ev = len(Z) / max(len(entries), 1)
                d_event = d_sample * b_ev
                need = 10.0 * math.log(1.0 / eps) * self.hp["hazard"]     # 1/h >= 10 log(1/eps)/D_B (events)
                ok_b = d_event >= need
                info["R_b"] = {"D_B_per_event": d_event, "required": need, "units": "events"}
        if self.cfg.get("routability", "corrected") == "off":     # ablation arm (ADV-MATH §5: rule disabled)
            info["rule_disabled"] = True
            ok_b = ok_b or not ok_a
        info["R_a_ok"], info["R_b_ok"] = bool(ok_a), bool(ok_b)
        if ok_a:
            group = self.next_group
        elif ok_b:
            group = best_g if best_g is not None else self.mods[cur].cue_group
            info["stream_routable_only"] = True
        else:
            group = None
        info["routable"] = bool(ok_a or ok_b)
        return bool(ok_a or ok_b), group, info

    # ================================================================================================== queries
    def provisional(self) -> dict:
        """Inference view of the pending window (no state change): every pending event is added provisionally to
        its filtered-MAP version (or to one provisional new version). Cached until the next observe_event."""
        if self._prov is not None:
            return self._prov
        K = self.K()
        out = {"W": [v.ev.W for v in self.mods], "new": None, "extra_cue": {}}
        if self.win and K:
            alphas, _ = self._forward(K)
            tgt = [int(np.argmax(a)) for a in alphas]
            for t in sorted(set(tgt)):
                rows = [w for w, tt in zip(self.win, tgt) if tt == t]
                Zp = np.concatenate([w["phi"] for w in rows])
                Yp = np.concatenate([w["y"] for w in rows])
                if t < K:
                    v = self.mods[t]
                    try:
                        fac = factor(v.ev.S + Zp.T @ Zp, v.ev.lam_vec)
                        out["W"][t] = solve(fac, v.ev.B + Zp.T @ Yp)
                    except SolverFailure:
                        pass
                    if self.vdc and rows[0]["cue"] is not None:
                        out["extra_cue"].setdefault(v.cue_group, []).append(np.concatenate([w["cue"] for w in rows]))
                else:
                    lam = lam_vector(self.slices, self._lam_for_new())
                    try:
                        W = solve(factor(Zp.T @ Zp, lam), Zp.T @ Yp)
                    except SolverFailure:
                        continue
                    cm = CueNIW(self.vdc)
                    if self.vdc and rows[0]["cue"] is not None:
                        cm.update(np.concatenate([w["cue"] for w in rows]))
                    out["new"] = {"W": W, "cue": cm, "n": float(len(Zp))}
        self._prov = out
        return out

    def query(self, Z: np.ndarray, C: Optional[np.ndarray], mode: str) -> tuple:
        """Per-row posterior over versions (+ provisional new version) and the mixture prediction.
        p(v | x) propto C_g(v)(c(x)) * pi(v); pi = one-step stream filter (stream) or usage (independent);
        truncated to the top-k_r versions with EXACT zeros (DESIGN §1.3a). Never reads batch-mates."""
        K = self.K()
        n = len(Z)
        if K == 0:
            return np.zeros((n, self.k)), np.zeros((n, 0))
        prov = self.provisional()
        lp = self.query_logpost(None, Z, None, None, None, None, "current" if mode == "stream" else "independent")
        cols_W = list(prov["W"])
        new = prov["new"]
        if self.vdc and C is not None:
            groups = {g: m for g, m in self._groups().items()}
            for g, extra in prov["extra_cue"].items():
                m = CueNIW.pooled([groups[g]])
                for e in extra:
                    m.update(e)
                groups[g] = m
            gl = {g: m.logpdf(C) for g, m in groups.items()}
            lp = lp.copy()
            lp[:, :K] = lp[:, :K] + np.stack([gl[v.cue_group] for v in self.mods], 1)
            lp[:, K] = lp[:, K] + (new["cue"].logpdf(C) if new is not None else 0.0)
        if new is not None:
            cols_W.append(new["W"])
            keep = lp
        else:
            keep = lp[:, :K]
        keep = keep - logsumexp(keep, axis=1)[:, None]
        kr = int(self.cfg["top_k"])
        if keep.shape[1] > kr:
            order = np.argsort(-keep, axis=1, kind="stable")
            mask = np.zeros_like(keep, bool)
            np.put_along_axis(mask, order[:, :kr], True, axis=1)
            keep = np.where(mask, keep, -np.inf)
        P = np.exp(keep - logsumexp(keep, axis=1)[:, None])
        out = np.zeros((n, self.k))
        for j, W in enumerate(cols_W):
            nz = P[:, j] > 0
            if np.any(nz):
                out[nz] += P[nz, j:j + 1] * (Z[nz] @ W)
        return out, P

    # ============================================================================================== persistence
    def vstate(self) -> dict:
        def ent(w):
            return {"x": w["x"], "y": w["y"], "cue": w["cue"], "ll": w["ll"], "new_ll": float(w["new_ll"]),
                    "eid": w["eid"], "idx": int(w["idx"])}
        return {"slot": self.slot, "k": self.k, "D": self.D, "dc": self.vdc,
                "versions": [v.state() for v in self.mods], "uids": [int(u) for u in self.uids],
                "root": [int(u) for u in self.root], "next_uid": int(self.next_uid), "seen": int(self.seen),
                "n_commit": int(self.n_commit), "last_commit": -1 if self.last_commit is None else int(self.last_commit),
                "alpha_prev": None if self.alpha_prev is None else self.alpha_prev.copy(),
                "events_json": __import__("json").dumps(self.events, sort_keys=True),
                "decisions_json": __import__("json").dumps(self.decisions, sort_keys=True),
                "win": [ent(w) for w in self.win],
                "recent": [{"x": r["x"], "y": r["y"], "cue": r["cue"]} for r in self.recent],
                "next_group": int(self.next_group),
                "assign_ev": np.array(self.assign_ev, np.int64).reshape(-1, 2),
                "blocked": [{"x": b["x"], "y": b["y"], "cue": b["cue"], "owner": int(b["owner"]),
                             "idx": int(b["idx"]), "eid": b["eid"]} for b in self.blocked],
                "route_log_json": __import__("json").dumps(self.route_log, default=float),
                "seal_log_json": __import__("json").dumps(self.seal_log, default=float)}

    def load_vstate(self, sd: dict) -> None:
        import json
        self.mods = [Version.from_state(v, self.slices) for v in sd["versions"]]
        for i, v in enumerate(self.mods):
            v.mid = i
        K = len(self.mods)
        self.uids = [int(u) for u in sd["uids"]]
        self.root = [int(u) for u in sd["root"]]
        self.cues, self.offset, self.sealed = [None] * K, [0.0] * K, [False] * K
        self.ewma, self.hist_c, self.hist_u = [None] * K, [0.0] * K, [np.zeros(0) for _ in range(K)]
        self.next_uid, self.seen, self.n_commit = int(sd["next_uid"]), int(sd["seen"]), int(sd["n_commit"])
        self.last_commit = None if int(sd["last_commit"]) < 0 else int(sd["last_commit"])
        self.alpha_prev = None if sd["alpha_prev"] is None else np.array(sd["alpha_prev"], np.float64)
        self.events = json.loads(sd["events_json"])
        self.decisions = json.loads(sd["decisions_json"])

        def arr(a):
            return None if a is None else np.array(a, np.float64)
        self.win = []
        for w in sd["win"]:
            X = arr(w["x"])
            self.win.append({"x": X, "phi": self.featurize(X), "y": arr(w["y"]), "cue": arr(w["cue"]),
                             "present": None, "ll": arr(w["ll"]), "new_ll": float(w["new_ll"]), "eid": str(w["eid"]),
                             "idx": int(w["idx"])})
        self.recent = []
        for r in sd["recent"]:
            X = arr(r["x"])
            self.recent.append({"x": X, "phi": self.featurize(X), "y": arr(r["y"]), "cue": arr(r["cue"])})
        self.next_group = int(sd["next_group"])
        self.assign_ev = [tuple(int(v) for v in r) for r in np.asarray(sd["assign_ev"]).reshape(-1, 2).tolist()]
        self.blocked = [{"x": arr(b["x"]), "phi": self.featurize(arr(b["x"])), "y": arr(b["y"]),
                         "cue": arr(b["cue"]), "owner": int(b["owner"]), "idx": int(b["idx"]), "eid": str(b["eid"])}
                        for b in sd["blocked"]]
        self.route_log = json.loads(sd["route_log_json"])
        self.seal_log = json.loads(sd["seal_log_json"])
        self._prov = None
