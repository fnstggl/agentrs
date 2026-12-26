"""Proposers of candidate explanations. They read ONLY fold-0 observations of the current segment (see
``evidence.fold_of``); the posterior credits a proposal on the held-out fold and on later observations only.

Families (cause): alternative rules fitted on all segment data (H1), context exceptions with a constant or a
re-fitted sub-rule (H2), abrupt / gradual changes and reactivation of archived versions (H3), corruption onsets
for all sources or one source (H4), latent switching between the rule and an alternative (H5), composites of an
exception and a corruption onset (H2+H4), and the ``unknown`` residual model. Ranking inside a family uses the
fold-0 likelihood gain minus the description length; only the top few per family are kept.
"""
from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any, Callable, Mapping, Sequence

from .evidence import AUDIT, EvidenceLog, Obs, Schema
from .hypotheses import (AdaptiveConst, CategoricalRule, Gradual, Hypothesis, Latent, Mechanism, Piecewise, Pred,
                         ResidualCells, Threshold, WithException, clip, fit_calibrated_threshold, fit_categorical,
                         fit_threshold)
from .observation_model import ObservationModel
from .priors import Priors


@dataclasses.dataclass
class ProposalContext:
    log: EvidenceLog
    schema: Schema
    incumbent: Mechanism
    seg_start: int
    now: int
    priors: Priors
    obs_model: ObservationModel
    archived: Sequence[tuple[str, Mechanism]] = ()
    cp_hints: Sequence[int] = ()
    grid_step: int = 10
    per_family: int = 3
    known: frozenset = frozenset()  # hids already in the posterior (not re-scored here)
    min_t0: int = 0  # no change point before this time (the rule was fitted on the data before it)


def make_binner(schema: Schema, bins: int = 10) -> Callable[[str, Mapping[str, Any]], Any]:
    rng = dict(schema.numeric)

    def binner(f: str, x: Mapping[str, Any]) -> Any:
        if f in rng:
            lo, hi = rng[f]
            return min(bins - 1, max(0, int((float(x[f]) - lo) / (hi - lo) * bins)))
        return str(x.get(f))
    return binner


def _rank_p(m: Mechanism, o: Obs) -> float:
    f = getattr(m, "p_fast", None)
    return f(o.x, o.t) if f is not None else m.p1(o.x, o.t)


def _lp(p: float, y: int) -> float:
    return math.log(clip(p if y == 1 else 1 - p))


class Proposer:
    def __init__(self, ctx: ProposalContext):
        self.c = ctx
        s = ctx.schema
        self.d0: list[Obs] = ctx.log.window(ctx.seg_start, ctx.now + 1, fold=0)
        self.inc = ctx.incumbent
        self.p_inc = [self.inc.p1(o.x, o.t) for o in self.d0]
        self.contested = [(p >= 0.5) != (o.y == 1) for p, o in zip(self.p_inc, self.d0)]
        self.n = len(self.d0)
        self.created = ctx.now + 1
        self.inc_feature = getattr(self.inc, "feature", None)
        lo = max(ctx.seg_start, ctx.min_t0) + 10
        hi = ctx.now - 4
        grid = list(range(lo - lo % ctx.grid_step + ctx.grid_step, hi, ctx.grid_step))
        hints = sorted({h - h % 5 for h in ctx.cp_hints if lo <= h < hi})
        self.t0_grid = sorted(set(grid) | set(hints))
        self.n_grid = max(1, len(grid))
        self.eta0 = ctx.obs_model.base[0] / sum(ctx.obs_model.base)

    # ------------------------------------------------------------------------------------------ helpers
    def _hyp(self, hid: str, cause: str, mech: Mechanism, dl: float, proposer: str, onset=None, scope=None,
             **meta) -> Hypothesis:
        return Hypothesis(hid=hid, cause=cause, mech=mech, rel=self.c.obs_model.state(onset, scope), dl=dl,
                          created_t=self.created, provenance={"proposer": proposer, "read_folds": (0,),
                                                              "seg_start": self.c.seg_start, "n_read": self.n},
                          meta=meta)

    def _range(self, f: str) -> float:
        lo, hi = self.c.schema.numeric[f]
        return hi - lo

    def _gain(self, idx: Sequence[int], p_new: Callable[[Obs], float]) -> float:
        return sum(_lp(p_new(self.d0[i]), self.d0[i].y) - _lp(self.p_inc[i], self.d0[i].y) for i in idx)

    def new_rule_like(self, rows_idx: Sequence[int]) -> Mechanism | None:
        """Refit the incumbent's own form (same feature) on the given rows."""
        rows = [(self.d0[i].x, self.d0[i].y) for i in rows_idx]
        if isinstance(self.inc, Threshold):
            thr, below, _ = fit_threshold(rows, self.inc.feature)
            return self.inc.with_thr(thr, below)
        if isinstance(self.inc, CategoricalRule):
            pos, _ = fit_categorical(rows, self.inc.feature)
            return CategoricalRule(self.inc.feature, pos, self.inc.eps)
        return None

    def integrated_rule(self, below: int, feature: str | None = None) -> Threshold:
        """A threshold rule whose threshold is NOT fitted but integrated over a grid spanning the feature range
        (prior: exponential in the shift from the incumbent, with mean ``priors.shift_mu``; shifts the incumbent's
        own offset posterior covers are discouraged). Learned prequentially, so its credit is a marginal likelihood
        and its complexity is paid there, not by a description length for the threshold."""
        inc = self.inc
        f = feature or inc.feature
        lo, hi = self.c.schema.numeric[f]
        n = 26
        step = (hi - lo) / (n - 1)
        R = hi - lo
        mu = max(0.02, self.c.priors.shift_mu)
        lw_w = inc.width_logw()
        k = max(range(len(lw_w)), key=lambda j: lw_w[j])
        ref = inc.thr_eff if f == inc.feature else (lo + hi) / 2
        logw = []
        for j in range(n):
            d = abs(lo + j * step - ref)
            lp = -d / (mu * R) if f == inc.feature else 0.0
            if f == inc.feature and d < 40:
                lp -= 4.0
            logw.append(lp)
        return Threshold(f, lo, below, inc.eps, [inc.widths[k]], logw, learn=True,
                         offsets=[j * step for j in range(n)])

    def _shift_dl(self, new: Mechanism) -> float:
        if isinstance(new, Threshold) and isinstance(self.inc, Threshold):
            d = (new.thr - self.inc.thr_eff) / self._range(new.feature)
            return self.c.priors.dl_threshold() + self.c.priors.dl_shift(d) + (0.0 if new.below == self.inc.below else 2.0)
        if isinstance(new, CategoricalRule):
            k = len(self.c.schema.categorical[new.feature])
            return k * math.log(2) * 0.5
        return self.c.priors.dl_threshold()

    # ------------------------------------------------------------------------------------------ families
    def all(self) -> list[Hypothesis]:
        if self.n < 6 or sum(self.contested) < 2:
            return []
        out: list[Hypothesis] = []
        for fam in (self.misspecified, self.exceptions, self.changes, self.corruption, self.latent):
            out += fam()
        out += self.composites(out)
        return out

    def misspecified(self) -> list[Hypothesis]:
        rows = [(o.x, o.y) for o in self.d0]
        inc_err = sum(self.contested)
        cands = []
        nf = len(self.c.schema.numeric) + len(self.c.schema.categorical)
        for f in self.c.schema.numeric:
            thr, below, err = fit_threshold(rows, f)
            if err >= inc_err:
                continue
            m = fit_calibrated_threshold(rows, f, thr, below)
            m.learn = True
            same = f == self.inc_feature
            dl = (self.c.priors.dl_threshold() + self.c.priors.dl_shift((thr - self.inc.thr_eff) / self._range(f))
                  if same and isinstance(self.inc, Threshold) else self.c.priors.dl_new_rule(nf))
            cands.append((err + dl, f"H1|{m.key()}", m, dl))
        for f, vals in self.c.schema.categorical.items():
            pos, err = fit_categorical(rows, f)
            if err >= inc_err or not pos or len(pos) == len(vals):
                continue
            m = CategoricalRule(f, pos, eps=min(0.15, max(0.01, (err + 1) / (self.n + 2))))
            dl = self.c.priors.dl_new_rule(nf) + len(vals) * math.log(2) * 0.5
            cands.append((err + dl, f"H1|{m.key()}", m, dl))
        cands.sort(key=lambda z: z[0])
        return [self._hyp(hid, "H1", m, dl, "misspecified", rule=m.key())
                for _, hid, m, dl in cands[: self.c.per_family - 1]]

    def predicates(self) -> list[Pred]:
        preds = []
        for f, vals in self.c.schema.categorical.items():
            if f == self.inc_feature:
                continue
            preds += [Pred(f, "==", v) for v in vals]
        for f in self.c.schema.numeric:
            if f == self.inc_feature:
                continue
            xs = sorted(float(o.x[f]) for o in self.d0)
            for q in (0.1, 0.25, 0.5, 0.75, 0.9):
                v = round(xs[min(len(xs) - 1, int(q * len(xs)))], 0)
                preds += [Pred(f, "<", float(v)), Pred(f, ">=", float(v))]
        return preds

    def exceptions(self) -> list[Hypothesis]:
        preds = self.predicates()
        npred = len(preds)
        cands = []
        for pr in preds:
            idx = [i for i, o in enumerate(self.d0) if pr(o.x)]
            k = sum(self.contested[i] for i in idx)
            if k < 2 or len(idx) < 3:
                continue
            support = len(idx) / self.n
            ys = [self.d0[i].y for i in idx]
            a, b = 1 + sum(ys), 1 + len(ys) - sum(ys)
            pc = a / (a + b)
            subs = [("const", AdaptiveConst(1.0, 1.0), self._gain(idx, lambda o: pc), math.log(2))]
            if isinstance(self.inc, Threshold) and len(idx) >= 6:
                thr, below, _ = fit_threshold([(self.d0[i].x, self.d0[i].y) for i in idx], self.inc.feature)
                m = self.inc.with_thr(thr, below)
                g = self._gain(idx, lambda o: m.p_fast(o.x))
                subs.append(("refit", self.integrated_rule(below), g, 2.0 if below != self.inc.below else 0.0))
            for kind, sub, g, sdl in subs:
                dl = self.c.priors.dl_predicate(npred, support) + sdl
                if g > 1.0:
                    cands.append((g - dl, pr, kind, sub, dl, support))
        cands.sort(key=lambda z: -z[0])
        out = []
        seen = set()
        for score, pr, kind, sub, dl, support in cands:
            if pr.key() in seen:
                continue
            seen.add(pr.key())
            mech = WithException(self.inc, pr, sub)
            out.append(self._hyp(f"H2|{pr.key()}|{kind}|{getattr(sub, 'below', '')}", "H2", mech, dl,
                                 "exception", predicate=pr.key(), sub=kind, support=round(support, 4),
                                 fold0_gain=round(score + dl, 3)))
            if len(out) >= self.c.per_family + 1:
                break
        return out

    def _after(self, t0: int) -> list[int]:
        return [i for i, o in enumerate(self.d0) if o.t >= t0]

    def changes(self) -> list[Hypothesis]:
        cands = []
        dl_t = self.c.priors.dl_grid(self.n_grid)
        best_alt = None
        # coarse pass over every other grid point, then the neighbours of the best ones
        coarse = self.t0_grid[::2]
        pre = []
        for t0 in coarse:
            idx = self._after(t0)
            if len(idx) < 8 or sum(self.contested[i] for i in idx) < 2:
                continue
            new = self.new_rule_like(idx)
            if new is not None:
                pre.append((self._gain(idx, (lambda o: new.p_fast(o.x)) if isinstance(new, Threshold)
                                       else (lambda o: new.p1(o.x, o.t))), t0))
        pre.sort(key=lambda z: -z[0])
        keep = set()
        for _, t0 in pre[:3]:
            k = self.t0_grid.index(t0)
            keep.update(self.t0_grid[max(0, k - 1): k + 2])
        keep.update(h for h in self.t0_grid if h % self.c.grid_step)  # monitor hints
        for t0 in sorted(keep):
            idx = self._after(t0)
            if len(idx) < 8 or sum(self.contested[i] for i in idx) < 2:
                continue
            new = self.new_rule_like(idx)
            if new is None:
                continue
            g = self._gain(idx, (lambda o: new.p_fast(o.x)) if isinstance(new, Threshold) else (lambda o: new.p1(o.x, o.t)))
            dl = dl_t + self._shift_dl(new)
            if g > 1.0:
                cands.append((g - dl, t0, new, dl, g))
                
            if isinstance(self.inc, Threshold):  # the mechanism switched to another numeric feature
                for f in self.c.schema.numeric:
                    if f == self.inc.feature:
                        continue
                    rows = [(self.d0[i].x, self.d0[i].y) for i in idx]
                    thr, below, _ = fit_threshold(rows, f)
                    m = self.inc.with_thr(thr, below)
                    m.feature = f
                    ga = self._gain(idx, lambda o: m.p_fast(o.x))
                    dla = dl_t + self.c.priors.dl_new_rule(len(self.c.schema.numeric) + len(self.c.schema.categorical))
                    if ga > 1.0 and (best_alt is None or ga - dla > best_alt[0]):
                        best_alt = (ga - dla, t0, m, dla, ga)
        cands.sort(key=lambda z: -z[0])
        out = []
        for score, t0, new, dl, g in cands[: self.c.per_family]:
            if isinstance(new, Threshold):  # the new threshold is integrated, not plugged in (see integrated_rule)
                rule = self.integrated_rule(new.below)
                dl = dl_t + (2.0 if new.below != self.inc.below else 0.0)
                hid = f"H3|abrupt|{t0}|int{new.below}"
            else:
                rule, hid = new, f"H3|abrupt|{t0}|{new.key()}"
            mech = Piecewise([(self.c.seg_start, self.inc), (t0, rule)])
            out.append(self._hyp(hid, "H3", mech, dl, "change", kind="abrupt", t0=t0,
                                 new_rule=new.key(), new_thr=getattr(new, "thr", None), fold0_gain=round(g, 3)))
        if best_alt is not None:
            score, t0, new, dl, g = best_alt
            out.append(self._hyp(f"H3|abrupt|{t0}|{new.key()}", "H3", Piecewise([(self.c.seg_start, self.inc),
                                                                                    (t0, new)]), dl, "change",
                                 kind="abrupt_other_feature", t0=t0, new_rule=new.key(), fold0_gain=round(g, 3)))
        # gradual: centred on the best abrupt estimates
        if isinstance(self.inc, Threshold):
            gbest = None
            for score, ta, new, dl, g in cands[:3]:
                for L in (40, 80, 120):
                    t0, t1 = ta - L // 2, ta + L // 2
                    if t0 <= self.c.seg_start + 5:
                        continue
                    late = [i for i in idx_after(self.d0, t1)]
                    thr = new.thr
                    if len(late) >= 8:
                        thr = fit_threshold([(self.d0[i].x, self.d0[i].y) for i in late], self.inc.feature)[0]
                    gm = Gradual(self.inc, thr, t0, t1)
                    gg = self._gain(self._after(t0), lambda o: gm.p_fast(o.x, o.t))
                    dlg = dl_t + math.log(3) + self.c.priors.dl_threshold() + \
                        self.c.priors.dl_shift((thr - self.inc.thr_eff) / self._range(self.inc.feature))
                    if gbest is None or gg - dlg > gbest[0]:
                        gbest = (gg - dlg, gm, dlg, t0, t1, thr, gg)
            if gbest is not None and gbest[6] > 1.0:
                _, gm, dlg, t0, t1, thr, gg = gbest
                out.append(self._hyp(f"H3|gradual|{t0}-{t1}|{10 * round(thr / 10):.0f}", "H3", gm, dlg, "change", kind="gradual",
                                     t0=t0, t1=t1, new_thr=thr, fold0_gain=round(gg, 3)))
        # reactivation of archived versions (a recurring regime)
        n_arch = len(self.c.archived)
        for vid, mech in self.c.archived:
            best = None
            per = [_lp(_rank_p(mech, o), o.y) - _lp(self.p_inc[i], o.y) for i, o in enumerate(self.d0)]
            suf = [0.0] * (self.n + 1)
            for k in range(self.n - 1, -1, -1):
                suf[k] = suf[k + 1] + per[k]
            k = 0
            for t0 in self.t0_grid:
                while k < self.n and self.d0[k].t < t0:
                    k += 1
                if self.n - k < 5:
                    break
                if best is None or suf[k] > best[0]:
                    best = (suf[k], t0)
            if best is not None and best[0] > 1.0:
                dl = self.c.priors.dl_grid(self.n_grid) + math.log(max(1, n_arch))
                m = Piecewise([(self.c.seg_start, self.inc), (best[1], mech.fresh())])
                out.append(self._hyp(f"H3|reactivate|{vid}|{best[1]}", "H3", m, dl, "reactivation",
                                     kind="reactivate", t0=best[1], reactivate=vid, fold0_gain=round(best[0], 3)))
        return out

    def corruption(self) -> list[Hypothesis]:
        out = []
        scopes = ["all"] + list(self.c.schema.sources)
        dl_scope = math.log(1 + len(self.c.schema.sources))
        grid = sorted(set(([self.c.seg_start] if self.c.seg_start >= self.c.min_t0 > 0 else []) + list(self.t0_grid)))
        etas = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65)
        e0 = self.eta0
        cands = []
        for sc in scopes:
            idx = [i for i, o in enumerate(self.d0) if o.source != AUDIT and (sc == "all" or o.source == sc)]
            if len(idx) < 8:
                continue
            pys = [self.p_inc[i] if self.d0[i].y else 1 - self.p_inc[i] for i in idx]
            ts = [self.d0[i].t for i in idx]
            base = [math.log(clip((1 - e0) * py + e0 / 2)) for py in pys]
            # suffix sums of the gain for every eta: gain(t0, eta) = sum over rows with t >= t0
            suf = []
            for e in etas:
                g = [math.log(clip((1 - e) * py + e / 2)) - b for py, b in zip(pys, base)]
                acc, run = [0.0] * (len(g) + 1), 0.0
                for k in range(len(g) - 1, -1, -1):
                    run += g[k]
                    acc[k] = run
                suf.append(acc)
            best = None
            k = 0
            for t0 in grid:
                while k < len(ts) and ts[k] < t0:
                    k += 1
                if len(ts) - k < 8:
                    break
                gbest = max(a[k] for a in suf)
                if best is None or gbest > best[0]:
                    best = (gbest, t0)
            if best is not None and best[0] > 1.0:
                dl = self.c.priors.dl_grid(self.n_grid) + dl_scope
                cands.append((best[0] - dl, sc, best[1], dl, best[0]))
        cands.sort(key=lambda z: -z[0])
        for score, sc, t0, dl, g in cands[: self.c.per_family]:
            out.append(self._hyp(f"H4|{sc}|{t0}", "H4", self.inc, dl, "corruption", onset=t0, scope=sc,
                                 source=sc, t0=t0, fold0_gain=round(g, 3)))
        return out

    def latent(self) -> list[Hypothesis]:
        """A hidden variable: the outcome follows one of two rules depending on an unobserved binary state. The two
        rules are read off fold 0 (for a threshold rule: the band where outcomes are mixed -- the 97th percentile
        of the amounts on the approving side and the 3rd percentile on the rejecting side); the state is either
        persistent (switching hazard 0.05 / 0.1: a latent period) or drawn per case (0.5: an unrecorded attribute).
        Persistence is what the filter can exploit; the per-case variant competes with "stochastic boundary"."""
        if self.n < 20 or sum(self.contested) < 4:
            return []
        out = []
        if isinstance(self.inc, Threshold):
            f = self.inc.feature
            pos = sorted(float(o.x[f]) for o in self.d0 if o.y == self.inc.below)  # the side y = 1 is "below"
            neg = sorted(float(o.x[f]) for o in self.d0 if o.y != self.inc.below)
            if len(pos) < 5 or len(neg) < 5:
                return []
            hi = pos[int(0.97 * (len(pos) - 1))] if self.inc.below == 1 else neg[int(0.97 * (len(neg) - 1))]
            lo = neg[int(0.03 * (len(neg) - 1))] if self.inc.below == 1 else pos[int(0.03 * (len(pos) - 1))]
            if hi - lo < 0.06 * self._range(f):
                return []
            m0, m1 = self.inc.with_thr(hi), self.inc.with_thr(lo)
            key = f"{10 * round(hi / 10):.0f}/{10 * round(lo / 10):.0f}"
            dl = 2 * self.c.priors.dl_threshold() + math.log(3)
        elif isinstance(self.inc, CategoricalRule):
            idx = [i for i, c in enumerate(self.contested) if c]
            alt = self.new_rule_like(idx)
            if alt is None or alt.key() == self.inc.key():
                return []
            m0, m1, key = self.inc, alt, alt.key()
            dl = len(self.c.schema.categorical[self.inc.feature]) * math.log(2) * 0.5 + math.log(3)
        else:
            return []
        for hz in (0.05, 0.1, 0.5):
            hid = f"H5|{key}|{hz}"
            if hid in self.c.known:
                continue
            m = Latent(m0, m1, hz, pi1=0.4)
            mm = m.fresh()
            g = 0.0
            for i, o in enumerate(self.d0):
                g += _lp(mm.p1(o.x, o.t), o.y) - _lp(self.p_inc[i], o.y)
                mm.observe(o.x, o.t, o.y)
            # fold 0 alone hides persistence (every other case is missing): a weaker gate, the posterior decides
            if g > -3.0:
                out.append(self._hyp(hid, "H5", m.fresh(), dl, "latent", alt_rule=key, hazard=hz,
                                     fold0_gain=round(g, 3)))
        return out

    def composites(self, hyps: Sequence[Hypothesis]) -> list[Hypothesis]:
        exc = [h for h in hyps if h.cause == "H2"][:1]
        cor = [h for h in hyps if h.cause == "H4"][:2]
        out = []
        for e in exc:
            for c in cor:
                m = e.mech.fresh()
                out.append(self._hyp(f"H2+H4|{e.hid}|{c.hid}", "H2+H4", m, e.dl + c.dl, "composite",
                                     onset=c.rel.onset, scope=c.rel.scope, predicate=e.meta.get("predicate"),
                                     sub=e.meta.get("sub"), support=e.meta.get("support"), source=c.meta.get("source"),
                                     t0=c.meta.get("t0")))
        return out


def idx_after(d0: Sequence[Obs], t: int) -> list[int]:
    return [i for i, o in enumerate(d0) if o.t >= t]


def unknown_hypothesis(ctx: ProposalContext) -> Hypothesis:
    s = ctx.schema
    num = list(s.numeric)
    cats = list(s.categorical)
    views = [(num[0],)] + [(num[0], c) for c in cats] + [tuple(p) for p in itertools.combinations(cats, 2)]
    mech = ResidualCells(ctx.incumbent, views, make_binner(s))
    return Hypothesis(hid=f"unknown@{ctx.seg_start}", cause="unknown", mech=mech, rel=ctx.obs_model.state(),
                      dl=ctx.priors.unknown_dl, created_t=ctx.now + 1,
                      provenance={"proposer": "unknown", "read_folds": (0,), "seg_start": ctx.seg_start})
